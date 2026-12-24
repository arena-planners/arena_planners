"""Planner-side wire client for the DRL planner bridge. Pure Python, no ROS."""

from __future__ import annotations

import ctypes
import dataclasses
import logging
import os
import pathlib
import random
import signal
import sys
import threading
import time
import typing

import yaml
import zmq

from arena_planners.bridge.chunk import CHUNK_TYPES, check_chunk
from arena_planners.bridge.discrete import COMMANDS, check_amount
from arena_planners.bridge.protocol import (
    PROTOCOL_VERSION,
    Action,
    Bye,
    Cancel,
    CancelAck,
    Error,
    Frame,
    Heartbeat,
    Init,
    InitAck,
    Obs,
    ProtocolError,
    Reset,
    ResetAck,
    Shutdown,
    decode_frame,
    encode_frame,
)
from arena_planners.bridge.transport import (
    EDGE_PID_ENV,
    ZmqPullTransport,
    ZmqPushTransport,
    endpoints_from_env,
)
from arena_planners.trace import Tracer

_log = logging.getLogger(__name__)

_VELOCITY_TYPES: frozenset[str] = frozenset({"differential_drive", "omnidirectional"})
KNOWN_ACTION_TYPES: frozenset[str] = _VELOCITY_TYPES | {"discrete"} | CHUNK_TYPES
_ACTION_DIMS: dict[str, int] = {
    "differential_drive": 2,
    "omnidirectional": 3,
    "discrete": 0,
    "waypoints": 0,
    "velocity_chunk": 0,
}

_DEFAULT_HEARTBEAT_PERIOD_S: float = 1.0
_PR_SET_PDEATHSIG = 1


def _die_with_edge() -> None:
    """Have the kernel SIGKILL this planner when its launcher ends, and exit now if the edge already has."""
    edge = os.environ.get(EDGE_PID_ENV)
    if edge is None:
        return
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    try:
        os.kill(int(edge), 0)
    except ProcessLookupError:
        os._exit(1)


class _Stopped(BaseException):
    """Raised by SIGINT or SIGTERM to end the event loop wherever the planner is."""


def _stop(signum: int, _frame: object) -> typing.NoReturn:
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.SIG_IGN)
    raise _Stopped(signum)


@dataclasses.dataclass
class Step:
    """A `step()` result: a velocity `action`, a discrete `command` sized by `amount`, or a `chunk`, plus a signal."""

    action: list[float] = dataclasses.field(default_factory=list)
    command: str = ""
    signal: str = ""
    amount: float = 0.0
    chunk: list[list[float]] = dataclasses.field(default_factory=list)


def load_manifest(path: str | pathlib.Path) -> dict:
    """Load a planner.yaml manifest as a dict."""
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


class PlannerSDK:
    """Wire client used by planner subprocess.

    Opens four ZMQ transports: data (obs/action) and control (ctrl/ctrl_ack).
    The main loop polls both, processes control frames first to keep reset /
    cancel latency bounded regardless of obs backlog.
    """

    def __init__(
        self,
        manifest: dict,
        capabilities: dict | None = None,
    ) -> None:
        _die_with_edge()
        self._action_type: str = manifest["action_type"]
        if self._action_type not in KNOWN_ACTION_TYPES:
            raise ValueError(f"manifest action_type {self._action_type!r} not in {sorted(KNOWN_ACTION_TYPES)}")
        self._heartbeat_period_s: float = float(manifest.get("heartbeat_period_s", _DEFAULT_HEARTBEAT_PERIOD_S))
        self._extra_capabilities = capabilities or {}

        obs_ep, action_ep, control_ep, ctrl_ack_ep = endpoints_from_env()
        self._data_pull = ZmqPullTransport(obs_ep, mode="connect")
        self._data_push = ZmqPushTransport(action_ep, mode="connect")
        self._control_pull = ZmqPullTransport(control_ep, mode="connect", control=True)
        self._control_push = ZmqPushTransport(ctrl_ack_ep, mode="connect", control=True)

        self._poller = zmq.Poller()
        self._poller.register(self._data_pull.sock, zmq.POLLIN)
        self._poller.register(self._control_pull.sock, zmq.POLLIN)

        self._planner_config: dict = {}
        self._heartbeat_seq: int = 0
        self._last_heartbeat_ns: int = 0
        self._active = False
        self._tracer = Tracer.from_env(
            pathlib.Path(sys.argv[0]).resolve().parent.name if sys.argv and sys.argv[0] else ""
        )

    @property
    def planner_config(self) -> dict:
        """The manifest's `config` block with launch overrides, as received at Init."""
        return self._planner_config

    def _send_control(self, frame: Frame) -> None:
        self._control_push.send_frame(encode_frame(frame))

    def _send_data(self, frame: Frame) -> None:
        self._data_push.send_frame(encode_frame(frame))

    def _emit_heartbeat_if_due(self) -> None:
        if self._heartbeat_period_s <= 0.0:
            return
        now_ns = time.monotonic_ns()
        if self._last_heartbeat_ns == 0 or (now_ns - self._last_heartbeat_ns) >= int(self._heartbeat_period_s * 1e9):
            self._heartbeat_seq += 1
            self._send_control(Heartbeat(seq=self._heartbeat_seq, monotonic_ns=now_ns))
            self._last_heartbeat_ns = now_ns

    def _handle_obs(
        self,
        frame: Obs,
        step_fn: typing.Callable[[dict], list[float] | Step],
    ) -> None:
        if not self._active:
            standstill = [0.0] * _ACTION_DIMS[self._action_type]
            self._send_data(
                Action(
                    t_sec=frame.t_sec,
                    t_nanosec=frame.t_nanosec,
                    seq=frame.seq,
                    action_type=self._action_type,
                    action=standstill,
                )
            )
            return
        t0 = time.perf_counter()
        try:
            step = self._as_step(step_fn(frame.features))
        except Exception as exc:
            self._send_data(Error(code="step_failed", msg=repr(exc), severity="error"))
            raise
        try:
            self._tracer.step(
                frame.features, frame.seq, frame.t_sec + frame.t_nanosec * 1e-9, time.perf_counter() - t0, step
            )
        except Exception as exc:
            _log.warning("trace: step not recorded: %r", exc)
        self._send_data(
            Action(
                t_sec=frame.t_sec,
                t_nanosec=frame.t_nanosec,
                seq=frame.seq,
                action_type=self._action_type,
                action=step.action,
                signal=step.signal,
                command=step.command,
                amount=step.amount,
                chunk=step.chunk,
            )
        )

    def _as_step(self, result: list[float] | Step) -> Step:
        action_type = self._action_type
        step = result if isinstance(result, Step) else Step(result)
        amount = float(step.amount)
        if step.command and action_type != "discrete":
            raise ValueError(f"command {step.command!r} needs action_type discrete, not {action_type!r}")
        if amount and action_type != "discrete":
            raise ValueError(f"amount {amount!r} needs action_type discrete, not {action_type!r}")
        if len(step.chunk) and action_type not in CHUNK_TYPES:
            raise ValueError(f"chunk needs action_type in {sorted(CHUNK_TYPES)}, not {action_type!r}")
        if action_type in _VELOCITY_TYPES:
            return step
        field = "command" if action_type == "discrete" else "chunk"
        if not isinstance(result, Step):
            raise TypeError(f"a {action_type} planner must return Step({field}=...), got {type(result).__name__}")
        if len(step.action):
            raise ValueError(f"a {action_type} planner sends no action vector, got {step.action!r}")
        if action_type in CHUNK_TYPES:
            return dataclasses.replace(step, chunk=check_chunk(action_type, step.chunk))
        if step.command and step.command not in COMMANDS:
            raise ValueError(f"discrete command {step.command!r} not in {sorted(COMMANDS)} or empty")
        if amount and not step.command:
            raise ValueError(f"discrete amount {amount!r} needs a command")
        check_amount(step.command, amount)
        return dataclasses.replace(step, amount=amount)

    def _handle_control(
        self,
        frame: Frame,
        on_reset: typing.Callable[[str, dict | None], None] | None,
        on_cancel: typing.Callable[[], None] | None,
    ) -> bool:
        """Return True to keep the main loop running, False to shut down."""
        if isinstance(frame, Reset):
            if frame.seed is not None:
                seed_rngs(frame.seed)
            if on_reset is not None:
                on_reset(frame.episode_id, frame.initial_state)
            try:
                self._tracer.reset(frame.episode_id, frame.initial_state)
            except Exception as exc:
                _log.warning("trace: reset not recorded: %r", exc)
            self._active = True
            self._send_control(ResetAck())
            return True
        if isinstance(frame, Cancel):
            self._active = False
            if on_cancel is not None:
                on_cancel()
            try:
                self._tracer.cancel()
            except Exception as exc:
                _log.warning("trace: cancel not recorded: %r", exc)
            self._send_control(CancelAck())
            return True
        if isinstance(frame, Shutdown):
            self._send_control(Bye())
            return False
        if isinstance(frame, Error):
            _log.error("received error from edge: code=%s msg=%s severity=%s", frame.code, frame.msg, frame.severity)
            if frame.severity == "fatal":
                raise ProtocolError(f"edge fatal error: {frame.code}: {frame.msg}")
            return True
        self._send_control(Error(code="bad_op", msg=f"unexpected control op: {frame.op!r}", severity="error"))
        return True

    def run(
        self,
        step_fn: typing.Callable[[dict], list[float] | Step],
        on_reset: typing.Callable[[str, dict | None], None] | None = None,
        on_cancel: typing.Callable[[], None] | None = None,
        on_init: typing.Callable[[dict], None] | None = None,
    ) -> None:
        """Blocking event loop. Returns when a Shutdown frame, SIGINT or SIGTERM is received."""
        handlers = {}
        if threading.current_thread() is threading.main_thread():
            handlers = {sig: signal.signal(sig, _stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            self._handshake()
            if on_init is not None:
                on_init(self._planner_config)
            while True:
                self._emit_heartbeat_if_due()
                events = dict(self._poller.poll(timeout=100))
                if self._control_pull.sock in events:
                    frame = decode_frame(self._control_pull.recv_frame())
                    if not self._handle_control(frame, on_reset, on_cancel):
                        return
                if self._data_pull.sock in events:
                    frame = decode_frame(self._data_pull.recv_frame())
                    if isinstance(frame, Obs):
                        self._handle_obs(frame, step_fn)
                    else:
                        self._send_data(Error(code="bad_op", msg=f"unexpected data op: {frame.op!r}", severity="error"))
        except _Stopped as stopped:
            _log.info("stopping on %s", signal.Signals(stopped.args[0]).name)
        finally:
            self._data_pull.close()
            self._data_push.close()
            self._control_pull.close()
            self._control_push.close()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)

    def _handshake(self) -> None:
        """Receive Init on the control channel, send InitAck back."""
        init_frame = decode_frame(self._control_pull.recv_frame())
        if not isinstance(init_frame, Init):
            raise ProtocolError(f"expected Init, got {init_frame.op!r}")
        if init_frame.protocol_version != PROTOCOL_VERSION:
            self._send_control(
                Error(
                    code="version_mismatch",
                    msg=f"expected protocol_version={PROTOCOL_VERSION}, got {init_frame.protocol_version}",
                    severity="fatal",
                )
            )
            raise ProtocolError(
                f"protocol_version mismatch: expected {PROTOCOL_VERSION}, got {init_frame.protocol_version}"
            )
        self._planner_config = dict(init_frame.planner_config)
        caps: dict = {
            "heartbeat_period_s": self._heartbeat_period_s,
            "streaming_actions": False,
            "supports_hot_reload": False,
            "requires_seq_validation": True,
            **self._extra_capabilities,
        }
        self._send_control(InitAck(capabilities=caps))


def seed_rngs(seed: int) -> None:
    """Seed the global generators a planner may draw from: random, and numpy and torch once imported."""
    random.seed(seed)
    if (numpy := sys.modules.get("numpy")) is not None:
        numpy.random.seed(seed % 2**32)
    if (torch := sys.modules.get("torch")) is not None:
        torch.manual_seed(seed % 2**63)


def main_loop(
    step_fn: typing.Callable[[dict], list[float] | Step],
    manifest: dict,
    on_reset: typing.Callable[[str, dict | None], None] | None = None,
    on_cancel: typing.Callable[[], None] | None = None,
    capabilities: dict | None = None,
    on_init: typing.Callable[[dict], None] | None = None,
) -> None:
    """One-liner entry point."""
    PlannerSDK(manifest=manifest, capabilities=capabilities).run(
        step_fn, on_reset=on_reset, on_cancel=on_cancel, on_init=on_init
    )
