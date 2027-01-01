"""Edge node and subprocess helper for the DRL planner bridge."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import itertools
import math
import os
import signal
import subprocess
import threading
import time
import typing
import uuid

import geometry_msgs.msg
import numpy as np
import rclpy.client
import rclpy.publisher
import rclpy.qos
import yaml
from arena_rclpy_mixins import ArenaMixinNode
from arena_rclpy_mixins.params import Param, Range, declare
from arena_rclpy_mixins.Time import Time, TimeNode
from arena_robots.lockstep_beat import LockstepBeat
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.impl.rcutils_logger import RcutilsLogger

from ..observations.data_sources.collectors import StaleCrowdError
from .activity import ActivityWatch, ProcessId, is_running, process_tree
from .chunk import (
    CHUNK_TYPES,
    ChunkConfig,
    VelocityChunk,
    WaypointChunk,
    chunk_config_from_manifest,
    chunk_limits,
    start_chunk,
    step_chunk,
)
from .discrete import (
    Limits,
    Move,
    Primitives,
    primitives_from_manifest,
    start_move,
    step_move,
)
from .protocol import (
    PROTOCOL_VERSION,
    SCHEMA_VERSION,
    Action,
    BridgeError,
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
from .transport import (
    EDGE_PID_ENV,
    TransportSet,
    ZmqPullTransport,
    ZmqPushTransport,
    env_from_endpoints,
    generate_transport_set,
)

if typing.TYPE_CHECKING:
    from arena_planners.observations.pipeline import Pipeline


_PR_SET_PDEATHSIG = 1
_LOOP_PERIODS = ("sim.loop.physics", "sim.loop.ros")
_LOOP_PERIODS_TIMEOUT_S = 5.0
_LOOP_PERIODS_RETRY_S = 0.5
_LOOP_PERIODS_DEADLINE_S = 60.0
_PLANNER_THREAD_ENV = {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "OMP_WAIT_POLICY": "PASSIVE",
}
_TIMING_LOG_EVERY = 100
_FOLLOW_RATE_HZ = 20.0
_TICK_EPS_S = 1e-6
_BEAT_TOLERANCE = 1.05
_TAKEN_TIMEOUT_S = 0.5
_TAKEN_CHECKS = 3
_INPUT_TIMEOUT_S = 1.0
_FIRST_INPUT_TIMEOUT_S = 10.0
_INPUT_GRACE_S = 0.05
_INPUT_POLL_S = 0.002
_STOP_POLL_S = 0.02
_LOOK_PERIOD_S = 1.0
_FROZEN_LOOKS = 30
_WARN_FIRST_S = 1.0
_WARN_MAX_S = 60.0


class _Patience:
    """One wait on the planner: warns at doubling intervals, dies past deadline_s (0 = never)."""

    def __init__(self, loop: asyncio.AbstractEventLoop, logger: RcutilsLogger, what: str, deadline_s: float) -> None:
        self._loop = loop
        self._logger = logger
        self._what = what
        self._deadline_s = deadline_s
        self._started = loop.time()
        self._next_warn = _WARN_FIRST_S

    @property
    def elapsed(self) -> float:
        return self._loop.time() - self._started

    def slice_s(self) -> float:
        """Seconds to block before the next check."""
        due = self._next_warn if self._deadline_s <= 0 else min(self._next_warn, self._deadline_s)
        return max(due - self.elapsed, 0.01)

    def check(self) -> None:
        elapsed = self.elapsed
        if self._deadline_s > 0 and elapsed >= self._deadline_s:
            raise _PlannerDiedError(f"no {self._what} after {elapsed:.0f}s (deadline {self._deadline_s:g}s)")
        if elapsed >= self._next_warn:
            self._logger.warning(f"no {self._what} after {elapsed:.0f}s, still waiting")
            self._next_warn = elapsed + min(self._next_warn, _WARN_MAX_S)


class _PlannerDiedError(RuntimeError):
    """Raised once the planner subprocess is gone or unusable."""


_libc = ctypes.CDLL("libc.so.6", use_errno=True)


def _die_with_parent() -> None:
    _libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)


class PlannerProcess:
    """Thin subprocess wrapper owning one planner child process."""

    def __init__(
        self,
        command: list[str],
        endpoints: TransportSet,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self._command = command
        self._endpoints = endpoints
        self._extra_env = extra_env or {}
        self._proc: subprocess.Popen | None = None
        self._tree: list[ProcessId] = []

    def start(self) -> None:
        env = os.environ.copy()
        for key, value in _PLANNER_THREAD_ENV.items():
            env.setdefault(key, value)
        env.update(env_from_endpoints(self._endpoints))
        env[EDGE_PID_ENV] = str(os.getpid())
        env.update(self._extra_env)
        self._proc = subprocess.Popen(
            self._command,
            preexec_fn=_die_with_parent,
            start_new_session=True,
            env=env,
        )

    @property
    def pid(self) -> int:
        assert self._proc is not None
        return self._proc.pid

    def is_alive(self) -> bool:
        if self._proc is None:
            return False
        return self._proc.poll() is None

    @property
    def returncode(self) -> int | None:
        if self._proc is None:
            return None
        return self._proc.poll()

    def record_tree(self) -> None:
        """Take the process and its present descendants as what `stop` ends."""
        present = process_tree(self.pid) if self.is_alive() else []
        self._tree = list(dict.fromkeys((*filter(is_running, self._tree), *present)))

    def stop(self, grace_seconds: float = 2.0, *, leaving: bool = False) -> int:
        """End the tree by SIGTERM and SIGKILL, `grace_seconds` apart, after as long unasked if `leaving`."""
        if self._proc is None:
            return 0
        self.record_tree()
        if leaving:
            self._await_exit(grace_seconds)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for process in filter(is_running, self._tree):
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(process.pid, sig)
            self._await_exit(grace_seconds)
        return self._proc.wait()

    def _await_exit(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while (self.is_alive() or any(map(is_running, self._tree))) and time.monotonic() < deadline:
            time.sleep(_STOP_POLL_S)

    def __enter__(self) -> PlannerProcess:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


_CMD_VEL_QOS = rclpy.qos.QoSProfile(
    depth=1,
    reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
    durability=rclpy.qos.DurabilityPolicy.VOLATILE,
)


def _sim_step(physics: float, ros: float) -> float:
    """The ROS period where it is a whole number of physics steps, else the physics step."""
    ratio = ros / physics
    return ros if ratio >= 1.0 and math.isclose(ratio, round(ratio), rel_tol=1e-6) else physics


def _load_manifest(manifest: dict | str) -> dict:
    if isinstance(manifest, dict):
        return manifest
    with open(manifest) as fh:
        return yaml.safe_load(fh) or {}


class _Ticks:
    """Sim times of a fixed period, counted from the start or the last `restart`."""

    def __init__(self, node: TimeNode, period: float) -> None:
        self._period = period
        self._last = node.sim_time
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue[Time] = asyncio.Queue()
        self._remove = node.on_clock(self._on_clock)

    def _on_clock(self, now: Time) -> None:
        elapsed = (now - self._last).to_seconds()
        if elapsed >= self._period - _TICK_EPS_S or elapsed < 0.0:
            self._last = now
            self._loop.call_soon_threadsafe(self._queue.put_nowait, now)

    def restart(self, now: Time) -> None:
        self._last = now
        while not self._queue.empty():
            self._queue.get_nowait()

    async def get(self) -> Time:
        return await self._queue.get()

    def close(self) -> None:
        self._remove()


class PlannerEdgeNode(ArenaMixinNode):
    """Edge-side ROS node that owns one planner subprocess and drives the obs/action loop."""

    def __init__(
        self,
        node_name: str,
        manifest: dict | str,
        planner_command: list[str],
        cmd_vel_topic: str,
        namespace: str = "",
        source_frame: str = "",
        target_frame: str = "map",
        is_holonomic: bool = False,
        simulation_namespace: str = "",
        velocity_limits: dict[str, tuple[float, float]] | None = None,
        deadline_s: float = 0.0,
        command_topic: str = "",
        **kwargs: object,
    ) -> None:
        super().__init__(node_name, namespace=namespace, use_global_arguments=False, **kwargs)
        self._manifest_raw = manifest
        self._planner_command = planner_command
        self._cmd_vel_topic = cmd_vel_topic
        self._source_frame = source_frame
        self._target_frame = target_frame
        self._is_holonomic = bool(is_holonomic)
        self._simulation_namespace = simulation_namespace
        self._velocity_limits = velocity_limits or {}
        self._deadline_s = float(deadline_s)
        self._command_topic = command_topic  # stamped cmd_vel the controller reads, empty = none
        self._primitives = Primitives()
        self._move_limits = Limits.from_velocity_limits(self._velocity_limits)
        self._chunk_config = ChunkConfig()
        self._chunk_limits = chunk_limits(self._chunk_config, self._velocity_limits)
        self._execution: Move | WaypointChunk | VelocityChunk | None = None

        self._obs_manager: Pipeline | None = None
        self._proc: PlannerProcess | None = None
        self._data_push: ZmqPushTransport | None = None
        self._data_pull: ZmqPullTransport | None = None
        self._control_push: ZmqPushTransport | None = None
        self._control_pull: ZmqPullTransport | None = None
        self._run_id: str = uuid.uuid4().hex

        self._action_queue: asyncio.Queue[Frame | _PlannerDiedError] = asyncio.Queue()
        self._ack_queue: asyncio.Queue[Frame | _PlannerDiedError] = asyncio.Queue()
        self._requests: tuple[tuple[int, str], ...] = ()  # replaced whole, the I/O thread reads it
        self._request_ids = itertools.count()
        self._io_thread: threading.Thread | None = None
        self._io_stop = threading.Event()
        self._dead: str | None = None

        self._cmd_vel_pub: rclpy.publisher.Publisher | None = None
        self._driving = False
        self._standing: tuple[Time, geometry_msgs.msg.Twist] | None = None
        self._signal = ""
        self._seq: int = 0
        self._last_heartbeat_ns: int = 0
        self._heartbeat_period_s: float = 0.0

        self._rate = declare(
            self,
            Param[float]("planner_rate_hz", 10.0, "Planner step rate in Hz.", constraint=Range(lo=0.0, lo_open=True)),
        )
        self._dropped_features_logged: set[str] = set()
        self._interval: float = 1.0 / self._rate.value
        self._follow_interval: float = 1.0 / _FOLLOW_RATE_HZ
        self._beat: LockstepBeat | None = None
        self._ticks: _Ticks | None = None
        self._resets: int = 0
        self.lost_inputs: frozenset[str] = frozenset()
        self._given_up: frozenset[str] = frozenset()
        self.missed_inputs: dict[str, int] = {}
        self._aligned: bool = False
        self._turn = asyncio.Lock()  # held by a planner step and by a reset
        self._held = False
        self._sent: geometry_msgs.msg.Twist | None = None
        self._taken = asyncio.Event()
        self._controller: rclpy.client.Client | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def setup(self) -> None:
        manifest = _load_manifest(self._manifest_raw)
        obs_config = manifest.get("observations") or {}
        action_type = manifest.get("action_type", "differential_drive")
        if action_type == "discrete":
            self._primitives = primitives_from_manifest(manifest)
        elif action_type in CHUNK_TYPES:
            self._chunk_config = chunk_config_from_manifest(manifest)
            self._chunk_limits = chunk_limits(self._chunk_config, self._velocity_limits)

        endpoints = generate_transport_set()

        self._cmd_vel_pub = self.create_publisher(
            geometry_msgs.msg.Twist,
            self._cmd_vel_topic,
            _CMD_VEL_QOS,
        )

        if self._command_topic:
            self.create_subscription(geometry_msgs.msg.TwistStamped, self._command_topic, self._on_command, 10)
            controller = self._command_topic.rsplit("/", 1)[0]
            self._controller = self.create_client(GetParameters, f"{controller}/get_parameters")

        from arena_planners.observations.pipeline import Pipeline  # noqa: PLC0415

        ns = self.get_namespace()
        self._obs_manager = Pipeline.from_config(
            config=obs_config,
            node=self,
            ns=ns,
            source_frame=self._source_frame,
            target_frame=self._target_frame,
            simulation_ns=self._simulation_namespace,
        )

        self._interval, self._follow_interval = await self._snap_intervals()
        self._beat = LockstepBeat(self, "planner", grace_s=None, sleep=asyncio.sleep)

        self._proc = PlannerProcess(self._planner_command, endpoints)
        self._proc.start()

        self._data_push = ZmqPushTransport(endpoints.obs.endpoint, mode="bind")
        self._data_pull = ZmqPullTransport(endpoints.action.endpoint, mode="bind")
        self._control_push = ZmqPushTransport(endpoints.control.endpoint, mode="bind", control=True)
        self._control_pull = ZmqPullTransport(endpoints.ctrl_ack.endpoint, mode="bind", control=True)

        init_frame = Init(
            protocol_version=PROTOCOL_VERSION,
            schema_version=SCHEMA_VERSION,
            obs_schema=obs_config,
            action_schema={"action_type": action_type},
            planner_config=manifest.get("config") or {},
            run_id=self._run_id,
        )

        patience = self._patience(f"connect (command={self._planner_command!r})")
        while not self._control_push.poll(timeout_ms=200):
            if not self._proc.is_alive():
                rc = self._proc.returncode
                raise RuntimeError(
                    f"planner subprocess exited before connecting (returncode={rc}); command={self._planner_command!r}"
                )
            patience.check()
            await asyncio.sleep(0)
        self._control_push.send_frame(encode_frame(init_frame))

        patience = self._patience("init_ack")
        init_ack_buf: bytes | None = None
        while True:
            if self._control_pull.poll(timeout_ms=200):
                init_ack_buf = self._control_pull.recv_frame()
                break
            if not self._proc.is_alive():
                rc = self._proc.returncode
                raise RuntimeError(
                    f"planner subprocess exited before init_ack (returncode={rc}); command={self._planner_command!r}"
                )
            patience.check()
            await asyncio.sleep(0)
        init_ack = decode_frame(init_ack_buf)
        if not isinstance(init_ack, InitAck):
            raise ProtocolError(f"expected init_ack, got {init_ack!r}")

        caps: dict = init_ack.capabilities if isinstance(init_ack.capabilities, dict) else {}
        self._heartbeat_period_s = float(caps.get("heartbeat_period_s", 0.0))
        self._proc.record_tree()

        self._io_stop.clear()
        self._io_thread = threading.Thread(target=self._io_loop, name="planner-io", daemon=True)
        self._io_thread.start()

    async def teardown(self) -> None:
        leaving = False
        if self._control_push is not None and self._dead is None:
            try:
                self._control_push.send_frame(encode_frame(Shutdown()))
                bye = await self._await_bye(0.5)
                leaving = isinstance(bye, Bye)
                if bye is not None and not isinstance(bye, Bye):
                    self.get_logger().warning(f"expected bye, got {bye!r}")
            except Exception as exc:
                self.get_logger().warning(f"shutdown handshake failed: {exc}")

        self._io_stop.set()
        if self._io_thread is not None:
            self._io_thread.join(timeout=3.0)

        rc: int = 0
        if self._proc is not None:
            exited = not self._proc.is_alive()
            rc = await asyncio.to_thread(self._proc.stop, leaving=leaving)
            if not exited:
                rc = 0

        for sock in (self._data_push, self._data_pull, self._control_push, self._control_pull):
            if sock is not None:
                sock.close()

        if self._obs_manager is not None:
            self._obs_manager.shutdown()

        if rc not in (0, -signal.SIGTERM, -signal.SIGKILL):
            raise RuntimeError(f"planner subprocess exited with code {rc}")

    async def _await_bye(self, timeout_s: float) -> Frame | None:
        """The planner's reply to Shutdown, read through the I/O thread while it owns control_pull."""
        if self._io_thread is not None and self._io_thread.is_alive():
            with contextlib.suppress(TimeoutError):
                frame = await asyncio.wait_for(self._ack_queue.get(), timeout=timeout_s)
                return None if isinstance(frame, _PlannerDiedError) else frame
            return None
        if self._control_pull is not None and self._control_pull.poll(round(timeout_s * 1000)):
            return decode_frame(self._control_pull.recv_frame())
        return None

    # ------------------------------------------------------------------
    # I/O thread
    # ------------------------------------------------------------------

    def _io_loop(self) -> None:
        """Dedicated I/O thread: routes data_pull to action_queue, control_pull to ack_queue.
        Heartbeats arrive on control_pull and update last-seen.
        A planner that owes a reply and shows no activity is dead."""
        assert self._proc is not None
        loop = self.event_loop
        watch = ActivityWatch(self._proc.pid)
        watched = self._requests
        next_look = time.monotonic() + _LOOK_PERIOD_S
        while not self._io_stop.is_set():
            if self._data_pull is not None and self._data_pull.poll(timeout_ms=10):
                watch.restart()
                try:
                    frame = decode_frame(self._data_pull.recv_frame())
                    if isinstance(frame, Action):
                        loop.call_soon_threadsafe(self._action_queue.put_nowait, frame)
                    elif isinstance(frame, Error):
                        self._mark_dead(f"planner error {frame.code}: {frame.msg}")
                    else:
                        self.get_logger().warning(f"unexpected frame on data channel: {frame!r}")
                except Exception as exc:
                    self.get_logger().error(f"IO thread data decode error: {exc}")

            if self._control_pull is not None and self._control_pull.poll(timeout_ms=0):
                watch.restart()
                try:
                    frame = decode_frame(self._control_pull.recv_frame())
                    if isinstance(frame, Heartbeat):
                        self._last_heartbeat_ns = frame.monotonic_ns
                    else:
                        loop.call_soon_threadsafe(self._ack_queue.put_nowait, frame)
                except Exception as exc:
                    self.get_logger().error(f"IO thread control decode error: {exc}")

            if not self._proc.is_alive():
                self._mark_dead(f"planner process exited (returncode={self._proc.returncode})")
                break

            if self._requests != watched:
                watched = self._requests
                watch.restart()
                next_look = time.monotonic() + _LOOK_PERIOD_S
            elif watched and time.monotonic() >= next_look:
                if watch.look() >= _FROZEN_LOOKS:
                    self._mark_dead(
                        f"planner process frozen: no {', '.join(what for _, what in watched)}, "
                        f"{watch.idle_looks} looks without activity at pids {watch}"
                    )
                    break
                next_look = time.monotonic() + _LOOK_PERIOD_S

    def _mark_dead(self, reason: str) -> None:
        if self._dead is not None:
            return
        self._dead = reason
        self.get_logger().error(reason)
        for queue in (self._action_queue, self._ack_queue):
            self.event_loop.call_soon_threadsafe(queue.put_nowait, _PlannerDiedError(reason))

    # ------------------------------------------------------------------
    # Per-tick main loop
    # ------------------------------------------------------------------

    async def run_loop(self) -> None:
        """Drive the obs/action cycle under the `planner/<robot>` lockstep beat,
        pulsing each tick with the obs stamp its action was computed for."""
        assert self._obs_manager is not None
        assert self._beat is not None
        assert self._data_push is not None

        self.get_logger().info(f"run_loop entered interval_s={self._interval:.4f} deadline_s={self._deadline_s:g}")

        try:
            loop = self.event_loop
            done = asyncio.Event()
            ticks = self._ticks = _Ticks(self, self._interval)
            follow = loop.create_task(self._follow_loop(done))
            timing = {"sim": 0.0, "collect": 0.0, "action": 0.0}
            pulsed_at = loop.time()
            try:
                await self._beat.acquire(self._interval, exact=True)
                while not done.is_set():
                    t = await ticks.get()
                    resets = self._resets
                    tick_start = loop.time()
                    timing["sim"] += tick_start - pulsed_at

                    if self._obs_manager.unborn(t.to_nanoseconds()):
                        self._beat.pulse(stamp=t.to_msg())
                        pulsed_at = loop.time()
                        continue
                    await self._await_inputs(t.to_nanoseconds())
                    if not self._aligned and self._align(t):
                        pulsed_at = loop.time()
                        continue
                    async with self._turn:
                        if resets != self._resets:
                            continue
                        if self._held:
                            self._beat.pulse(stamp=t.to_msg())
                            pulsed_at = loop.time()
                            continue
                        try:
                            features = self._filter_wire_features(self._obs_manager.collect(t.to_nanoseconds()))
                        except StaleCrowdError as exc:
                            self._lose_input(exc)
                            self._beat.pulse(stamp=t.to_msg())
                            pulsed_at = loop.time()
                            continue
                        if self._execution is not None and self._advance_execution(features, t.to_seconds()):
                            await self._await_taken()
                            self._beat.pulse(stamp=t.to_msg())
                            pulsed_at = loop.time()
                            continue
                        self._seq += 1
                        collected_at = loop.time()
                        timing["collect"] += collected_at - tick_start

                        obs_frame = Obs(
                            t_sec=t.sec,
                            t_nanosec=t.nanosec,
                            seq=self._seq,
                            features=features,
                        )
                        try:
                            self._data_push.send_frame(encode_frame(obs_frame))
                        except BridgeError as exc:
                            self._mark_dead(str(exc))

                        with self._owed("action"):
                            frame = await self._await_action()
                        timing["action"] += loop.time() - collected_at
                        if isinstance(frame, Action):
                            if frame.seq > self._seq:
                                self.get_logger().warning(
                                    f"discarding impossible Action seq={frame.seq} > sent={self._seq}"
                                )
                            else:
                                self._publish_action(frame, features)
                                await self._await_taken()
                        else:
                            self.get_logger().warning(
                                f"unexpected non-Action frame on action queue seq={self._seq}: "
                                f"{type(frame).__name__}={frame!r}"
                            )
                        self._beat.pulse(stamp=t.to_msg())
                        pulsed_at = loop.time()
                    if self._seq % _TIMING_LOG_EVERY == 0:
                        avg = {k: 1e3 * v / _TIMING_LOG_EVERY for k, v in timing.items()}
                        gens = " ".join(
                            f"{k}={1e3 * v / _TIMING_LOG_EVERY:.1f}"
                            for k, v in self._obs_manager.generator_seconds.items()
                        )
                        self.get_logger().info(
                            f"tick wall ms (avg of {_TIMING_LOG_EVERY}): "
                            f"sim={avg['sim']:.1f} collect={avg['collect']:.1f} action={avg['action']:.1f} "
                            f"[{gens}]"
                        )
                        timing = dict.fromkeys(timing, 0.0)
                        self._obs_manager.generator_seconds.clear()
            finally:
                done.set()
                follow.cancel()
                ticks.close()
                self._ticks = None
                await self._beat.release()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            self.get_logger().error(f"run_loop crashed: {exc!r}")
            raise

    async def _await_action(self) -> Frame:
        """Wait for this obs's action: skipping a tick would deadlock a lockstep run against the
        frozen sim, so only the deadline or the planner process exiting ends the wait. Stale actions are dropped."""
        patience = self._patience(f"action for obs seq={self._seq}")
        while True:
            try:
                frame = await asyncio.wait_for(self._action_queue.get(), timeout=patience.slice_s())
            except TimeoutError:
                if self._dead is not None:
                    raise _PlannerDiedError(self._dead) from None
                patience.check()
                continue
            if isinstance(frame, _PlannerDiedError):
                raise frame
            if isinstance(frame, Action) and frame.seq < self._seq:
                self.get_logger().warning(f"dropping stale Action seq={frame.seq} < sent={self._seq}")
                continue
            return frame

    async def on_beat(self, t: Time) -> bool:
        """Whether the sensor the ticks follow sampled at `t`, waiting for one under way, True without one."""
        if self._obs_manager is None:
            return True
        now_ns = t.to_nanoseconds()
        deadline = self.event_loop.time() + _INPUT_TIMEOUT_S
        while (beat := self._obs_manager.beat(now_ns, _BEAT_TOLERANCE * self._interval)) is not None:
            stamp_ns, owed = beat
            if stamp_ns == now_ns:
                return True
            if owed is not True or self.event_loop.time() >= deadline:
                return False
            await asyncio.sleep(_INPUT_POLL_S)
        return True

    def hold_ticks(self) -> None:
        """Let the ticks pass without a planner step until `restart_ticks`."""
        self._held = True

    async def restart_ticks(self, t: Time) -> None:
        """Count the ticks from the sim time `t` and drop the one under way, as a reset at `t` does."""
        async with self._turn:
            self._held = False
            self._resets += 1
            self._aligned = False
            if self._ticks is not None and self._beat is not None:
                self._ticks.restart(t)
                self._beat.pulse(stamp=t.to_msg())

    def _align(self, t: Time) -> bool:
        """Count the ticks from the last sensor sample, True when that moves them."""
        assert self._obs_manager is not None and self._ticks is not None and self._beat is not None
        self._aligned = True
        now_ns = t.to_nanoseconds()
        beat_ns = self._obs_manager.beat_ns(now_ns, _BEAT_TOLERANCE * self._interval)
        if beat_ns is None or not 0 < now_ns - beat_ns < round(self._interval * 1e9):
            return False
        start = Time.from_nanoseconds(beat_ns)
        self._ticks.restart(start)
        self._beat.pulse(stamp=start.to_msg())
        return True

    def _lose_input(self, exc: StaleCrowdError) -> None:
        """Stop the robot on an input gone stale, and count it lost so the episode fails with its reason."""
        if exc.source not in self.lost_inputs:
            self.get_logger().error(f"{exc}, stopping the robot")
            self._stop_execution()
        self.lost_inputs |= {exc.source}

    async def _await_inputs(self, now_ns: int) -> None:
        """Wait for the samples of this tick, at most `_INPUT_TIMEOUT_S` of wall time, longer on an episode's first."""
        assert self._obs_manager is not None
        start = self.event_loop.time()
        resets = self._resets
        if returned := self._given_up - self._obs_manager.given_up():
            self.get_logger().info(f"waiting again for the samples of {', '.join(sorted(returned))}")
            self._given_up -= returned
            self.lost_inputs -= returned
        while owed := self._obs_manager.owed(now_ns):
            waited = self.event_loop.time() - start
            if resets != self._resets:
                return
            if waited >= (_FIRST_INPUT_TIMEOUT_S if self._driving and not self._aligned else _INPUT_TIMEOUT_S):
                names = ", ".join(sorted(owed))
                self.get_logger().warning(f"tick without its {names} sample", throttle_duration_sec=10.0)
                for name in owed:
                    self.missed_inputs[name] = self.missed_inputs.get(name, 0) + 1
                if dropped := self._obs_manager.miss(owed, now_ns):
                    self.get_logger().warning(f"no longer waiting for the samples of {', '.join(sorted(dropped))}")
                    self._given_up |= frozenset(dropped)
                    self.lost_inputs |= self._given_up
                return
            if waited >= _INPUT_GRACE_S and not any(owed.values()):
                return
            await asyncio.sleep(_INPUT_POLL_S)

    def _send(self, msg: geometry_msgs.msg.Twist) -> None:
        if self._cmd_vel_pub is None:
            return
        self._sent = msg
        self._taken.clear()
        self._cmd_vel_pub.publish(msg)
        self._standing = (self.sim_time, msg)

    def _repeat_standing(self) -> None:
        """Publish the last twist again until the planner's next tick is due."""
        if self._standing is None or self._cmd_vel_pub is None:
            return
        since, msg = self._standing
        if (self.sim_time - since).to_seconds() < self._interval - _TICK_EPS_S:
            self._cmd_vel_pub.publish(msg)

    def _on_command(self, msg: geometry_msgs.msg.TwistStamped) -> None:
        self.event_loop.call_soon_threadsafe(self._take, msg.twist)

    def _take(self, twist: geometry_msgs.msg.Twist) -> None:
        """Mark the last command taken when the controller echoes it, checked against the command current now."""
        if twist == self._sent:
            self._taken.set()

    async def _await_taken(self) -> None:
        """Wait until the controller holds the last command, at most `_TAKEN_TIMEOUT_S` of wall time."""
        if self._sent is None or not self._command_topic or self.count_publishers(self._command_topic) == 0:
            return
        try:
            async with asyncio.timeout(_TAKEN_TIMEOUT_S):
                await self._taken.wait()
                for _ in range(_TAKEN_CHECKS):
                    if self._controller is not None and self._controller.service_is_ready():
                        await self.await_ros(self._controller.call_async(GetParameters.Request()))
        except TimeoutError:
            self.get_logger().warning(
                f"controller without the command on {self._command_topic} after {_TAKEN_TIMEOUT_S:g}s",
                throttle_duration_sec=10.0,
            )

    async def _follow_loop(self, done: asyncio.Event) -> None:
        """Keep a slow planner's command alive: drive the move or chunk in progress, or repeat the standing twist."""
        assert self._obs_manager is not None
        with self.sim_time_rate(1.0 / self._follow_interval) as (_, events):
            while not done.is_set():
                await events.get()
                if self._execution is None:
                    self._repeat_standing()
                    continue
                features = self._filter_wire_features(self._obs_manager.collect())
                self._advance_execution(features, self.sim_time.to_seconds())

    async def _read_sim_step(self) -> float:
        """The sim step /arena runs at, asked for until it answers, a RuntimeError after `_LOOP_PERIODS_DEADLINE_S`."""
        client = self.create_client_wrapper(GetParameters, "/arena/get_parameters", timeout=_LOOP_PERIODS_TIMEOUT_S)
        deadline = self.event_loop.time() + _LOOP_PERIODS_DEADLINE_S
        try:
            while True:
                response = await client.call_timeout(GetParameters.Request(names=list(_LOOP_PERIODS)))
                values = response.values if response is not None else []
                periods = [
                    v.double_value for v in values if v.type == ParameterType.PARAMETER_DOUBLE and v.double_value > 0.0
                ]
                if len(periods) == len(_LOOP_PERIODS):
                    return _sim_step(*periods)
                problem = (
                    "no answer from /arena" if response is None else f"/arena has no {' and '.join(_LOOP_PERIODS)}"
                )
                if self.event_loop.time() >= deadline:
                    raise RuntimeError(f"{problem} after {_LOOP_PERIODS_DEADLINE_S:g}s, the planner tick is unknown")
                self.get_logger().warning(f"{problem}, asking again", throttle_duration_sec=10.0)
                await asyncio.sleep(_LOOP_PERIODS_RETRY_S)
        finally:
            self.destroy_client(client.client)

    async def _snap_intervals(self) -> tuple[float, float]:
        """Planner tick and follow tick snapped to whole sim steps so lockstep chunks and ticks coincide."""
        requested = 1.0 / self._rate.value
        follow = min(requested, 1.0 / _FOLLOW_RATE_HZ)
        dt = await self._read_sim_step()
        if self._obs_manager is not None:
            self._obs_manager.follow_steps(dt)
        interval = max(1, round(requested / dt)) * dt
        if abs(interval - requested) > 1e-9:
            self.get_logger().info(
                f"planner_rate_hz={self._rate.value:g} snapped to {1.0 / interval:.3f} Hz "
                f"({interval:.4f}s, sim step {dt:g}s)"
            )
        return interval, max(1, round(follow / dt)) * dt

    # ------------------------------------------------------------------
    # Outbound control messages
    # ------------------------------------------------------------------

    def _send_control(self, frame: Frame) -> None:
        assert self._control_push is not None
        if self._dead is not None:
            raise _PlannerDiedError(self._dead)
        try:
            self._control_push.send_frame(encode_frame(frame))
        except BridgeError as exc:
            self._mark_dead(str(exc))
            raise _PlannerDiedError(str(exc)) from exc

    async def request_cancel(self) -> None:
        """Send Cancel and await CancelAck."""
        self._driving = False
        self._stop_execution()
        self._send_control(Cancel())
        with self._owed("cancel reply"):
            frame = await self._drain_until(CancelAck)
        if not isinstance(frame, CancelAck):
            raise ProtocolError(f"expected cancel_ack, got {frame!r}")

    async def request_reset(
        self,
        episode_id: str,
        initial_state: dict | None = None,
        at: Time | None = None,
        seed: int | None = None,
    ) -> None:
        """Send Reset, await ResetAck and count ticks from the sim time `at` (default now)."""
        t_before = self.sim_time
        async with self._turn:
            self._stop_execution()
            if self._obs_manager is not None:
                self._obs_manager.reset()
            self._send_control(Reset(episode_id=episode_id, initial_state=initial_state, seed=seed))
            with self._owed("reset reply"):
                frame = await self._drain_until(ResetAck)
            if not isinstance(frame, ResetAck):
                raise ProtocolError(f"expected reset_ack, got {frame!r}")
            self._signal = ""
            self._driving = True
            self._resets += 1
            self.lost_inputs = frozenset()
            self._given_up = frozenset()
            self.missed_inputs = {}
            self._aligned = False
            t_after = self.sim_time
            if self._ticks is not None and self._beat is not None:
                start = t_after if at is None else at
                self._ticks.restart(start)
                self._beat.pulse(stamp=start.to_msg())
        step_s = self._interval
        elapsed = (t_after - t_before).to_seconds()
        if elapsed > step_s:
            self.get_logger().warning(f"reset round-trip {elapsed:.3f}s > one sim step {step_s:.3f}s")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _filter_wire_features(self, features: dict) -> dict:
        """Drop features that aren't msgpack-serializable (raw ROS messages)."""
        out: dict = {}
        for key, value in features.items():
            if value is None or isinstance(value, (bool, int, float, str, bytes, np.ndarray, list, tuple, dict)):
                out[key] = value
                continue
            if key not in self._dropped_features_logged:
                self._dropped_features_logged.add(key)
                self.get_logger().warning(
                    f"dropping non-serializable feature {key!r}: {type(value).__module__}.{type(value).__name__} "
                    "(only emitted on first occurrence per key)"
                )
        return out

    @contextlib.contextmanager
    def _owed(self, what: str) -> typing.Iterator[None]:
        """Watch the planner's activity while it owes the reply `what`."""
        request = (next(self._request_ids), what)
        self._requests = (*self._requests, request)
        try:
            yield
        finally:
            self._requests = tuple(other for other in self._requests if other != request)

    def _patience(self, what: str) -> _Patience:
        return _Patience(self.event_loop, self.get_logger(), what, self._deadline_s)

    async def _drain_until(self, target: type) -> Frame:
        """Wait for a frame of `target` type from the ack queue."""
        patience = self._patience(target.__name__)
        while True:
            try:
                frame = await asyncio.wait_for(self._ack_queue.get(), timeout=patience.slice_s())
            except TimeoutError:
                if self._dead is not None:
                    raise _PlannerDiedError(self._dead) from None
                patience.check()
                continue
            if isinstance(frame, _PlannerDiedError):
                raise frame
            if isinstance(frame, target):
                return frame
            self.get_logger().warning(f"discarding unexpected frame while waiting for {target.__name__}: {frame!r}")

    @property
    def signal(self) -> str:
        """Latest signal the planner sent since the last reset, empty if none."""
        return self._signal

    def _publish_action(self, action: Action, features: dict) -> None:
        if action.signal:
            self._signal = action.signal
        if self._cmd_vel_pub is None:
            return
        if not self._driving or ("goal_pose" in features and features["goal_pose"] is None):
            self._send(geometry_msgs.msg.Twist())
            return
        if action.action_type == "discrete":
            self._start_move(action.command, float(action.amount), features)
            return
        if action.action_type in CHUNK_TYPES:
            self._start_chunk(action.action_type, action.chunk, features)
            return
        from arena_planners.bridge.projection import (  # noqa: PLC0415
            project_holonomic_to_diff_drive,
            unpack_differential_drive,
            unpack_omnidirectional,
        )

        msg = geometry_msgs.msg.Twist()
        if action.action_type == "differential_drive":
            try:
                v, omega = unpack_differential_drive(action.action)
            except ValueError as exc:
                self.get_logger().warning(str(exc))
                return
            msg.linear.x = v
            msg.angular.z = omega
        elif action.action_type == "omnidirectional":
            try:
                vx, vy, omega_in = unpack_omnidirectional(action.action)
            except ValueError as exc:
                self.get_logger().warning(str(exc))
                return
            robot_pose = features.get("robot_pose") if features else None
            if robot_pose is None or len(robot_pose) < 3:
                self.get_logger().warning("cannot apply omnidirectional action: robot_pose missing or malformed")
                return
            theta = float(robot_pose[2])
            if self._is_holonomic:
                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                msg.linear.x = vx * cos_t + vy * sin_t
                msg.linear.y = -vx * sin_t + vy * cos_t
                msg.angular.z = omega_in
            else:
                step_dt_s = 1.0 / float(self._rate.value)
                v, omega = project_holonomic_to_diff_drive(vx, vy, omega_in, theta, step_dt_s)
                msg.linear.x = v
                msg.angular.z = omega
        else:
            self.get_logger().warning(f"unknown action_type {action.action_type!r}")
            return
        self._clamp_to_limits(msg)
        self._send(msg)

    def _start_move(self, command: str, amount: float, features: dict) -> None:
        """Begin `command` and drive its first tick, or hold still for an empty or unusable command."""
        pose = self._robot_pose(features)
        if command and pose is None:
            self.get_logger().warning(f"cannot start discrete {command!r}: robot_pose missing or malformed")
        elif command and pose is not None:
            t_s = self.sim_time.to_seconds()
            try:
                move = start_move(command, pose, t_s, self._primitives, self._move_limits, amount)
            except ValueError as exc:
                self.get_logger().warning(f"{exc}, holding still")
            else:
                self._execution = move
                self._advance_execution(features, t_s)
                return
        self._publish_twist(0.0, 0.0)

    def _start_chunk(self, kind: str, entries: list[list[float]], features: dict) -> None:
        """Begin a `kind` chunk and drive its first tick, or hold still for an empty or unusable chunk."""
        if len(entries):
            t_s = self.sim_time.to_seconds()
            try:
                chunk = start_chunk(
                    kind, entries, self._robot_pose(features), t_s, self._chunk_config, self._chunk_limits
                )
            except ValueError as exc:
                self.get_logger().warning(f"cannot start {kind} chunk: {exc}, holding still")
            else:
                self._execution = chunk
                self._advance_execution(features, t_s)
                return
        self._publish_twist(0.0, 0.0)

    def _advance_execution(self, features: dict, t_s: float) -> bool:
        """Publish this tick's twist for the move or chunk in progress, True while it continues."""
        execution = self._execution
        assert execution is not None
        pose = self._robot_pose(features)
        if isinstance(execution, Move):
            step = step_move(execution, pose, t_s)
            what = f"discrete {execution.command!r}"
        else:
            step = step_chunk(execution, pose, t_s)
            what = f"{execution.kind} chunk"
        if step.timed_out:
            self.get_logger().warning(f"{what} timed out at sim t={t_s:.2f}s, ending it where the robot stands")
        if step.done:
            self._execution = None
        keeps_last_twist = step.done and not step.timed_out and not isinstance(execution, Move)
        if not keeps_last_twist:
            self._publish_twist(step.v, step.omega)
        return not step.done

    def _stop_execution(self) -> None:
        """Drop the move or chunk in progress and stop the robot."""
        self._execution = None
        self._publish_twist(0.0, 0.0)
        self._standing = None

    def _publish_twist(self, v: float, omega: float) -> None:
        if self._cmd_vel_pub is None:
            return
        msg = geometry_msgs.msg.Twist()
        msg.linear.x = v
        msg.angular.z = omega
        self._clamp_to_limits(msg)
        self._send(msg)

    @staticmethod
    def _robot_pose(features: dict) -> typing.Sequence[float] | None:
        pose = features.get("robot_pose") if features else None
        return pose if pose is not None and len(pose) >= 3 else None

    def _clamp_to_limits(self, msg: geometry_msgs.msg.Twist) -> None:
        """Scale the whole twist into the velocity envelope; one factor, so curvature is preserved."""
        if not self._velocity_limits:
            return

        def _scale(value: float, key: str) -> float:
            lo, hi = self._velocity_limits.get(key, (-math.inf, math.inf))
            if value > hi > 0.0:
                return hi / value
            if value < lo < 0.0:
                return lo / value
            return 1.0

        scale = min(
            _scale(msg.linear.x, "linear"),
            _scale(msg.linear.y, "lateral"),
            _scale(msg.angular.z, "angular"),
        )
        msg.linear.x *= scale
        msg.linear.y *= scale
        msg.angular.z *= scale
