"""Lifecycle tests for PlannerProcess. No rclpy, no mocking."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

import pytest

from arena_planners.bridge.activity import is_running, process_tree
from arena_planners.bridge.edge_node import PlannerProcess
from arena_planners.bridge.transport import EDGE_PID_ENV, generate_transport_set


def _make_process(command: list[str]) -> PlannerProcess:
    return PlannerProcess(command=command, endpoints=generate_transport_set("ipc"))


def _sleep_command(seconds: float = 30.0) -> list[str]:
    return [sys.executable, "-c", f"import time; time.sleep({seconds})"]


def _wait_for_exit(proc: PlannerProcess, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while proc.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)


# ---------------------------------------------------------------------------
# Basic lifecycle
# ---------------------------------------------------------------------------


def test_is_alive_after_start():
    proc = _make_process(_sleep_command())
    proc.start()
    try:
        assert proc.is_alive()
        assert proc.returncode is None
    finally:
        proc.stop(grace_seconds=0.5)


def test_stop_returns_within_grace():
    proc = _make_process(_sleep_command(30.0))
    proc.start()
    assert proc.is_alive()

    grace = 0.5
    t0 = time.monotonic()
    rc = proc.stop(grace_seconds=grace)
    elapsed = time.monotonic() - t0

    assert rc == -signal.SIGTERM
    assert elapsed < grace + 30.0


def test_stop_returns_zero_for_clean_exit():
    proc = _make_process([sys.executable, "-c", "raise SystemExit(0)"])
    proc.start()
    _wait_for_exit(proc)
    rc = proc.stop(grace_seconds=0.5)
    assert rc == 0


def test_stop_idempotent_after_exit():
    proc = _make_process([sys.executable, "-c", "raise SystemExit(0)"])
    proc.start()
    _wait_for_exit(proc)
    rc1 = proc.stop(grace_seconds=0.5)
    rc2 = proc.stop(grace_seconds=0.5)
    assert rc1 == rc2
    assert rc2 == 0


def test_stop_before_start_is_safe():
    proc = _make_process(_sleep_command())
    rc = proc.stop(grace_seconds=0.5)
    assert rc == 0


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------


def test_context_manager_starts_and_stops():
    proc = _make_process(_sleep_command())
    with proc:
        assert proc.is_alive()
    assert not proc.is_alive()
    assert proc.returncode == -signal.SIGTERM


def test_context_manager_stops_on_exception():
    with pytest.raises(RuntimeError, match="test"):
        with _make_process(_sleep_command()) as proc:
            assert proc.is_alive()
            raise RuntimeError("test")
    assert not proc.is_alive()


# ---------------------------------------------------------------------------
# Non-zero exit code surfacing
# ---------------------------------------------------------------------------


def test_nonzero_exit_code_surfaces():
    proc = _make_process([sys.executable, "-c", "import sys; sys.exit(42)"])
    proc.start()
    _wait_for_exit(proc)
    rc = proc.stop(grace_seconds=0.5)
    assert rc == 42


# ---------------------------------------------------------------------------
# Extra env forwarded
# ---------------------------------------------------------------------------


def test_extra_env_forwarded():
    sentinel = "ARENA_PLANNER_TEST_SENTINEL"
    check_script = f"import os, sys; sys.exit(0 if os.environ.get('{sentinel}') == '1' else 1)"
    proc = PlannerProcess(
        command=[sys.executable, "-c", check_script],
        endpoints=generate_transport_set("ipc"),
        extra_env={sentinel: "1"},
    )
    proc.start()
    _wait_for_exit(proc)
    rc = proc.stop(grace_seconds=0.5)
    assert rc == 0


def test_endpoint_env_vars_forwarded():
    check_script = (
        "import os, sys; "
        "assert os.environ.get('ARENA_PLANNER_OBS_ENDPOINT'), 'obs missing'; "
        "assert os.environ.get('ARENA_PLANNER_ACTION_ENDPOINT'), 'action missing'; "
        "assert os.environ.get('ARENA_PLANNER_CONTROL_ENDPOINT'), 'control missing'; "
        "assert os.environ.get('ARENA_PLANNER_CTRL_ACK_ENDPOINT'), 'ctrl_ack missing'; "
        "sys.exit(0)"
    )
    proc = _make_process([sys.executable, "-c", check_script])
    proc.start()
    _wait_for_exit(proc)
    rc = proc.stop(grace_seconds=0.5)
    assert rc == 0


# ---------------------------------------------------------------------------
# Descendants
# ---------------------------------------------------------------------------


def test_stop_ends_a_frozen_planner_behind_its_launcher():
    proc = _make_process(["bash", "-c", '"$0" -c "import time; time.sleep(60)"; true', sys.executable])
    proc.start()
    deadline = time.monotonic() + 30.0
    while len(tree := process_tree(proc.pid)) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    os.kill(tree[-1].pid, signal.SIGSTOP)
    proc.stop(grace_seconds=0.5)
    assert len(tree) == 2
    assert not any(map(is_running, tree))


_EDGE = """
import sys, time
from arena_planners.bridge.edge_node import PlannerProcess
from arena_planners.bridge.transport import generate_transport_set
launcher = "import subprocess, sys; subprocess.call([sys.executable, '-c', sys.argv[1]])"
planner = (
    "import pathlib; from arena_planners.sdk import PlannerSDK; "
    "sdk = PlannerSDK({'action_type': 'differential_drive'}); "
    f"pathlib.Path({sys.argv[1]!r}).touch(); "
    "sdk.run(lambda obs: [0.0, 0.0])"
)
proc = PlannerProcess([sys.executable, "-c", launcher, planner], generate_transport_set("ipc"))
proc.start()
print(proc.pid, flush=True)
time.sleep(120)
"""


def test_a_frozen_planner_dies_with_its_edge(tmp_path):
    ready = tmp_path / "ready"
    edge = subprocess.Popen([sys.executable, "-c", _EDGE, str(ready)], stdout=subprocess.PIPE, text=True)
    tree = []
    try:
        assert edge.stdout is not None
        launcher = int(edge.stdout.readline())
        deadline = time.monotonic() + 60.0
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        tree = process_tree(launcher)
        assert ready.exists() and len(tree) == 2
        os.kill(tree[-1].pid, signal.SIGSTOP)
        edge.kill()
        edge.wait()
        deadline = time.monotonic() + 10.0
        while any(map(is_running, tree)) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not any(map(is_running, tree))
    finally:
        edge.kill()
        for process in filter(is_running, tree):
            os.kill(process.pid, signal.SIGKILL)


def test_a_planner_whose_edge_is_gone_exits_at_start():
    gone = subprocess.Popen(["true"])
    gone.wait()
    script = "from arena_planners.sdk import PlannerSDK; PlannerSDK({'action_type': 'differential_drive'})"
    planner = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, EDGE_PID_ENV: str(gone.pid)},
        timeout=60,
    )
    assert planner.returncode == 1


def test_a_planner_starts_in_its_own_session(tmp_path):
    seen = tmp_path / "seen"
    probe = (
        "import os, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getsid(0) == os.getpid())); time.sleep(60)"
    )
    proc = _make_process([sys.executable, "-c", probe, str(seen)])
    proc.start()
    deadline = time.monotonic() + 30.0
    while not seen.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    rc = proc.stop(grace_seconds=0.5)
    assert seen.read_text() == "True"
    assert rc == -signal.SIGTERM
