"""Activity of real process trees: at work, idle, waiting for a server, stopped and deadlocked."""

from __future__ import annotations

import os
import pathlib
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator

import pytest

from arena_planners.bridge.activity import ActivityWatch, is_running, process_tree

LOOKS = 4
LOOK_PERIOD_S = 0.3

POLLING = "import time\nwhile True: time.sleep(0.1)"
COMPUTING = "while True: pass"
DEADLOCKED = "import threading\nlock = threading.Lock()\nlock.acquire()\nlock.acquire()"
WAITING_FOR_SERVER = "import socket\nsocket.create_connection(('127.0.0.1', {port})).recv(1)"


@pytest.fixture()
def spawn() -> Iterator[Callable[[str], int]]:
    """Run code in a python process behind a shell, as `ros2 run` runs a planner, and return the pid of the shell."""
    shells: list[subprocess.Popen] = []

    def _spawn(code: str) -> int:
        shell = subprocess.Popen(["bash", "-c", '"$0" -c "$1"; true', sys.executable, code])
        shells.append(shell)
        deadline = time.monotonic() + 30.0
        while len(process_tree(shell.pid)) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(1.0)
        return shell.pid

    yield _spawn
    for shell in shells:
        for process in reversed(process_tree(shell.pid)):
            os.kill(process.pid, signal.SIGKILL)
        shell.wait()


def _stop_planner(root: int) -> None:
    pid = process_tree(root)[-1].pid
    os.kill(pid, signal.SIGSTOP)
    deadline = time.monotonic() + 30.0
    while pathlib.Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "T":
        assert time.monotonic() < deadline
        time.sleep(0.02)


def _idle_looks(root: int) -> int:
    watch = ActivityWatch(root)
    watch.look()
    for _ in range(LOOKS):
        time.sleep(LOOK_PERIOD_S)
        watch.look()
    return watch.idle_looks


def _becomes_idle(root: int) -> bool:
    """Whether LOOKS looks in a row find nothing active within 30 s, a stop can still wake the shell once."""
    watch = ActivityWatch(root)
    deadline = time.monotonic() + 30.0
    while watch.look() < LOOKS and time.monotonic() < deadline:
        time.sleep(LOOK_PERIOD_S)
    return watch.idle_looks == LOOKS


@pytest.mark.parametrize("code", [POLLING, COMPUTING], ids=["polling", "computing"])
def test_a_planner_at_work_is_active(spawn, code):
    assert _idle_looks(spawn(code)) == 0


@pytest.mark.parametrize("code", [POLLING, COMPUTING], ids=["polling", "computing"])
def test_a_stopped_planner_is_idle(spawn, code):
    root = spawn(code)
    _stop_planner(root)
    assert _becomes_idle(root)


def test_a_deadlocked_planner_is_idle(spawn):
    assert _becomes_idle(spawn(DEADLOCKED))


def test_a_planner_that_waits_for_a_server_is_idle_only_once_stopped(spawn):
    with socket.create_server(("127.0.0.1", 0)) as server:
        root = spawn(WAITING_FOR_SERVER.format(port=server.getsockname()[1]))
        server.settimeout(30.0)
        connection, _ = server.accept()
        with connection:
            assert _idle_looks(root) == 0
            _stop_planner(root)
            assert _becomes_idle(root)


def test_a_tree_that_cannot_be_read_is_active():
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    assert _idle_looks(gone.pid) == 0


def test_a_later_process_of_the_same_pid_is_another_one():
    process = process_tree(os.getpid())[0]
    assert is_running(process)
    assert not is_running(process._replace(started=process.started + 1))
