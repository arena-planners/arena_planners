"""Activity of a process and its descendants, read from /proc."""

from __future__ import annotations

import contextlib
import os
import pathlib
import typing

_PROC = pathlib.Path("/proc")
_ACTIVE_STATES = frozenset("RDt")  # runnable, in uninterruptible I/O, held by a debugger
_STOPPED = "T"
_TCP_ESTABLISHED = "01"


class ProcessId(typing.NamedTuple):
    """A pid with its start time, which tells the process from a later one of the same pid."""

    pid: int
    started: int


class _Thread(typing.NamedTuple):
    state: str
    switches: str


def _stat(pid: int) -> list[str]:
    """The fields of /proc/<pid>/stat after the command name."""
    return (_PROC / str(pid) / "stat").read_text().rpartition(")")[2].split()


def process_tree(root: int) -> list[ProcessId]:
    """`root` and its descendants, parents first, empty once `root` is gone."""
    children: dict[int, list[ProcessId]] = {}
    top = None
    for entry in _PROC.glob("[0-9]*"):
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            fields = _stat(int(entry.name))
            process = ProcessId(int(entry.name), int(fields[19]))
            children.setdefault(int(fields[1]), []).append(process)
            if process.pid == root:
                top = process
    tree = [] if top is None else [top]
    for process in tree:
        tree.extend(children.get(process.pid, ()))
    return tree


def is_running(process: ProcessId) -> bool:
    """Whether `process` still runs, a zombie does not."""
    try:
        fields = _stat(process.pid)
    except (FileNotFoundError, ProcessLookupError):
        return False
    return int(fields[19]) == process.started and fields[0] not in "ZX"


def _threads(tree: list[ProcessId]) -> dict[str, _Thread]:
    threads: dict[str, _Thread] = {}
    for process in tree:
        for task in (_PROC / str(process.pid) / "task").iterdir():
            fields = dict(line.split(":", 1) for line in (task / "status").read_text().splitlines() if ":" in line)
            switches = f"{fields['voluntary_ctxt_switches'].strip()}+{fields['nonvoluntary_ctxt_switches'].strip()}"
            threads[f"{process.pid}/{task.name}"] = _Thread(fields["State"].strip()[0], switches)
    return threads


def _tcp_sockets(process: ProcessId) -> set[str]:
    """The established TCP connections in the network namespace of `process`, as its fd links name them."""
    net = _PROC / str(process.pid) / "net"
    rows = [
        row.split()
        for table in (net / "tcp", net / "tcp6")
        if table.exists()
        for row in table.read_text().splitlines()[1:]
    ]
    return {f"socket:[{row[9]}]" for row in rows if row[3] == _TCP_ESTABLISHED}


def _connected(tree: list[ProcessId]) -> bool:
    """Whether a process of `tree` holds an established TCP connection."""
    for process in tree:
        sockets = _tcp_sockets(process)
        if sockets and any(os.readlink(fd) in sockets for fd in (_PROC / str(process.pid) / "fd").iterdir()):
            return True
    return False


class ActivityWatch:
    """Counts the looks in a row at which nothing in a process tree had run since the look before.

    A tree that cannot be read counts as active, and so does one with a TCP connection and nothing stopped in it.
    """

    def __init__(self, root: int) -> None:
        self._root = root
        self._tree: list[ProcessId] = []
        self._threads: dict[str, _Thread] = {}
        self.idle_looks = 0

    def restart(self) -> None:
        self._threads = {}
        self.idle_looks = 0

    def look(self) -> int:
        """Look once, returns `idle_looks`."""
        self.idle_looks = 0 if self._active() else self.idle_looks + 1
        return self.idle_looks

    def _active(self) -> bool:
        before = self._threads
        try:
            self._tree = process_tree(self._root)
            self._threads = _threads(self._tree)
            states = {thread.state for thread in self._threads.values()}
            if not self._threads or self._threads != before or states & _ACTIVE_STATES:
                return True
            return _STOPPED not in states and _connected(self._tree)
        except (OSError, KeyError, ValueError, IndexError):
            self._threads = {}
            return True

    def __str__(self) -> str:
        """The pids of the last look, each with the state of its main thread."""
        return ", ".join(
            f"{process.pid} ({self._threads[f'{process.pid}/{process.pid}'].state})" for process in self._tree
        )
