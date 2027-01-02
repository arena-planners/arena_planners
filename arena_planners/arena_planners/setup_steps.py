"""Run a planner's `setup:` steps, each result built once into a store and linked into the planner."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from arena_planners import weights

LINKS = "setup"
COMPLETE = ".complete"
USERS = ".users"
_KEYS = frozenset({"name", "run", "inputs", "venv", "disk_gb", "memory_gb"})
_HOST_PYTHON_ENV = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")
_SKIPPED = frozenset({"__pycache__", ".venv"})
_GB = 10**9


class SetupError(RuntimeError):
    """A setup step that is declared wrong, lacks room or ended with an error."""


@dataclass(frozen=True)
class Step:
    """One item of `setup:`, its result linked at `setup/<name>` in the planner."""

    name: str
    run: str
    inputs: tuple[str, ...] = ()
    venv: bool = False
    disk_gb: float = 0.0
    memory_gb: float = 0.0


@dataclass(frozen=True)
class Store:
    """Where results lie and the path the links show them under."""

    path: Path
    view: Path


def _inside(value: object, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise SetupError(f"{where} must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise SetupError(f"{where} must be a relative path inside the planner dir")
    return value


def _step(item: object, where: str) -> Step:
    if not isinstance(item, dict):
        raise SetupError(f"{where}: expected a mapping")
    if unknown := sorted(set(item) - _KEYS):
        raise SetupError(f"{where}: unknown keys {unknown}, allowed {sorted(_KEYS)}")
    name = _inside(item.get("name"), f"{where}: `name`")
    if "/" in name or name.startswith("."):
        raise SetupError(f"{where}: `name` must be a plain file name")
    inputs = item.get("inputs") or []
    if not isinstance(inputs, list):
        raise SetupError(f"{where}: `inputs` must be a list")
    return Step(
        name=name,
        run=_inside(item.get("run"), f"{where}: `run`"),
        inputs=tuple(_inside(path, f"{where}: `inputs`") for path in inputs),
        venv=bool(item.get("venv", False)),
        disk_gb=float(item.get("disk_gb", 0)),
        memory_gb=float(item.get("memory_gb", 0)),
    )


def read(planner_dir: Path) -> list[Step]:
    """The validated steps of `<planner_dir>/planner.yaml`, empty if it declares none."""
    import yaml

    path = planner_dir / "planner.yaml"
    if not path.is_file():
        return []
    items = (yaml.safe_load(path.read_text()) or {}).get("setup") or []
    if not isinstance(items, list):
        raise SetupError(f"{path}: `setup` must be a list")
    steps = [_step(item, f"{path}: setup[{i}]") for i, item in enumerate(items)]
    names = [step.name for step in steps]
    if dupes := sorted({name for name in names if names.count(name) > 1}):
        raise SetupError(f"{path}: duplicate setup names {dupes}")
    return steps


def results_root(env: Mapping[str, str] = os.environ) -> Path:
    """Where results other than venvs lie, beside the downloaded weights."""
    return weights.cache_root(env) / "setup"


def store(step: Step, env: Mapping[str, str] = os.environ) -> Store:
    """The venv store of the workspace for a venv when there is one, else `results_root`."""
    venvs = env.get("AMENT_CMAKE_VENV_UV_STORE")
    if step.venv and venvs:
        return Store(Path(venvs), Path(env.get("AMENT_CMAKE_VENV_UV_STORE_VIEW") or venvs))
    return Store(results_root(env), results_root(env))


def _files(path: Path) -> Iterator[Path]:
    if path.is_dir():
        for child in sorted(path.iterdir()):
            if child.name not in _SKIPPED:
                yield from _files(child)
    else:
        yield path


def digest(planner_dir: Path, step: Step) -> str:
    """Hash of the step's script and inputs."""
    files = {
        file.relative_to(planner_dir).as_posix(): weights.sha256_file(file)
        for name in (step.run, *step.inputs)
        for file in _files(planner_dir / name)
    }
    key = {"format": 1, "run": step.run, "venv": step.venv, "files": files}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def missing(planner_dir: Path) -> list[str]:
    """Names of the steps whose result is not built for the current inputs or not linked."""
    return [step.name for step in read(planner_dir) if not _ready(planner_dir, step)]


def _ready(planner_dir: Path, step: Step) -> bool:
    link = planner_dir / LINKS / step.name
    target = store(step).view / digest(planner_dir, step)
    return link.is_symlink() and Path(os.readlink(link)) == target and _usable(target, step)


def _usable(entry: Path, step: Step) -> bool:
    return (entry / COMPLETE).is_file() and (not step.venv or (entry / "bin" / "python").exists())


def _free_memory() -> tuple[int, int]:
    """Bytes a new process can take without and with swap, by the machine and by the container's limit."""
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    free, swap = (int(meminfo[name].split()[0]) * 1024 for name in ("MemAvailable", "SwapFree"))
    limit = free + swap
    group = Path("/sys/fs/cgroup")
    with contextlib.suppress(OSError, ValueError):
        stat = dict(line.split() for line in (group / "memory.stat").read_text().splitlines())
        used = int((group / "memory.current").read_text()) - int(stat["inactive_file"])
        limit = min(limit, int((group / "memory.max").read_text()) - used)
    return min(free, limit), limit


def _existing(path: Path) -> Path:
    while not path.exists():
        path = path.parent
    return path


def check_room(planner_dir: Path) -> None:
    """Raise when the steps still to run need more disk or memory than is free."""
    steps = [step for step in read(planner_dir) if not _usable(store(step).path / digest(planner_dir, step), step)]
    disks: dict[int, tuple[Path, float]] = {}
    for step in steps:
        path = _existing(store(step).path)
        disks[path.stat().st_dev] = (path, disks.get(path.stat().st_dev, (path, 0.0))[1] + step.disk_gb)
    short = [
        f"{need:.0f} GB of free disk on {path}, there are {shutil.disk_usage(path).free / _GB:.1f} GB"
        for path, need in disks.values()
        if need * _GB > shutil.disk_usage(path).free
    ]
    need = max((step.memory_gb for step in steps), default=0.0)
    if need * _GB > (free := _free_memory()[1]):
        short.append(f"{need:.0f} GB of free memory and swap, there are {free / _GB:.1f} GB")
    if short:
        raise SetupError("its setup needs " + " and ".join(short))


@contextlib.contextmanager
def locked(root: Path, name: str) -> Iterator[None]:
    """Hold the lock of one store entry."""
    (root / ".locks").mkdir(parents=True, exist_ok=True)
    with (root / ".locks" / name).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _step_aside() -> None:
    os.nice(19)
    Path("/proc/self/oom_score_adj").write_text("1000")


def _execute(planner_dir: Path, step: Step, out: Path) -> None:
    env = {key: value for key, value in os.environ.items() if key not in _HOST_PYTHON_ENV}
    if step.memory_gb * _GB > (free := _free_memory()[0]):
        print(
            f"{planner_dir.name}: setup {step.name} needs {step.memory_gb:.0f} GB of memory and {free / _GB:.1f} GB "
            "are free, the rest goes to swap, which can be slow",
            flush=True,
        )
    rc = subprocess.run(
        [str(planner_dir / step.run)],
        cwd=planner_dir,
        env={**env, "SETUP_OUT": str(out)},
        check=False,
        preexec_fn=_step_aside,
    ).returncode
    if rc:
        raise SetupError(f"{step.run} exited {rc}")
    if not out.is_dir():
        raise SetupError(f"{step.run} left no directory at $SETUP_OUT")


def _build(planner_dir: Path, step: Step, root: Path, name: str) -> None:
    tmp = root / f".tmp-{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        _execute(planner_dir, step, tmp)
        (tmp / COMPLETE).touch()
        shutil.rmtree(root / name, ignore_errors=True)
        os.rename(tmp, root / name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _restore_python(entry: Path) -> None:
    """Install the interpreter a shared venv was built on where this container lacks it."""
    config = dict(line.split(" = ", 1) for line in (entry / "pyvenv.cfg").read_text().splitlines() if " = " in line)
    subprocess.run(["uv", "python", "install", config["version_info"]], check=False)


def _link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    tmp = link.with_name(f".{link.name}-{os.getpid()}")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    os.replace(tmp, link)


def workspace(env: Mapping[str, str] = os.environ) -> str:
    """This workspace's path on the host, the same in its forks."""
    return env.get("HOST_ARENA_WS_DIR") or env.get("ARENA_WS_DIR") or ""


def users(entry: Path) -> list[str]:
    """Workspaces that linked a result."""
    path = entry / USERS
    return path.read_text().splitlines() if path.is_file() else []


def run(planner_dir: Path) -> Iterator[tuple[str, str]]:
    """Bring every step up to date, yielding its name and `ready`, `reused` or `built`."""
    for step in read(planner_dir):
        if _ready(planner_dir, step):
            yield step.name, "ready"
            continue
        place, name = store(step), digest(planner_dir, step)
        entry, action = place.path / name, "reused"
        with locked(place.path, name):
            if step.venv and (entry / COMPLETE).is_file() and not _usable(entry, step):
                _restore_python(entry)
            if not _usable(entry, step):
                check_room(planner_dir)
                _build(planner_dir, step, place.path, name)
                action = "built"
            if place.path == results_root() and workspace() not in (known := users(entry)):
                (entry / USERS).write_text("".join(f"{user}\n" for user in (*known, workspace())))
        _link(planner_dir / LINKS / step.name, place.view / name)
        if not _ready(planner_dir, step):
            raise SetupError(f"{step.name}: {place.view} does not show {name} from {place.path}")
        yield step.name, action


def sweep(referenced: set[str]) -> tuple[list[str], list[str]]:
    """Delete unlinked results only this workspace used, returning the deleted and the kept names."""
    root, here = results_root(), workspace()
    removed: list[str] = []
    kept: list[str] = []
    for tmp in root.glob(".tmp-*"):
        with (root / ".locks" / tmp.name.removeprefix(".tmp-")).open("a") as f, contextlib.suppress(BlockingIOError):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            shutil.rmtree(tmp)
    for entry in sorted(root.iterdir()) if root.is_dir() else []:
        if entry.name.startswith(".") or not (entry / COMPLETE).is_file() or entry.name in referenced:
            continue
        with locked(root, entry.name):
            if (known := users(entry)) == [here]:
                shutil.rmtree(entry)
                removed.append(entry.name)
            else:
                if here in known:
                    (entry / USERS).write_text("".join(f"{user}\n" for user in known if user != here))
                kept.append(entry.name)
    return removed, kept
