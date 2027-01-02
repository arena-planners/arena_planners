"""Tests for the `setup:` steps of a planner, with real scripts, stores and links."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from arena_planners import setup_steps
from arena_planners.setup_steps import SetupError

_COPY = '#!/bin/sh\necho run >> "$LOG"\nmkdir "$SETUP_OUT" && cp data.txt "$SETUP_OUT"\n'


def _planner(root: Path, script: str = _COPY, **extra: object) -> Path:
    planner = root / "toy"
    planner.mkdir(parents=True)
    (planner / "data.txt").write_text("one")
    (planner / "make.sh").write_text(script)
    (planner / "make.sh").chmod(0o755)
    options = "".join(f", {key}: {value}" for key, value in extra.items())
    (planner / "planner.yaml").write_text(f"setup:\n  - {{name: result, run: make.sh, inputs: [data.txt]{options}}}\n")
    return planner


@pytest.fixture(autouse=True)
def log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name, value in {"ARENA_WEIGHTS_CACHE": "cache", "HOST_ARENA_WS_DIR": "ws", "LOG": "log"}.items():
        monkeypatch.setenv(name, str(tmp_path / value))
    for name in ("AMENT_CMAKE_VENV_UV_STORE", "AMENT_CMAKE_VENV_UV_STORE_VIEW"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "log").touch()
    return tmp_path / "log"


def _runs(log: Path) -> int:
    return len(log.read_text().splitlines())


def _entry(planner: Path) -> Path:
    return Path(os.readlink(planner / "setup" / "result"))


def test_a_finished_step_runs_once_and_again_only_for_changed_inputs(tmp_path: Path, log: Path):
    planner = _planner(tmp_path)
    assert setup_steps.missing(planner) == ["result"]
    assert list(setup_steps.run(planner)) == [("result", "built")]
    assert list(setup_steps.run(planner)) == [("result", "ready")]
    assert (_runs(log), setup_steps.missing(planner)) == (1, [])
    (planner / "data.txt").write_text("two")
    assert setup_steps.missing(planner) == ["result"]
    assert list(setup_steps.run(planner)) == [("result", "built")]
    assert (planner / "setup" / "result" / "data.txt").read_text() == "two"


def test_a_planner_added_again_reuses_the_result(tmp_path: Path, log: Path):
    list(setup_steps.run(_planner(tmp_path / "first")))
    assert list(setup_steps.run(_planner(tmp_path / "second"))) == [("result", "reused")]
    assert _runs(log) == 1


def test_a_failed_step_is_not_done(tmp_path: Path):
    planner = _planner(tmp_path, '#!/bin/sh\nmkdir "$SETUP_OUT"\nexit 7\n')
    with pytest.raises(SetupError, match=r"make\.sh exited 7"):
        list(setup_steps.run(planner))
    assert setup_steps.missing(planner) == ["result"]
    assert [path.name for path in setup_steps.results_root().iterdir()] == [".locks"]


def test_a_killed_step_runs_again(tmp_path: Path, log: Path):
    planner = _planner(tmp_path, _COPY + '[ -e "$LOG.again" ] || { touch "$LOG.again"; exec sleep 60; }\n')
    code = f"import pathlib, arena_planners.setup_steps as s; list(s.run(pathlib.Path({str(planner)!r})))"
    process = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    deadline = time.monotonic() + 30
    while not Path(f"{log}.again").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    assert setup_steps.missing(planner) == ["result"]
    assert list(setup_steps.run(planner)) == [("result", "built")]
    assert setup_steps.missing(planner) == []


def test_too_little_room_is_refused_before_anything_runs(tmp_path: Path, log: Path):
    planner = _planner(tmp_path, disk_gb=10**7, memory_gb=10**6)
    with pytest.raises(SetupError, match=r"10000000 GB of free disk .* and 1000000 GB of free memory and swap"):
        setup_steps.check_room(planner)
    with pytest.raises(SetupError):
        list(setup_steps.run(planner))
    assert _runs(log) == 0


def test_a_step_yields_to_everything_else(tmp_path: Path):
    script = '#!/bin/sh\nmkdir "$SETUP_OUT" && cd "$SETUP_OUT" && cat /proc/self/oom_score_adj > oom && nice > nice\n'
    planner = _planner(tmp_path, script)
    list(setup_steps.run(planner))
    result = planner / "setup" / "result"
    assert ((result / "oom").read_text(), (result / "nice").read_text()) == ("1000\n", "19\n")


def test_a_step_that_reaches_into_swap_says_so(tmp_path: Path, capfd: pytest.CaptureFixture[str]):
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    free, swap = (int(meminfo[name].split()[0]) * 1024 / 10**9 for name in ("MemAvailable", "SwapFree"))
    if swap < 4:
        pytest.skip("needs 4 GB of free swap")
    planner = _planner(tmp_path, memory_gb=free + swap / 2)
    try:
        list(setup_steps.run(planner))
    except SetupError:
        pytest.skip("the container's memory limit is below the machine's")
    assert "the rest goes to swap, which can be slow" in capfd.readouterr().out


def test_a_venv_goes_to_the_venv_store_and_is_linked_through_its_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store, view = tmp_path / "store", tmp_path / "view"
    store.mkdir()
    view.symlink_to(store)
    monkeypatch.setenv("AMENT_CMAKE_VENV_UV_STORE", str(store))
    monkeypatch.setenv("AMENT_CMAKE_VENV_UV_STORE_VIEW", str(view))
    script = '#!/bin/sh\nmkdir -p "$SETUP_OUT/bin" && touch "$SETUP_OUT/bin/python"\n'
    planner = _planner(tmp_path, script, venv="true")
    assert list(setup_steps.run(planner)) == [("result", "built")]
    assert _entry(planner).parent == view
    assert (store / _entry(planner).name / ".complete").is_file()


def test_sweep_spares_linked_results_other_workspaces_and_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    planner = _planner(tmp_path)
    list(setup_steps.run(planner))
    entry = _entry(planner)
    download = setup_steps.results_root().parent / ("0" * 64)
    foreign = setup_steps.results_root() / "foreign"
    foreign.mkdir()
    download.write_text("weights")
    assert setup_steps.sweep({entry.name}) == ([], [])
    monkeypatch.setenv("HOST_ARENA_WS_DIR", str(tmp_path / "other"))
    (planner / "setup" / "result").unlink()
    list(setup_steps.run(planner))
    assert setup_steps.sweep(set()) == ([], [entry.name])
    assert setup_steps.sweep(set()) == ([], [entry.name])
    monkeypatch.setenv("HOST_ARENA_WS_DIR", str(tmp_path / "ws"))
    assert setup_steps.sweep(set()) == ([entry.name], [])
    assert (entry.exists(), download.is_file(), foreign.is_dir()) == (False, True, True)


@pytest.mark.parametrize(
    "item", ["{name: a/b, run: x}", "{name: a}", "{name: a, run: ../x}", "{name: a, run: x, when: y}"]
)
def test_a_bad_declaration_is_refused(tmp_path: Path, item: str):
    (tmp_path / "planner.yaml").write_text(f"setup:\n  - {item}\n")
    with pytest.raises(SetupError):
        setup_steps.read(tmp_path)
