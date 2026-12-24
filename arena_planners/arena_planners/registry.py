"""Planner registry: names, paths, and status from .gitmodules `planner=` tags unioned with local planner dirs."""

from __future__ import annotations

import configparser
import warnings
from pathlib import Path

_SDK = "arena_planners"
PLANNERS_SUBDIR = f"{_SDK}/planners"
DETECTORS_SUBDIR = f"{_SDK}/detectors"
_MARKER = "planner.py"


def workspace_root(hint: Path | None = None) -> Path:
    from arena_planners.resolver import _find_workspace_root  # noqa: PLC0415

    return _find_workspace_root(hint)


def submodule_paths(root: Path) -> dict[str, list[str]]:
    """Planner name -> submodule paths (relative to root) from arena_planners/.gitmodules planner= tags."""
    cfg = configparser.ConfigParser()
    cfg.read(root / _SDK / ".gitmodules")
    out: dict[str, list[str]] = {}
    for section in cfg.sections():
        if not section.startswith("submodule "):
            continue
        path = cfg[section].get("path", "").strip()
        if not path:
            continue
        for name in cfg[section].get("planner", "").split():
            out.setdefault(name, []).append(f"{_SDK}/{path}")
    return out


def kinds(root: Path) -> dict[str, str]:
    """Planner name -> kind ('nav2', 'bridge', ...) from .gitmodules `kind=` tags, default 'bridge'."""
    cfg = configparser.ConfigParser()
    cfg.read(root / _SDK / ".gitmodules")
    out: dict[str, str] = {}
    for section in cfg.sections():
        if not section.startswith("submodule "):
            continue
        kind = cfg[section].get("kind", "bridge").strip()
        for name in cfg[section].get("planner", "").split():
            out[name] = kind
    return out


def local_planners(root: Path) -> list[str]:
    """Planner names from local dirs (a `planner.py`) under the planners subdir, excluding registered submodules."""
    pdir = root / PLANNERS_SUBDIR
    if not pdir.is_dir():
        return []
    registered = set(submodule_paths(root))
    names: list[str] = []
    for entry in sorted(pdir.iterdir()):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name.endswith("_wrap"):
            continue
        if entry.name not in registered and (entry / _MARKER).is_file():
            names.append(entry.name)
    return names


def all_planners(root: Path) -> list[str]:
    """All planner names: registered submodules unioned with local planner dirs."""
    return sorted(set(submodule_paths(root)) | set(local_planners(root)))


def submodule_status(root: Path) -> dict[str, str]:
    """Submodule path -> 'init' | 'uninit' per arena_planners/.gitmodules entry, 'init' when the path holds a `.git`."""
    cfg = configparser.ConfigParser()
    cfg.read(root / _SDK / ".gitmodules")
    status: dict[str, str] = {}
    for section in cfg.sections():
        path = cfg[section].get("path", "").strip()
        if section.startswith("submodule ") and path:
            rel = f"{_SDK}/{path}"
            status[rel] = "init" if (root / rel / ".git").exists() else "uninit"
    return status


def planner_dir(name: str, root: Path) -> Path | None:
    """Directory for a planner: its submodule path, else a local planner dir. None if neither exists."""
    for path in submodule_paths(root).get(name, []):
        candidate = root / path
        if candidate.is_dir():
            return candidate
    local = root / PLANNERS_SUBDIR / name
    if (local / _MARKER).is_file():
        return local
    return None


def detector_dir(name: str, root: Path) -> Path | None:
    """Directory of the people detector `name`, None when its submodule is not checked out."""
    path = root / DETECTORS_SUBDIR / name
    return path if (path / "detector.yaml").is_file() else None


def aliases(root: Path) -> dict[str, str]:
    """Alias -> planner name from the `aliases:` lists of the planner.yaml files present."""
    import yaml  # noqa: PLC0415

    out: dict[str, str] = {}
    for name in all_planners(root):
        pdir = planner_dir(name, root)
        manifest = pdir / "planner.yaml" if pdir is not None else None
        if manifest is None or not manifest.is_file():
            continue
        for alias in (yaml.safe_load(manifest.read_text()) or {}).get("aliases") or []:
            out[str(alias)] = name
    return out


def canonical(name: str, root: Path) -> str:
    """The planner `name` stands for: itself when registered, else the planner listing it under `aliases:`."""
    if name in all_planners(root):
        return name
    target = aliases(root).get(name)
    if target is None:
        return name
    warnings.warn(f"planner '{name}' is an alias of '{target}', using {target}", UserWarning, stacklevel=2)
    return target
