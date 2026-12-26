"""Draws the data flow chart from the planner manifests: flow.py [--planners DIR]"""

import argparse
import re
from pathlib import Path

import yaml

MEDIA = Path(__file__).resolve().parent
ROOT = MEDIA.parent
NAMES = {
    "hmpnav": "HMPNav",
    "height": "HEIGHT",
    "gensafenav": "GenSafeNav",
    "crowdsurfer": "CrowdSurfer",
    "her-drl": "HeR-DRL",
    "scope": "SCOPE",
    "sicnav": "SICNav",
    "attngraph": "AttnGraph",
    "navistar": "NaviSTAR",
    "drlvo": "DRL-VO",
    "cd-sarl": "CD-SARL",
    "rlrvo": "RL-RVO",
    "dsrnn": "DS-RNN",
    "navrep": "NavRep",
    "hateb": "CoHAN",
    "kdma": "KDMA",
    "cadrl": "GA3C-CADRL",
    "socialnav": "SocialNav",
    "navdp": "NavDP",
    "citywalker": "CityWalker",
    "xmobility": "X-Mobility",
    "viplanner": "ViPlanner",
    "iplanner": "iPlanner",
    "omnivla": "OmniVLA",
    "omnivla-edge": "OmniVLA-edge",
    "streamvln": "StreamVLN",
    "navid": "NaVid",
    "navila": "NaVILA",
    "pi05": "\u03c00.5",
    "cma": "CMA",
}
LANES = {
    "people": ("People", "#c00010", "#ff5a5a"),
    "scan": ("Scan", "#a35c00", "#f0a030"),
    "rgb": ("RGB", "#1a7f4b", "#3fc380"),
    "depth": ("Depth", "#4a7800", "#a5cf3a"),
    "walls": ("Walls", "#7a5c48", "#c5a186"),
    "state": ("Odometry", "#0b7285", "#3bc9db"),
    "pose": ("Pose", "#0a58ca", "#6ea8fe"),
    "goal": ("Goal", "#b0287a", "#f783c4"),
    "plan": ("Global Plan", "#8a3ab9", "#cf8bf3"),
    "costmap": ("Costmap", "#8c6d00", "#d9b92f"),
    "subgoal": ("Subgoal", "#5f3dc4", "#a78bfa"),
    "text": ("Instruction", "#444c56", "#c9d1d9"),
}
ACTIONS = {"differential_drive": "v, \u03c9", "omnidirectional": "vx, vy, \u03c9", "waypoints": "Waypoints", "velocity_chunk": "Velocity Sequence", "discrete": "Steps", "nav2": "Nav2 Controller"}
FORMS = {"differential_drive": ("#4f6590", "#a9b9dc"), "omnidirectional": ("#855a72", "#d6b0c6"), "waypoints": ("#646638", "#c6c89a"), "velocity_chunk": ("#86603f", "#dcba98"), "discrete": ("#3f6b66", "#9ccac3"), "nav2": ("#62626c", "#bcbcc8")}
TYPES = {"LaserScan": "scan", "PedestrianFrame": "people", "MarkerArray": "walls", "Odometry": "state", "RobotPoseTFGenerator": "pose", "SubgoalGenerator": "subgoal", "Path": "plan", "PoseStamped": "goal"}
NAV2_READS = {"hateb": ["people", "state", "pose", "plan", "costmap"]}
OFF = {"crowdnav"}  # no weights
DRIVES = ["Differential", "Mecanum", "Swerve", "Omni Wheels", "Legged"]
GROUPS = ["Crowds", "Camera", "Language"]
HELPERS = {"plan": ("goal", "costmap"), "subgoal": ("plan", "costmap")}
SIMS = ["Isaac Sim", "Gazebo", "MuJoCo", "flatsim"]
CHARS = [*map(chr, range(32, 127)), "\u03c0", "\u03c9"]
# advance widths in 1/1000 em, regular and semibold
# fmt: off
ADVANCES = [dict(zip(CHARS, widths, strict=True)) for widths in (
    [274, 284, 392, 591, 539, 818, 800, 230, 302, 302, 417, 684, 217, 400, 217, 390, 539, 539, 539, 539, 539, 539, 539, 539, 539, 539, 217, 217, 684, 684, 684, 448, 955, 645, 573, 619, 701, 506, 488, 686, 710, 266, 357, 580, 471, 898, 748, 754, 560, 754, 598, 531, 524, 687, 621, 934, 590, 553, 570, 302, 379, 302, 684, 415, 268, 509, 588, 462, 589, 523, 313, 589, 566, 242, 242, 497, 242, 861, 566, 586, 588, 589, 348, 424, 339, 566, 479, 723, 459, 484, 452, 302, 239, 302, 684, 627, 808],
    [275, 304, 438, 591, 555, 840, 715, 258, 332, 332, 434, 694, 241, 402, 241, 414, 555, 402, 555, 555, 576, 555, 558, 536, 555, 558, 241, 241, 694, 694, 694, 444, 955, 671, 604, 621, 717, 518, 502, 697, 735, 292, 396, 611, 489, 924, 767, 756, 584, 756, 623, 544, 552, 703, 642, 966, 619, 577, 587, 332, 405, 332, 694, 415, 289, 522, 603, 470, 603, 531, 345, 603, 582, 261, 261, 525, 261, 886, 583, 597, 603, 603, 370, 431, 361, 583, 507, 756, 501, 508, 464, 332, 278, 332, 694, 656, 819],
)]
# fmt: on
FONT = "-apple-system,BlinkMacSystemFont,Segoe UI,Noto Sans,Helvetica,Arial,sans-serif"


def lanes(manifest: dict, code: str) -> list[str]:
    """The observation lanes whose features the planner's code reads."""
    sources, aliases = manifest["observations"]["datasources"], manifest["observations"].get("aliases") or {}
    used = {aliases.get(k, k) for k in [*sources, *aliases] if re.search(rf"""(\.get\(|\[)\s*["']{k}["']""", code)}
    sensors = {"image": "rgb", "depth": "depth"}
    out = {sensors.get((sources[k].get("params") or {}).get("sensor", "")) or TYPES[sources[k]["type"].split("/")[-1]] for k in used}
    out |= {{"instruction": "text", "pose": "goal"}[g] for g in manifest.get("goal_inputs") or []}
    return [k for k in LANES if k in out]


def extract(planners: Path) -> dict:
    """Action form and lanes of every registered planner."""
    out, missing = {}, []
    for block in (ROOT / ".gitmodules").read_text().split("[submodule ")[1:]:
        entry = dict(re.findall(r"^\s*(\w+) = (.+)$", block, re.M))
        name = entry.get("planner")
        if name is None or name in OFF:
            continue
        path = planners / name / "planner.yaml"
        if name in NAV2_READS:
            out[name] = {"action": "nav2", "reads": NAV2_READS[name]}
        elif path.is_file():
            manifest = yaml.safe_load(path.read_text())
            code = "\n".join(p.read_text() for p in path.parent.glob("*.py") if "test" not in p.name)
            out[name] = {"action": manifest["action_type"], "reads": lanes(manifest, code)}
        else:
            missing.append(f"planners/{name}")
    if missing:
        raise SystemExit(f"not checked out, run: git submodule update --init {' '.join(missing)}")
    return out


def group(planner: dict) -> str:
    return "Language" if "text" in planner["reads"] else "Camera" if {"rgb", "depth"} & set(planner["reads"]) else "Crowds"


def order(data: dict) -> list[str]:
    """Planners behind the bridge by group, action form and lanes."""
    return sorted((n for n, d in data.items() if d["action"] != "nav2"), key=lambda n: (GROUPS.index(group(data[n])), list(ACTIONS).index(data[n]["action"]), [list(LANES).index(k) for k in data[n]["reads"]]))


def text_width(s: str, size: float, weight: int = 400) -> float:
    """Width of s by the ADVANCES table, the same on every machine."""
    return sum(ADVANCES[weight >= 600].get(c, 600) for c in s) * size / 1000


def fixed_width(s: str, size: float, weight: int = 400) -> str:
    """SVG attributes that hold a text at its `text_width` in whatever font the viewer has."""
    return f'textLength="{text_width(s, size, weight):.1f}" lengthAdjust="spacingAndGlyphs"'


def mix(color: str, base: str, share: float) -> str:
    """`share` of color on base."""
    a, b = (([int(c[i : i + 2], 16) for i in (1, 3, 5)]) for c in (color, base))
    return "#" + "".join(f"{round(x * share + y * (1 - share)):02x}" for x, y in zip(a, b, strict=True))


class Svg:
    def __init__(self, dark: bool) -> None:
        self.ink, self.soft, self.bg, self.red = ("#e6edf3", "#9aa4ae", "#0d1117", "#c8202a") if dark else ("#17181b", "#5c6168", "#ffffff", "#b00000")
        self.box, self.edge, self.wire = ("#11161d", "#343c47", "#39424e") if dark else ("#fcfbfa", "#d6cfcc", "#cfc8c5")
        self.col = {k: v[2 if dark else 1] for k, v in LANES.items()}
        self.form = {k: v[dark] for k, v in FORMS.items()}
        self.o: list[str] = []
        self.boxes: list[tuple] = []
        self.texts: list[tuple] = []

    def put(self, at: str, s: str, size: float, fill: str, anchor: str = "middle", weight: int = 400, more: str = "") -> None:
        x, y = (float(v) for v in re.findall(r"-?[\d.]+", at)[:2])
        long, up, down = text_width(s, size, weight), 0.72 * size, 0.2 * size
        a = -{"start": 0, "middle": 0.5, "end": 1}[anchor] * long
        self.texts.append((s, x - up, y - a - long, x + down, y - a) if "rotate" in at else (s, x + a, y - up, x + a + long, y + down))
        self.o.append(f'<text {at} font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {fixed_width(s, size, weight)}{more}>{s}</text>')

    def text(self, x: float, y: float, s: str, size: int = 17, fill: str = "", anchor: str = "start", weight: int = 400, turn: int = 0) -> None:
        at = f'transform="translate({x} {y}) rotate({turn})"' if turn else f'x="{x}" y="{y}"'
        self.put(at, s, size, fill or self.ink, anchor, weight, f' stroke="{self.bg}" stroke-width="5" paint-order="stroke" stroke-linejoin="round"')

    def line(self, d: str, color: str = "", w: float = 4.5) -> None:
        self.o.append(f'<path d="{d}" fill="none" stroke="{color or self.ink}" stroke-width="{w}" stroke-linejoin="round"/>')

    def node(self, x: float, y: float, w: float, s: str, h: float = 26, sub: str = "", size: int = 16, color: str = "", feeds: tuple[str, ...] = ()) -> None:
        """A box in the color of what it puts out, with a mark at its left edge for each color it takes in."""
        self.boxes.append((f"box {s}", x, y - h / 2, x + w, y + h / 2))
        fill, edge = (mix(color, self.bg, 0.13), color) if color else (self.box, self.edge)
        self.o.append(f'<rect x="{x}" y="{y - h / 2}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="{edge}" stroke-width="1.8"/>')
        part = (h - 10) / max(len(feeds), 1)
        for i, c in enumerate(feeds):
            self.o.append(f'<rect x="{x + 4}" y="{y - h / 2 + 5 + i * part}" width="5" height="{part}" fill="{c}"/>')
        mid = x + w / 2 + (4 if feeds else 0)
        below = bool(sub) and h > 40
        beside = 7 + text_width(sub, 14) if sub and not below else 0
        self.put(f'x="{mid - beside / 2:.1f}" y="{y + (-2 if below else 5.5)}"', s, size, self.ink, weight=500)
        if sub:
            at = mid if below else mid + (text_width(s, size, 500) + 7) / 2
            self.put(f'x="{at:.1f}" y="{y + (14 if below else 5.5)}"', sub, 14, self.soft)

    def bar(self, x: float, y: float, w: float, h: float, s: str, turn: bool = False) -> None:
        self.boxes.append((f"bar {s}", x, y, x + w, y + h))
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{self.red}"/>')
        if turn:
            self.put(f'transform="translate({x + w / 2 + 6} {y + h / 2}) rotate(-90)"', s, 17, "#fff", weight=600)
        else:
            self.put(f'x="{x + w / 2}" y="{y + h / 2 + 6}"', s, 17, "#fff", weight=600)

    def ring(self, x: float, y: float, key: str, r: int = 7) -> None:
        self.o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{self.bg}" stroke="{self.col[key]}" stroke-width="4"/>')

    def dot(self, x: float, y: float, color: str) -> None:
        self.o.append(f'<circle cx="{x}" cy="{y}" r="6.5" fill="{color}"/>')

    def arrow(self, x: float, y: float, turn: int, color: str = "", size: float = 11) -> None:
        """An arrowhead centered on x, y, turned clockwise from pointing right."""
        a, b = size / 2, size * 0.6
        self.o.append(f'<path d="M{-a} {-b}L{a} 0L{-a} {b}Z" transform="translate({x} {y}) rotate({turn})" fill="{color or self.ink}"/>')

    def check(self, path: Path, w: float, h: float) -> None:
        """Ends the script when boxes or texts overlap, a text leaves its box or something leaves the page."""
        faults = []
        parts = self.boxes + self.texts
        for i, (a, ax, ay, ar, ab) in enumerate(parts):
            if ax < 0 or ay < 0 or ar > w or ab > h:
                faults.append(f"{a} leaves the page")
            for j, (b, bx, by, br, bb) in enumerate(parts[i + 1 :], i + 1):
                if min(ar, br) - max(ax, bx) < 0.5 or min(ab, bb) - max(ay, by) < 0.5:
                    continue
                if i < len(self.boxes) <= j and ax < (bx + br) / 2 < ar and ay < (by + bb) / 2 < ab:
                    if bx < ax + 1 or br > ar - 1 or by < ay or bb > ab:
                        faults.append(f"text {b} is larger than its {a}")
                else:
                    faults.append(f"{a} overlaps {b}")
        if faults:
            raise SystemExit(f"{path.name}:\n" + "\n".join(faults))

    def save(self, path: Path, w: float, h: float) -> None:
        self.check(path, w, h)
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="{FONT}"><title>Data flow of arena_planners</title><rect width="{w}" height="{h}" fill="{self.bg}"/>{"".join(self.o)}</svg>\n')


def wide(data: dict, dark: bool, path: Path) -> None:
    """Sources left, planners right, commands back left to the robot."""
    g = Svg(dark)
    col, form = g.col, g.form
    names = order(data)
    top, dy = 168, 32
    camera, lidar = top + 31, top + 62
    detect = (camera + lidar) / 2
    Y = {"people": top} | {k: lidar + 32 + i * dy for i, k in enumerate(list(LANES)[1:])}
    xs, ws, xh, wh, xl = 24, 112, 162, 138, 328
    xhateb, xpipe, xbridge, x0, pitch = 438, 452, 486, 540, 24.5
    X = {n: round(x0 + i * pitch + 16 * GROUPS.index(group(data[n])), 1) for i, n in enumerate(names)} | {n: xhateb for n in data if n not in names}
    right = max(X.values())
    ya = Y["text"] + 2 * dy
    AY = {a: ya + i * dy for a, i in zip(ACTIONS, (0, 1, 3, 4, 5, 6), strict=True)}
    yb = AY["omnidirectional"] + dy
    for n in X:
        g.line(f"M{X[n]} {top - 19}V{AY[data[n]['action']]}", g.wire, 2.4)
    for k in LANES:
        g.line(f"M{xh + wh if k in ('plan', 'subgoal') else xs + ws} {Y[k]}H{max(X[n] for n in X if k in data[n]['reads'])}", col[k])

    g.line(f"M{xs} {top}H8V{Y['plan']}H{xs}", col["people"], 3)
    g.line(f"M{xs} {Y['depth']}H16V{Y['rgb']}", col["depth"], 3)
    g.line(f"M{xs} {Y['rgb']}H16V{camera}H{xs}", col["rgb"], 3)
    g.line(f"M{xs + ws / 2} {Y['scan']}V{lidar}", col["scan"], 3)
    g.line(f"M{xs + ws} {camera}H{xh}M{xs + ws} {lidar}H{xh}M{xh + wh} {detect}H{xl - 8}V{top}", col["people"], 3)
    g.line(f"M{xs + ws} {Y['plan']}H143V{Y['costmap']}", col["costmap"], 3)
    g.line(f"M{xh + wh / 2} {Y['goal']}V{Y['plan']}", col["goal"], 3)
    g.line(f"M{xh + wh / 2} {Y['plan']}V{Y['subgoal']}", col["costmap"], 3)
    g.line(f"M{xh} {Y['plan']}H152V{Y['subgoal']}H{xh}", col["plan"], 3)
    g.node(xs, camera, ws, "RT-DETR", color=col["people"], feeds=(col["rgb"], col["depth"]))
    g.node(xs, lidar, ws, "DR-SPAAM", color=col["people"], feeds=(col["scan"],))
    g.node(xh, detect, wh, "Tracker", lidar - camera + 26, sub="ByteTrack, Kalman", color=col["people"])
    g.text(xh + wh / 2, top - 7, "truth", 15, g.soft, "middle")
    g.text(xl, detect + 5, "perceived", 15, g.soft)
    for k, s in {"people": "Simulator", "scan": "Lidar", "rgb": "Camera", "depth": "Depth Camera", "walls": "World", "state": "Odometry", "pose": "TF", "goal": "Task", "costmap": "Map, Scan", "text": "World Graph"}.items():
        g.node(xs, Y[k], ws, s, color=col[k])
    g.node(xs, Y["plan"], ws, "Social Cost", color=col["costmap"], feeds=(col["people"],))
    for k, s in {"scan": "Canonical Scan", "rgb": "Resize, Normalize", "depth": "Resize, Meters", "walls": "Walls, Doors", "plan": "Nav2 Planner", "costmap": "Costmap", "subgoal": "Lookahead", "text": "Directions"}.items():
        g.node(xh, Y[k], wh, s, color=col[k], feeds=tuple(col[f] for f in HELPERS.get(k, ())))
    for k, (label, *_) in LANES.items():
        g.text(xl, Y[k] - 7, label, 17, col[k], weight=600)
        g.arrow(xhateb - 20 if k == "costmap" else xbridge + 35.5, Y[k], 0, col[k])

    for n in X:
        for k in data[n]["reads"]:
            g.ring(X[n], Y[k], k)
        g.text(X[n] + 6.5, top - 25, NAMES.get(n, n), 19, weight=600, turn=-90)

    xc, wc, xv, xj, xd, wd = 214, 198, 178, 168, 54, 102
    for a, label in ACTIONS.items():
        dots = [X[n] for n in X if data[n]["action"] == a]
        g.line(f"M{max(dots)} {AY[a]}H{xj}", form[a])
        for x in dots:
            g.dot(x, AY[a], form[a])
        g.arrow(xc + wc + 10 if a == "nav2" else xbridge - 16, AY[a], 180, form[a])
        g.text(max(dots) + 13, AY[a] + 6, label, 17, form[a], weight=600)
    g.line(f"M{xc + wc + 8} {AY['omnidirectional']}V{yb}H{xj}", form["omnidirectional"])
    g.bar(xpipe, top - 19, 26, Y["text"] - top + 35, "Observation Pipeline", True)
    g.bar(xbridge, top - 19, 26, AY["discrete"] - top + 35, "Planner Bridge", True)
    g.node(xc, ya, wc, "Direct", sub="any drive", color=form["differential_drive"])
    g.node(xc, AY["omnidirectional"], wc, "To Body Frame", sub="holonomic", color=form["omnidirectional"])
    g.node(xc, yb, wc, "To Heading", sub="not holonomic", color=form["omnidirectional"])
    for a, s in {"waypoints": "Pure Pursuit", "velocity_chunk": "Timed Velocities", "discrete": "Pose Tracking"}.items():
        g.node(xc, AY[a], wc, s, color=form[a])
    g.node(xv, AY["nav2"], xc + wc - xv, "Nav2 Smoother", sub="collision monitor", color=form["nav2"])
    g.bar(xv, ya - 16, 26, AY["discrete"] - ya + 32, "Velocity Limits", True)

    g.line(f"M{xj} {ya}V{AY['nav2']}")
    g.arrow(xj, ya + 1.5 * dy, 90)
    low = Y["text"] + 33
    for i, s in enumerate(DRIVES):
        y = AY["nav2"] - (len(DRIVES) - 1 - i) * dy
        g.line(f"M{xj} {y}H{xd - 18}V{low + 33}")
        g.node(xd, y, wd, s)
    g.line(f"M{xs} {low - 15}V{low - 8}H{xs + ws}V{low - 15}M{xs + ws / 2} {low}V{low - 8}")
    g.node(xs, low + 33, wd + xd - xs, "", 66)
    for i, s in enumerate(["Simulator", ", ".join(SIMS[:2]), ", ".join(SIMS[2:])]):
        g.put(f'x="{(xs + xd + wd) / 2}" y="{low + 20 + i * 18.5}"', s, 14 if i else 16, g.soft if i else g.ink, weight=500 if not i else 400)
    g.save(path, right + 66, AY["nav2"] + 25)


def tall(data: dict, dark: bool, path: Path) -> None:
    """Sources on top, one row per planner, robot at the bottom, for phones."""
    g = Svg(dark)
    col, w = g.col, 420
    keys = [k for k in LANES if k != "costmap"]
    X = {k: 404 - i * 15.5 for i, k in enumerate(keys)}
    Y = {k: 28 + i * 31 for i, k in enumerate(keys)}
    steps = {"people": "simulator or detectors", "scan": "lidar, canonical", "rgb": "camera, resized", "depth": "depth camera, meters", "walls": "world, doors", "state": "robot", "pose": "TF", "goal": "task", "plan": "Nav2, costmap", "subgoal": "plan, lookahead", "text": "directions"}
    yb = Y["text"] + 28
    y, at, heads = yb + 58, {}, []
    for title in GROUPS:
        heads.append((y, title))
        y += 30
        for n in [n for n in order(data) if group(data[n]) == title]:
            at[n] = y
            y += 27
        y += 14
    forms = {n: {"velocity_chunk": "Velocities"}.get(data[n]["action"], ACTIONS[data[n]["action"]]) for n in at}
    for n, yy in at.items():
        g.line(f"M{20 + text_width(NAMES.get(n, n), 15, 600):.0f} {yy}H{200 - text_width(forms[n], 12, 600):.0f}M212 {yy}H{max(X[k] for k in data[n]['reads'])}", g.wire, 1.8)
    for k in keys:
        g.line(f"M212 {Y[k]}H{X[k]}V{max(at[n] for n in at if k in data[n]["reads"])}", col[k], 3.4)
        g.arrow(X[k], yb + 45, 90, col[k], 9)
        g.text(12, Y[k] + 5, LANES[k][0], 15, col[k], weight=600)
        g.text(208, Y[k] + 5, steps[k], 12, g.soft, "end")
    g.bar(8, yb, w - 16, 28, "Observation Pipeline and Planner Bridge")
    for yy, title in heads:
        g.text(12, yy + 5, title, 17, weight=700)
    for n, yy in at.items():
        for k in data[n]["reads"]:
            g.ring(X[k], yy, k, 5)
        g.text(12, yy + 5, NAMES.get(n, n), 15, weight=600)
        g.text(208, yy + 5, forms[n], 12, g.form[data[n]["action"]], "end", 600)
    g.bar(8, y, w - 16, 28, "Planner Bridge")
    y += 52
    for f, a, s in [("differential_drive", "v, \u03c9", "direct, any drive"), ("omnidirectional", "vx, vy, \u03c9", "body frame or heading"), ("waypoints", "Waypoints", "pure pursuit"), ("velocity_chunk", "Velocities", "timed"), ("discrete", "Steps", "pose tracking")]:
        g.text(12, y + 5, a, 15, g.form[f], weight=600)
        g.text(120, y + 5, s, 14, g.soft)
        y += 26
    g.bar(8, y, w - 16, 28, "Velocity Limits")
    y += 54
    for i, s in enumerate(DRIVES):
        columns = 3 if i < 3 else len(DRIVES) - 3
        wide_box = (w - 9 - 7 * columns) / columns
        g.node(8 + i % 3 * (wide_box + 7), y + i // 3 * 40, wide_box, s, 32, size=15)
    y += 92
    g.node(8, y, w - 16, "Simulator", 48, ", ".join(SIMS))
    y += 58
    g.text(12, y, "CoHAN", 15, g.form["nav2"], weight=600)
    g.text(120, y, "Nav2 controller", 14, g.soft)
    g.save(path, w, y + 18)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planners", type=Path, default=ROOT / "planners", help="directory with the planner checkouts (default: planners/)")
    data = extract(parser.parse_args().planners)
    for theme in ("light", "dark"):
        wide(data, theme == "dark", MEDIA / f"flow-{theme}.svg")
        tall(data, theme == "dark", MEDIA / f"flow-phone-{theme}.svg")


if __name__ == "__main__":
    main()
