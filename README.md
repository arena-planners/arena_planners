# arena_planners

Subprocess-isolated DRL planner bridge for Arena-Rosnav. Each planner runs in its own venv (own torch/gym/numpy versions), communicates with Arena over msgpack-on-ZMQ, and is driven by a single `step(features) -> [v, omega]` contract (or a discrete forward/left/right command, or a chunk of waypoints or twists).

## Data flow

<a href="https://raw.githubusercontent.com/arena-planners/arena_planners/charts-lyrical/flow-light.svg">
<picture>
<source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/arena-planners/arena_planners/charts-lyrical/flow-phone-dark.svg">
<source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/arena-planners/arena_planners/charts-lyrical/flow-phone-light.svg">
<source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/arena-planners/arena_planners/charts-lyrical/flow-dark.svg">
<img src="https://raw.githubusercontent.com/arena-planners/arena_planners/charts-lyrical/flow-light.svg" width="100%" alt="Data flow of arena_planners: sources, observations, bridge, planners, actions, robot">
</picture>
</a>

CI draws the chart from the planner manifests on every push to `lyrical`. `python3 media/flow.py` draws it locally, with every planner checked out under `planners/`.

## Layout

```
arena_planners/
├── arena_planners/      # SDK: bridge, observations pipeline, resolver
├── planners/            # submodules, one per planner (drlvo, crowdnav, ...)
└── pyproject.toml
```

- The **SDK** lives in `arena_planners/arena_planners/`. Install with `pip install git+https://github.com/arena-planners/arena_planners.git`.
- Each **planner** is its own submodule under `planners/`, registered in this repo's `.gitmodules`. See [planners/README.md](planners/README.md) for the per-planner contract.

## Use from Arena

```sh
arena launch robot.mobile:=drl robot.mobile.planner:=drlvo
```

The `robot.mobile:=drl` adapter (in `arena_runtime`'s env layer) spawns the planner subprocess, pipes observations to it via the bridge, and routes the returned action to `cmd_vel`. Optional global plan via `robot.mobile.global_planner:=nav2/navfn` (or any registered `<family>/<kind>`). Planners that declare `goal_inputs` in `planner.yaml` are VLA planners: they run under `robot.mobile:=vla`, which `robot.planner:=<name>` selects automatically, and `robot.mobile.goal:=pose|instruction|pose+instruction` sets which goal inputs a run reveals. A planner that lists `signals: [arrived]` can end goto phases that set `signal: arrived` (the VLN convention): the phase ends when the planner signals, judged against the phase's tolerance at that moment. `robot.mobile.config.<key>:=<value>` overrides a key of the manifest's `config` block. `robot.mobile.peds:=truth|perceived` gives the planner the simulator's pedestrians (default) or the ones the robot detects itself, see [People perception](#people-perception). `robot.mobile.rate:=<hz>` sets the planner tick (else `drl.rate` in the robot's `caps/mobile.yaml`, else the manifest's `rate_hz`, else 10), snapped to whole physics steps under lockstep. Between two ticks the bridge repeats the last command at 20 Hz, so a drive controller with a short command timeout does not brake, and it stops repeating when the next tick is due, on a cancel and on a reset. The bridge reads the step from `/arena`, asking again until it answers, and the planner start fails after 60 s without one. Every reset carries the episode's seed, and the SDK seeds Python's, numpy's and torch's generators with it. A tick takes the observations stamped for it and waits for one that is still under way, at most 1 s of wall time, 10 s on the first tick of an episode. One that never comes is logged as a warning and the tick goes on with the last sample. The ticks up to the next sample then keep that last one without waiting. After five samples missed in a row (5 s of sim time for the plan and its costmap, 0.5 s for a 10 Hz scan, five ticks for an input that samples faster than the planner ticks) the bridge stops waiting for that input and the episode fails as an env fault that names it. An env that runs its own episodes only logs the fault, and the bridge waits for the input again from its next sample on. Planner subprocesses get `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS=4` and `OMP_WAIT_POLICY=PASSIVE` unless already set in the environment. A planner dies with its edge node: the SDK has the kernel kill it with SIGKILL when its launcher exits, which the edge node's own death brings about, and a planner whose edge node is already gone exits at start, so a crashed or killed runtime leaves no planner behind, frozen ones included. `robot.mobile.deadline:=<s>` caps how long the bridge waits for the planner to connect, ack a cancel or reset, or answer an observation before declaring it dead. The default 0 waits forever with periodic warnings, so a slow planner is never dead, only one whose process exits or freezes: one that owes a reply while, for 30 looks a second apart, no thread of its process tree has run or wanted to, which ends the episode as an env fault. A planner that waits on a server outside its process tree over TCP is left out of that check unless it is stopped. The quick checks (`arena planners test --preflight`, the `quicktest_map_empty` suite) set 30, and `arena planners test --preflight` sets 300 for VLA planners.

## People perception

With `robot.mobile.peds:=perceived` the robot detects and tracks people with its own sensor, and the planner gets those instead of the simulator's.

```bash
arena launch sim:=gazebo robot:=jackal robot.mobile:=drl robot.mobile.planner:=hmpnav robot.mobile.peds:=perceived robot.mobile.detector:=dr_spaam
```

| `robot.mobile.detector` | Sensor | License |
| --- | --- | --- |
| [`dr_spaam`](detectors/dr_spaam/README.md) (default) | 2D lidar | GPL-3.0 |
| [`rtdetr`](detectors/rtdetr/README.md) | camera with a point cloud, e.g. `'robot:=jackal[top=camera/oakd_rgbd]'` | Apache-2.0 |

Install, from the Arena root:

```bash
git -C arena_planners submodule update --init detectors/dr_spaam
arena build
python3 -m arena_planners fetch dr_spaam   # weights, rtdetr downloads its own at the first start
uv pip install --python /opt/venv/bin/python -r arena_planners/arena_planners/pyproject.toml --extra perception
```

| When | What happens |
| --- | --- |
| something is not installed or does not start | the launch fails with the reason |
| the detector stops during an episode | the robot stops and the episode fails as an env fault |
| the robot has several sensors of the type | the first one is used, with a warning |

The people arrive on `<robot namespace>/perceived_peds`. One the detector misses stays there for `predict_for` seconds (parameter of the `perception` node, default 0.1). [arena_evaluation](../arena_evaluation/arena_evaluation/README.md) scores them against the simulator's.

## Adding a detector

Create the ROS package `arena_detectors_<name>` in its own repository, with a `uv_venv` for its dependencies, and add it as the submodule `detectors/<name>/`. It installs its node script and a `detector.yaml` to its share directory, a `weights.yaml` works as for a planner.

| `detector.yaml` | Value |
| --- | --- |
| `sensor` | sensor type it reads, e.g. `laserscan`, its topic comes as the parameter `input_topic` |
| `same_sensor` | optional, further outputs of that sensor as `<parameter>: <type>` |
| `script` | the node script |
| `license` | the detector's license |

The node publishes a `vision_msgs/Detection3DArray` on `people_detections` for each sensor message, with its stamp. The score goes into `results[0].hypothesis.score`, the position into `results[0].pose`.

## Adding a planner

1. Create a submodule under `planners/<name>/` matching the contract in [planners/README.md](planners/README.md).
2. Register it in this repo's `.gitmodules` with a `planner = <name>` tag.
3. From Arena: `arena feature planners add <name>` initializes the submodule, fetches and verifies the weights declared in `weights.yaml`, if present, and runs the `setup:` steps of `planner.yaml`, if any. A file that cannot be fetched is named with its reason, the planner's other files are still fetched, and `add`, `install` and `update` end nonzero. A gated Hugging Face repo needs a token whose account accepted the repo's license: the fetch names the license page and where the token goes (`HF_TOKEN`, or the token file `hf auth login` writes under `$HF_HOME`, `/opt/arena_ws/data/hf` in the container). Then run `python3 -m arena_planners fetch <name>`.

## MCP domain

`arena_planners/arena_planners/mcp.py` contributes the `planners` domain to the Arena MCP server (`python3 -m arena_mcp ls planners` lists its tools). It reads the same registry and resolver as the CLI: every registry planner with its kind, submodule status, `planner.yaml` summary and weights presence, the full manifest with its resolution, and the structured `arena feature planners check` verdict plus sha256 verification of `weights.yaml`. The rosnav_rl agents and nav2 controllers and global planners the resolver accepts come with the listing. Adding, installing, updating and removing planner submodules and fetching weights run the real CLI verbs as jobs, polled with `jobs_status` and stopped with `jobs_cancel`. The preflight soak belongs to the evaluation domain.

## License

MIT. Per-planner submodules carry their own upstream licenses (drlvo: GPL-3.0, crowdnav: MIT).
