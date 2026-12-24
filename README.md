# arena_planners

Subprocess-isolated DRL planner bridge for Arena-Rosnav. Each planner runs in its own venv (own torch/gym/numpy versions), communicates with Arena over msgpack-on-ZMQ, and is driven by a single `step(features) -> [v, omega]` contract (or a discrete forward/left/right command, or a chunk of waypoints or twists).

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

The `robot.mobile:=drl` adapter (in `arena_runtime`'s env layer) spawns the planner subprocess, pipes observations to it via the bridge, and routes the returned action to `cmd_vel`. Optional global plan via `robot.mobile.global_planner:=nav2/navfn` (or any registered `<family>/<kind>`). Planners that declare `goal_inputs` in `planner.yaml` are VLA planners: they run under `robot.mobile:=vla`, which `robot.planner:=<name>` selects automatically, and `robot.mobile.goal:=pose|instruction|pose+instruction` sets which goal inputs a run reveals. A planner that lists `signals: [arrived]` can end goto phases that set `signal: arrived` (the VLN convention): the phase ends when the planner signals, judged against the phase's tolerance at that moment. `robot.mobile.config.<key>:=<value>` overrides a key of the manifest's `config` block. `robot.mobile.peds:=truth|perceived` picks where the planner's `arena_people_msgs/PedestrianFrame` datasources read from: the simulator's `arena_peds` (default) or the robot's own `<robot namespace>/perceived_peds`. `robot.mobile.rate:=<hz>` sets the planner tick (else `drl.rate` in the robot's `caps/mobile.yaml`, else the manifest's `rate_hz`, else 10), snapped to whole physics steps under lockstep. Between two ticks the bridge repeats the last command at 20 Hz, so a drive controller with a short command timeout does not brake, and it stops repeating when the next tick is due, on a cancel and on a reset. The bridge reads the step from `/arena`, asking again until it answers, and the planner start fails after 60 s without one. Every reset carries the episode's seed, and the SDK seeds Python's, numpy's and torch's generators with it. A tick takes the observations stamped for it and waits for one that is still under way, at most 1 s of wall time, 10 s on the first tick of an episode. One that never comes is logged as a warning and the tick goes on with the last sample. After five such ticks in a row the bridge stops waiting for that input and the episode fails as an env fault that names it. Planner subprocesses get `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS=4` and `OMP_WAIT_POLICY=PASSIVE` unless already set in the environment. A planner dies with its edge node: the SDK has the kernel kill it with SIGKILL when its launcher exits, which the edge node's own death brings about, and a planner whose edge node is already gone exits at start, so a crashed or killed runtime leaves no planner behind, frozen ones included. `robot.mobile.deadline:=<s>` caps how long the bridge waits for the planner to connect, ack a cancel or reset, or answer an observation before declaring it dead. The default 0 waits forever with periodic warnings, so a slow planner is never dead, only one whose process exits or freezes: one that owes a reply while, for 30 looks a second apart, no thread of its process tree has run or wanted to, which ends the episode as an env fault. A planner that waits on a server outside its process tree over TCP is left out of that check unless it is stopped. The quick checks (`arena planners test --preflight`, the `quicktest_map_empty` suite) set 30.

## People perception

`robot.mobile.peds:=perceived` starts two nodes in the robot's namespace (`DrlBringup`, through `arena_robots`' `launch/adapters/mobile/drl_perception.launch.py`) and points the planner's pedestrian input at their output:

1. The detector chosen with `robot.mobile.detector:=<name>` (a submodule, cloned with `git -C arena_planners submodule update --init detectors/<name>`): reads one robot sensor and publishes the people it finds as `vision_msgs/Detection3DArray` on `people_detections`, in the sensor's frame with the sensor's stamp.
    - `dr_spaam` (default, [detectors/dr_spaam](detectors/dr_spaam/README.md), GPL, its own repository): 2D lidar.
    - `rtdetr` ([detectors/rtdetr](detectors/rtdetr/README.md), Apache-2.0, its own repository): a camera with an organized point cloud, e.g. `'robot:=jackal[top=camera/oakd_rgbd]'`.
2. `arena_planners.perception_node` (`perception_node.py`): moves each detection into the `map` frame with TF at the sensor's stamp and publishes `arena_people_msgs/PedestrianFrame` on `perceived_peds`, keeping that stamp so latency can be measured, and the same people as rviz markers on `perceived_peds/markers` (an orange cylinder and the track id each), shown in Arena's rviz. Before publishing, `people_tracker.py` runs ByteTrack (`trackers` library, Apache-2.0) on the map points, each turned into a 1.0 m square so ByteTrack's box matching works. Matching uses GIoU with ByteTrackV2's pedestrian threshold (-0.7) and the velocity is the library's Kalman filter estimate. The tracker runs on the scans' stamps, so the velocity holds at any scan rate. A person is published once seen in 2 scans in a row, stays published at the predicted position for `predict_for` seconds (node parameter, default 0.1) while the detector misses them, and keeps their id for 1 s without detections. A scan waits for its transform without holding up the node. The tracker needs the `perception` extra in the Arena runtime venv: `uv pip install --python /opt/venv/bin/python -r arena_planners/arena_planners/pyproject.toml --extra perception` (from the Arena root).

A robot with `perceived` is refused at the start, with the command that fixes it, while the detector package, its venv, its weights (`weights.yaml`, fetched with `python3 -m arena_planners fetch <name>`) or the `perception` extra is missing, and when nothing arrives on `perceived_peds` within 120 s. During an episode the robot stops and the episode fails as an env fault when the list is over 0.5 sim s old, or when none came within 2 sim s of the first tick after a reset. A detector reads one sensor: on a robot with several of that type it takes the first and a warning names them.

To score the estimate against the simulator's pedestrians (recall, precision, errors, latency, HOTA, ID switches), record the `perception` suite and run `arena evaluation perception`, see [arena_evaluation](../arena_evaluation/arena_evaluation/README.md).

## Adding a detector

1. Create a ROS package `arena_detectors_<name>` in its own repository, added as a submodule under `detectors/<name>/`, whose `uv_venv` holds the detector's own dependencies (like the planners).
2. Install a `detector.yaml` to its share directory: `sensor` (the robot sensor type it reads, e.g. `laserscan`), optionally `same_sensor` (other outputs of that device, as `parameter: type`, e.g. `points_topic: pointcloud`), `script` (the node file, also installed to share) and `license`. Checkpoints go into a `weights.yaml` in the same format as a planner's.
3. The node takes the sensor topic as its `input_topic` parameter (and each `same_sensor` topic as its parameter) and publishes `vision_msgs/Detection3DArray` on `people_detections`, once per sensor message it reads. It keeps the sensor message's stamp and frame and puts each person's score in `results[0].hypothesis.score` and position in `results[0].pose`.
4. Run it with `robot.mobile.peds:=perceived robot.mobile.detector:=<name>`.

## Adding a planner

1. Create a submodule under `planners/<name>/` matching the contract in [planners/README.md](planners/README.md).
2. Register it in this repo's `.gitmodules` with a `planner = <name>` tag.
3. From Arena: `arena feature planners add <name>` initializes the submodule and fetches and verifies the weights declared in `weights.yaml`, if present. For a gated Hugging Face repo the fetch names the page where the terms are accepted and stops for that planner. Accept them, log in with `hf auth login` (or set `HF_TOKEN`) and run the command again.

## MCP domain

`arena_planners/arena_planners/mcp.py` contributes the `planners` domain to the Arena MCP server (`python3 -m arena_mcp ls planners` lists its tools). It reads the same registry and resolver as the CLI: every registry planner with its kind, submodule status, `planner.yaml` summary and weights presence, the full manifest with its resolution, and the structured `arena feature planners check` verdict plus sha256 verification of `weights.yaml`. The rosnav_rl agents and nav2 controllers and global planners the resolver accepts come with the listing. Adding, installing, updating and removing planner submodules and fetching weights run the real CLI verbs as jobs, polled with `jobs_status` and stopped with `jobs_cancel`. The preflight soak belongs to the evaluation domain.

## License

MIT. Per-planner submodules carry their own upstream licenses (drlvo: GPL-3.0, crowdnav: MIT).
