[![Discord](https://img.shields.io/badge/Discord-Join%20chat-5865F2?logo=discord&logoColor=white)](https://discord.gg/GNTTf9DKyp)
[![Docs](https://img.shields.io/badge/Docs-Read%20online-8CA1AF?logo=readthedocs&logoColor=white)](https://docs.arena-rosnav.org/en/jazzy/)

# Arena-Rosnav

Arena-Rosnav (Arena 5.0) is an open-source ROS 2 platform for social robot navigation. It generates worlds, simulates pedestrians, trains navigation planners, and benchmarks them in Isaac Sim, Gazebo, MuJoCo, and flatsim.

On ROS 2 Jazzy, it runs [Nav2](https://nav2.org) controllers and learned planners from [arena-planners](https://github.com/arena-planners) on robots from [arena-robots](https://github.com/arena-robots), with live views in RViz 2 and Rerun.

The `jazzy` branch gets fixes only. New work goes to the `lyrical` branch, and [`arena upgrade lyrical`](#upgrading-to-another-distro) moves an existing workspace there.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before you open a pull request.

---

## Installation

Prerequisites: [Docker](https://docs.docker.com/engine/install/) or [Podman](https://podman.io/docs/installation) installation with [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) for GPU support. With Docker, the current user must be in group `docker`. With Podman, install the `podman-docker` alias package and enable the API socket (`systemctl --user enable --now podman.socket`, or `sudo systemctl enable --now podman.socket` when rootful), and for GPU support generate the CDI spec once with `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.

### Basic Installation

Install Arena with the MuJoCo simulator into `~/arena_ws`:

```sh
curl -fsSL https://raw.githubusercontent.com/voshch/Arena/jazzy/install.sh | bash -s 'arena feature mujoco install'
```

Every argument is one command that runs in the container after the install:

```sh
curl -fsSL https://raw.githubusercontent.com/voshch/Arena/jazzy/install.sh | bash -s 'arena feature isaac install' 'arena feature planners add drlvo'
```

Then enter the container and launch:

```sh
cd ~/arena_ws && source arena
arena launch sim:=mujoco
```

To pick another folder or branch, set it for the installer (`| ARENA_WS_DIR=~/my_ws ARENA_BRANCH=jazzy bash -s ...`) and use that folder in the other commands. To read the script first, download it and run it in a terminal, where it asks for the folder:

```sh
curl -fsSL https://raw.githubusercontent.com/voshch/Arena/jazzy/install.sh > install.sh
bash install.sh
```


### Optional Features
```sh
cd ~/arena_ws # replace with your actual workspace path
source arena
arena feature isaac install # optional, installs mujoco for its physics (also on `arena update` of an existing isaac install)
arena feature gazebo install # optional, installs mujoco too, which runs its physics unless sim.physics:=gazebo (also on `arena update` of an existing gazebo install)
arena feature mujoco install # optional: MuJoCo simulator (sim:=mujoco), uninstalling it is refused while gazebo or isaac is installed
arena feature flatsim install # optional: 2D simulator without a renderer (sim:=flatsim)
arena feature meshnav install # optional: 3D mesh navigation over stairs and escalators (robot.mobile:=meshnav)
arena feature training install # optional
arena feature auditory install # optional: sound simulation (acoustics:=arena)
arena feature hearing install # optional: robot hearing (robot.hearing)
arena feature tasks add casper # optional: CASPER++ multi-agent task allocation (task_layer:=casper), arena feature tasks ls lists the task layers
arena feature vllm install # optional: local LLM backend
arena feature docker gpu on # optional: NVIDIA GPU passthrough, needed for training
arena settings net lan # optional: let ROS 2 traffic leave this host
arena settings rmw cyclonedds # optional: run Cyclone DDS instead of Fast DDS
arena settings sim # optional: shows or sets the simulator a launch without sim:= uses
```

We recommend installing at least one simulator. A launch without `sim:=` uses `arena settings sim`, by default the first installed simulator in `SIM_ORDER` ([defaults.py](arena_bringup/arena_bringup/defaults.py)), or `dummy` when none is installed. [Simulators](SIMULATORS.md) shows the four side by side.

GPU passthrough takes effect on the next `source arena`, which recreates the container.

### Updating

```sh
cd ~/arena_ws # replace with your actual workspace path
source arena
arena update            # pull every repo, apply patches, install the ROS system deps, sync and check the venv
arena update --commit   # the same, then commit the container to its image when it gained system packages
arena build
```

`arena update` ends with a summary of the system packages it installed, the venv check, the image and the steps it skipped, and exits 2 when it skipped one. The tree, `build`, `install` and the venv are mounted from the host and outlive the container. System packages, installed by `arena update` and `arena deps` through rosdep, land in the container's own layer: a recreated container (`source arena` after a compose change, `arena feature docker down`) loses them unless `arena feature docker commit` or `arena update --commit` wrote them into the image. A fork keeps its system packages until `arena fork down`, and its `arena feature docker build` and `commit` change no image. In a fork, `arena feature isaac install` or `update` builds the fork's own `arena_isaac:<tag>-<fork>`, which `arena fork down` removes, and a fork without one runs on the shared image. `arena healthcheck` names missing system packages (`rosdep`) and venv packages that miss a requirement the tree declares or differ from the locks (`python`), each with the command that fixes it.

`arena update` also puts patched upstream packages over their apt release. [`_meta/repos/overlays.repos`](_meta/repos/overlays.repos) lists the overlay clones (`deps/nav2/navigation2`, `deps/gz_ros2_control` and `deps/launch_ros`, on their `jazzy` branches) and `_meta/repos/overlays/<clone>.patch` holds the patch of each ([`deps/nav2/navigation2.patch`](_meta/repos/overlays/deps/nav2/navigation2.patch) runs nav2 on the sim clock, and its lifecycle managers take a `service_timeout` parameter, default 5 s: a transition that gets no answer in that time is not failed but waited on through the node's state until it reaches the target, settles in another state or 24 times that time has passed, [`deps/gz_ros2_control.patch`](_meta/repos/overlays/deps/gz_ros2_control.patch) sets the clock of Gazebo's controller manager to the time of the physics step it updates on, [`deps/launch_ros.patch`](_meta/repos/overlays/deps/launch_ros.patch) carries [ros2/launch_ros#391](https://github.com/ros2/launch_ros/pull/391), so Ctrl-C while components load raises no `InvalidHandle` in launch_ros). After the other repos and before the feature updates (which build), `arena update` clones what is missing, takes the apt release of the first patched package apt knows (installed, else candidate), checks out that release tag, merges the patch onto it with a 3-way apply, and puts a `COLCON_IGNORE` into every package of the clone the patch leaves alone, deleting their `build` and `install` dirs, so `arena build` builds only the patched packages, without their tests, and the rest comes from apt. With no apt release, no such tag, or a patch that does not merge, the clone is left clean with every package ignored and the workspace uses apt's packages. The `overlays` row of the summary shows each clone's state (`deps/nav2/navigation2 patched onto 1.3.13`, `deps/nav2/navigation2 apt, the patch does not apply to 1.3.14`). Only a failed step, a missing clone, a clone that is no git checkout or a git error (a failed tag fetch included), counts as skipped. A rerun on the same release and patch leaves the clone as it is, a new release or a changed patch takes the old one off first. The overlay state lives in the clone's git dir, `src/deps/nav2/navigation2/.git/arena-overlay.patch` (the merged patch applied), `arena-overlay.source` (a copy of the Arena patch it was merged from) and `arena-overlay.ignores` (the `COLCON_IGNORE` files it placed). A clone the step refuses (`the previous patch did not come off`, `the merged patch did not apply`) recovers with `git -C src/deps/nav2/navigation2 reset --hard` and another `arena update`.

ROS 2 traffic stays on loopback by default (`arena settings net local`), which keeps multi-interface hosts from flooding discovery. `arena settings net lan` opens every interface, Gazebo's own transport always stays local; new shells pick it up on `source arena`, running nodes keep theirs until restarted. The scope lives in the profiles `_meta/docker/fastdds.<net>.xml` and `cyclonedds.<net>.xml`, so `source arena` sets `ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET`. With Fast DDS a node that stands still for less than 120 s stays known to the others. After a crash a dead node can stay listed for up to 120 s (`leaseDuration` in these profiles). `arena settings rmw fastrtps|cyclonedds` picks the middleware (Fast DDS by default), `source arena` sets `RMW_IMPLEMENTATION` from it, and every process of one domain must use the same one. `sim:=isaac` passes `RMW_IMPLEMENTATION`, both profile variables and `ROS_AUTOMATIC_DISCOVERY_RANGE` into the Isaac container, so Isaac Sim's bridge follows the same middleware and scope. Do not export `LOCALHOST` after it: rmw_fastrtps then adds a shared-memory transport to every process, which takes approx. 60 MB of `/dev/shm` per stack and leaves segments behind when processes are killed. `arena launch`, `arena runtime` and `arena train` on Fast DDS run `fastdds shm clean` first when `/dev/shm` holds Fast DDS segments, which removes only those of dead processes. The Fast DDS profiles probe 120 participant ids on unicast, so a domain with more than 32 processes still discovers under `LOCALHOST`.

### Upgrading to another distro

```sh
source arena
arena upgrade           # says what it will do and asks, --yes starts without asking
arena upgrade --dry-run # prints the checks and the detailed plan, changes nothing
```

`arena upgrade <branch>` moves an existing workspace to another distro branch of Arena. It runs outside the dev container, in a helper container `<project>-host` on the host's engine, and refuses while Arena or one of its submodules holds uncommitted changes or commits no remote has, while git fails in one of them, or while forks exist. It also refuses a branch that has no `.ros-distro` and upgrade code of its own, or that is of the distro the workspace is on, and names the branches it can go to. It records the distro and branch it leaves, the installed features and the checked-out submodules in `.arena-host/upgrade.json` (format `arena-upgrade/1`), switches Arena to the branch and hands over to that branch's own `arena upgrade --arrive <state file>`, which keeps the old image and trees, builds the image, recreates the container and brings the workspace back up. An upgrade that stopped halfway is resumed by the same command. Removing what was kept (`arena upgrade --clean`) is a verb of the branch upgraded to.

The terminal the command was typed in shows it live to its end, in the container, on the host and over ssh alike. When the helper replaces the container the shell in it ends, and the `source arena` that opened it goes on with the log, reads the workspace's distro and scripts again and enters the new container, or stays on the host with the command that runs it again when the verb failed. Ctrl-C stops only the showing, `source arena` on the host shows it again. A `source arena` older than this cannot follow, so `arena upgrade` typed under it stops unless `anyway` is typed: leave that shell with `exit` and source again first. `arena update` says at its end when the host side of the terminal is older than the checkout. A shell opened another way (`docker exec`, the MCP server) ends with a line that says so and finds the result in `.arena-host/last`.

`.arena-host/last.log` is the whole output as plain text, without progress bars and control codes ([hostlog.py](_meta/arena_cli/hostlog.py)). It holds the progress of a build or a download every 30 s. What is shown live leaves out the lines that only name a package, a layer or a download, and shows the progress in one line that is refreshed every second: how long the verb has run, what is being done, how far it is and since when.

#### vllm

Runs a local vLLM server plus a LiteLLM proxy that speaks the Gemini API, so GPT consumers in `task_generator` transparently hit local inference instead of Google. Defaults target an 11 GB 2080 Ti (Qwen3-0.6B, 40% GPU util).

Tune via [`_meta/docker/features/vllm/config.yaml`](_meta/docker/features/vllm/config.yaml):

| key | default | purpose |
| --- | --- | --- |
| `model` | `Qwen/Qwen3-0.6B` | HF model id |
| `gpu_memory_utilization` | `0.4` | fraction of VRAM vllm may claim |
| `max_model_len` | `4096` | context window |
| `port` / `proxy_port` | `8000` / `4000` | vllm / LiteLLM ports |

After editing, re-run `arena feature vllm update` to recreate the container.
The container will start automatically on source and continue running in the background. To free up GPU memory, stop it with `arena feature docker stop`.

Temporary files (`TMPDIR=/tmp/shared`, one Docker volume per dev container and fork, shared with its Isaac container) lie on disk. Every launch, benchmark and training run gets a folder `arena-launch-*` of its own there, its Isaac Sim included, and the next one deletes the folders whose processes are gone. Nothing else in the volume is deleted. The engine's volume directory must be on a local disk, not on a network mount. A container created before that keeps the volume in RAM, also over a stop, and `source arena` says so. `arena feature docker down` and then `source arena` moves it to disk: this ends everything that runs in the container, and system packages since the last `arena feature docker commit` are lost.

## Usage

```sh
cd ~/arena_ws # replace with your actual workspace path
source arena
arena healthcheck                                               # checks the install and every installed feature, then drives a robot in every installed simulator
arena launch sim:=isaac                                         # Isaac Sim
arena launch sim:=mujoco                                        # MuJoCo
arena launch sim:=flatsim                                       # flatsim (2D, no renderer)
arena launch robot.mobile:=rosnav_rl robot.mobile.agent:=<your_agent>       # rosnav_rl DRL planner
arena launch robot.mobile:=drl robot.mobile.planner:=drlvo                  # arena_planners DRL bridge
arena train sim:=gazebo robot.mobile:=rosnav_rl train_config:=<config.yaml>  # DRL training
```

### DRL quick-start
Place your trained agent folder inside `Arena/arena_training/agents/<agent_name>/` (must contain `training_config.yaml` and `best_model.zip`), then launch with `robot.mobile:=rosnav_rl robot.mobile.agent:=<agent_name>`. Refer to the [arena_training](arena_training/README.md) for training instructions.

### arena_planners bridge
For research planners (DRL-VO, CrowdNav, ...) where the policy lives in its own venv, use `robot.mobile:=drl robot.mobile.planner:=<name>`. Install a planner with `arena feature planners add <name>`. The [arena_planners](arena_planners/README.md) submodule handles the bridge, observation pipeline, and HF weight fetch. Optional global plan via `robot.mobile.global_planner:=nav2/navfn`.

### Forks
A fork is an isolated container on a snapshot of your dev tree, with its own ROS domain, so you can edit, build and launch there without touching your checkout.

```sh
source arena --fork [<name>]               # enter a fork, forking the dev tree into it if new (default: lowest free pN)
arena fork new [<name>]                    # the same without entering it
arena fork new <name> --from <fork>        # fork another fork, with its robots, features, builds and edits
source arena --fork <name> --code          # open it in VS Code instead
arena fork ls                              # list forks
arena fork domains                         # ROS domains in use or held on this machine, and what holds each
arena fork down <name>                     # delete a fork and its edits
arena evaluation benchmark ... --lanes 4   # one benchmark run across 4 lanes, each in a pool fork
```

`--lanes N` pins each lane to its own CPUs (`--lane-cpus auto`, the default): with fewer lanes than L3 caches each lane gets whole caches dealt round robin, else lanes go round robin over the L3 caches, each takes a contiguous share of its cache's cores together with their SMT siblings, and the lane shell pins itself with `taskset` before it starts the runner. `--lane-cpus 0-3/8-11/...` gives one CPU list per lane, `--lane-cpus off` leaves the lanes unpinned. A run holds its pool forks and their CPUs while its lane clients live, even past the CLI, so a second `--lanes` run takes the next free pool forks and `auto` pins it to CPUs no live run holds. The run prints `lanes: <fork> on CPUs <list>` for each lane, and each runner prints the affinity it got.

Planner venvs live once in `$ARENA_WS_DIR/.uv/venvs`, keyed by a hash of each planner's inputs and hardlinked from the uv cache in `$ARENA_WS_DIR/.uv/cache`. Every build tree, dev, releases and forks, links `build/<planner>/venv` to its entry, so a fork rebuilds a planner only when the planner's content changes. Containers see the store read-only at `/opt/arena_ws/.venvs`, and `arena build` and fork cleanup delete entries no build tree has linked for a day.

`arena fork new` inside a fork forks that fork after building its stale packages. `--from <fork>` in the dev container instead snapshots that fork as it stands, without building it, then rebuilds in the new fork the interface packages of the launch whose built code does not match their definitions and names the planner weights the source lacks: a helper container on the dev container's mounts reads the fork's volumes read-only, so the source may run any older release and nothing in it changes. Every fork sees `build/.forks` at `/opt/arena_ws/.forks`, and a release cut from a fork keeps the git objects the fork added, so its commits resolve in the new fork. Such a release never becomes the latest one the dev container forks from.

`ARENA_FORK_CPUS`, `ARENA_FORK_MEM`, `ARENA_FORK_SHM` (the fork's `/dev/shm`, default `1g`) and `ARENA_FORK_DOMAIN_BASE` (default 20) in `.env` tune forks. A new fork takes the lowest domain from that base up that `arena fork domains` does not list: no fork holds it, no running container sets it, no ROS process on the host has bound it (any UDP port in the domain's RTPS range), no process on the host runs with it as `ROS_DOMAIN_ID`, and no claim file `<owner>__<lane>__d<domain>.claim` in `ARENA_DOMAIN_CLAIMS_DIR` (default `~/tmp/box-lanes` on the host) books it. The dev and fork containers mount that directory at the same path and set `ARENA_DOMAIN_CLAIMS_DIR` to it, so `lanes: true` training books its lane domains where `arena fork` reads them. A run on its own domain that has not started yet stays safe only with such a claim file. `ARENA_FORK_DOMAINS` narrows the domains forks may take and `ARENA_FORK_DOMAINS_DENY` keeps some out, both comma-separated domains and ranges (`ARENA_FORK_DOMAINS=20-69,90-99`, `ARENA_FORK_DOMAINS_DENY=81,83-85`), so domains other workspaces or hand-started runs use stay free. A shell in a fork runs on the fork's domain unless `ROS_DOMAIN_ID` is set before `source`, which then keeps it and moves `GZ_PARTITION` along.


## Development

### Linting

Linting is handled by [Ruff](https://docs.astral.sh/ruff/), driven by [pre-commit](https://pre-commit.com/). Config lives in root [`pyproject.toml`](pyproject.toml); the hook pin is in [`.pre-commit-config.yaml`](.pre-commit-config.yaml). Formatting is enforced: the `ruff-format` hook fails on any file `ruff format` would change and prints the diff, across the metarepo and its checked-out submodules.

**One-time setup:**
```bash
pip install pre-commit
pre-commit install
```

**Everyday use:** hooks run automatically on `git commit` against staged files. To run manually:
```bash
pre-commit run            # staged files only
pre-commit run -a         # entire repo
ruff check .              # check without pre-commit
ruff format .             # apply the formatting the hook enforces
```

If the hook auto-fixes something, the commit is aborted and the fixes are left unstaged, `git add` and re-commit.

### Type checking

[basedpyright](https://docs.basedpyright.com/) checks types with the `[tool.pyright]` config in the root [`pyproject.toml`](pyproject.toml). It runs inside the Arena container as a manual pre-commit hook:
```bash
pre-commit run basedpyright --hook-stage manual
```

[`_meta/typings`](_meta/typings) holds stubs for compiled modules that ship no type information (USD, MuJoCo, Box2D, Warp, gz-transport, tf2, the Qt bindings).

[`.github/workflows/tests.yml`](.github/workflows/tests.yml) runs the same check, at the hook's basedpyright version, over `_meta` and every package it tests, in its `types` job next to the test suites.

### Python dependencies

Each Arena package declares the pip packages it imports in the `[project]` table of its own `pyproject.toml`. Versions and dependencies live only there, `setup.py` keeps the ament glue. `arena update` composes the packages present in your checkout into one uv workspace (`.uv-workspace/`, generated) and syncs it into the venv. Every repo tracks a `uv.lock` derived from the full-tree lock, so a submodule such as `arena_planners` reproduces the same versions standalone with `uv sync`. Where a submodule's lock holds another version than this repo's `uv.lock`, this repo's wins and the submodule catches up at its next relock. `python3 _meta/tools/uv_workspace.py compose --differences` lists those packages.

Locks follow manifest edits on their own: a commit that stages a `pyproject.toml` or `setup.py` relocks and stages the regenerated `uv.lock`. In this repo that runs through pre-commit, in submodules through `core.hooksPath`, which `arena update` sets. Relocking needs a full tree (all submodules initialized) and `uv` on `PATH`. Without them the hook skips and the `uv-workspace` check flags the stale lock. The relock runs the uv version pinned as `UV_VERSION` in [`_meta/tools/uv_workspace.py`](_meta/tools/uv_workspace.py) through `uv tool run`, whatever uv is on `PATH`, and resolves the composed workspace afresh each time, so every machine writes the same locks. Locks the hook touched in other repos are listed for you to commit there.

The manifests here and in the submodules hold every package they list with `~=`: `~=2.4` allows 2.4 up to 3, `~=0.38.1` allows 0.38.1 up to 0.39. A `~=6.0` is written `>=6.0,<7`, since `colcon test` crashes on it. A bigger jump is an edit of that line in every manifest that lists the package, plus a relock. The `uv-workspace` check refuses a package without a bound or with different ones, `[tool.arena] unbounded` in the root `pyproject.toml` lists the exceptions, among them packages whose major version is the year. `shared` beside it lists the packages that are also installed into other environments, such as `arena_planners` into every planner's: they keep wide lower bounds and only need an upper one. A version that turns out bad goes into `constraint-dependencies` under `[tool.uv]` there, as `"NAME!=VERSION"`. The `relock` workflow moves the lock every Tuesday to the newest versions that are at least 7 days old, opens a pull request with them and merges it once lint, tests and e2e are green.

To move versions on purpose, on a full tree:
```bash
python3 _meta/tools/uv_workspace.py lock --upgrade-package NAME   # one package
python3 _meta/tools/uv_workspace.py lock --upgrade                # everything
```
then commit the changed `uv.lock` files, submodules first.

### CI

The lint and tests workflows run on every push to `jazzy` and every pull request targeting it. Each checks out the change merged into `jazzy` with [`voshch/ci/trial-merge`](https://github.com/voshch/ci): conflicting submodule pins are merged at every depth, and only a conflict outside them fails the run. GitHub starts no `pull_request` run while a pull request has conflicts, so run a conflicting one by hand with `gh workflow run <lint|tests>.yml --ref jazzy -f pr=<N>`.

[`.github/workflows/lint.yml`](.github/workflows/lint.yml) runs the same pre-commit hooks on that merge, and on each new commit as a separate `lint / per commit` status. The GH check uses the exact config and hook pins from `.pre-commit-config.yaml`, so local and CI never drift. Make the check required in branch protection to block merges on lint failures.

Bump the Ruff version with `pre-commit autoupdate`.

[`.github/workflows/tests.yml`](.github/workflows/tests.yml) runs every test suite of the Arena-owned packages in a `ros:jazzy` container. It installs what they need the way `arena update` does (`rosdep` from each `package.xml`, `colcon --packages-up-to`, `uv_workspace.py compose` with `uv sync`, the default robot's submodules), so a missing `package.xml` or `pyproject.toml` dependency fails it, and runs them with `colcon test`, the runner behind `arena test`. The `suites` job is a matrix: each package that [`.github/ci/shards.sh`](.github/ci/shards.sh) picks from the recorded suite times in [`.github/ci/test-seconds`](.github/ci/test-seconds) (300 s and up, marked `parallel` there because its test conftest puts each pytest-xdist worker on its own ROS domain) gets a job of its own and runs on one pytest-xdist worker per core, worker n on ROS domain `ARENA_TEST_DOMAIN_BASE` + n. The other packages share one job, one package per core on its own `ROS_DOMAIN_ID`, longest first ([`.github/ci/shard-packages.sh`](.github/ci/shard-packages.sh), [`.github/ci/run-suites.sh`](.github/ci/run-suites.sh)). Every pytest run lists its 25 slowest tests. The `types` job builds every tested package and runs the type check and `_meta/arena_cli/tests`: the `arena` CLI is no colcon package, so the workflow installs it into the venv with the rest and runs its tests with pytest on one worker per core. The one difference from `arena update` is torch: the runners have no GPU and the CUDA stack fills their disk, so [`.github/ci/sync-python.sh`](.github/ci/sync-python.sh) skips it and installs the CPU wheel of the locked torch version from the PyTorch index.

The container is this or last week's `ghcr.io/voshch/arena-ci:jazzy-<ISO week>` when one exists, else plain `ros:jazzy`. A push to `jazzy` without this week's image dispatches [`.github/workflows/ci-image.yml`](.github/workflows/ci-image.yml), which runs [`.github/ci/provision.sh`](.github/ci/provision.sh) on a clean `ros:jazzy` and publishes the result. The image records the rosdep keys it was provisioned for, and [`.github/ci/system-deps.sh --purge-dropped`](.github/ci/system-deps.sh) purges what only a since-dropped key installed before installing the current ones, so a run in the image installs the same set as a run in plain `ros:jazzy`. Build objects go through ccache and downloads through the uv cache, both content-addressed. All jobs share one cache of the message packages' build and install trees under a hash of their sources and the venv's numpy ([`.github/ci/message-packages.sh`](.github/ci/message-packages.sh)) and skips building them on a hit. The package must be public for runs to pull it.

The `coverage` job of [`.github/workflows/tests.yml`](.github/workflows/tests.yml) gates the changed lines under the `GATED` paths (inside a submodule, the diff between the old and new pin): at least 90% of them must be covered, a partially taken branch counting as uncovered. When a change touches them ([`.github/ci/gated-diff.sh`](.github/ci/gated-diff.sh)), the packages that own the `GATED` paths, found by [`.github/ci/owning-packages.sh`](.github/ci/owning-packages.sh) from the nearest `package.xml`, run their suites under branch coverage of those paths, each `suites` job uploads its coverage data, and the `coverage` job combines it once the suites end. Only the lines a package's `tests/unit` runs count where it has one ([`.github/ci/scope-coverage.py`](.github/ci/scope-coverage.py)). Changes outside `GATED` run the suites without coverage and end the `coverage` job after the diff.

[`.github/workflows/e2e.yml`](.github/workflows/e2e.yml) builds the same packages in the same container and launches Arena. [`.github/ci/preflight.sh <sim> [planner]`](.github/ci/preflight.sh) runs the two preflight episodes of `arena healthcheck` (the jackal drives 5 m in `map_empty` past two pedestrians, 20 s of sim time) and fails when the robot does not get there. The job runs it in `flatsim`, under the default nav2 planner and under the learned planner `cadrl`, whose weights are 0.7 MB. [`.github/ci/typed-stop.py <launch args>`](.github/ci/typed-stop.py) then types `arena launch` into a bash on a terminal, sends one Ctrl-C once an episode runs, and fails when a process is left after 15 s or shared memory stays behind. No asset store is reachable, Gazebo, Isaac and MuJoCo are not launched. A failed run uploads its benchmark directory and ROS logs as the `e2e` artifact.

## Troubleshooting

When `source arena`, a build, an update or a launch misbehaves, go down the chart from the top and follow the first question that matches.

<img src="_meta/docs/troubleshooting.svg" width="820" alt="Arena troubleshooting checklist: each symptom and the arena command that fixes it">

- [Open a GitHub issue](https://github.com/voshch/Arena/issues/new) with the output of `arena healthcheck` and the failing command
- [Ask on Discord](https://discord.gg/GNTTf9DKyp)
- [Podman API socket](https://docs.podman.io/en/latest/markdown/podman-system-service.1.html)
- [nvidia-container-toolkit install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

### Unknown runtime specified 'nvidia'

```sh
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo nvidia-ctk runtime configure --runtime=containerd
sudo systemctl restart containerd
```

### rviz fails to open / crashes on launch

On hosts with incompatible or missing GPU drivers, rviz can fail to start with an OpenGL error. Force software rendering by adding the following to `.env` at the workspace root:

```sh
LIBGL_ALWAYS_SOFTWARE=1
```

Expect lower framerates, especially with many robots.
