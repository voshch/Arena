# USAR generator

The USAR generator builds the worlds and tasks of the search study: a manifest names the [`rooms` world](../world/README.md) configurations and the task axes. Every world is a building of rooms joined by doors from an entrance room. Each of its tasks hides one calling person, or several who may answer a call-out, a set number of corners from the robot's start, at every call level from the same spot, and some worlds are held out for testing.

```
manifest --tasks--> worlds x tasks --rooms generator--> worlds --placement--> search scenarios + index
                                                                                 `--suite--> one suite bundle per split
```

## CLI

```bash
ros2 run arena_simulation_setup generate_usar configs/usar/mvp.yaml               # dry run
ros2 run arena_simulation_setup generate_usar configs/usar/mvp.yaml --write --out data/usar_mvp
ros2 run arena_simulation_setup generate_usar configs/usar/mvp.yaml --write --suite usar_mvp   # benchmark suite bundles
ros2 run arena_simulation_setup generate_usar configs/usar/tune.yaml --write --suite usar --robot jackal   # usar_tune on another robot
ros2 run arena_simulation_setup generate_usar configs/usar/tune_open.yaml --write --suite usar_open   # usar_open_tune, open doorways
ros2 run arena_simulation_setup generate_usar configs/usar/callers.yaml --write --suite usar_callers   # usar_callers_test, 1 to 3 answering callers
```

| Option | Effect |
|---|---|
| `--write` | write the worlds and the index, a dry run without it |
| `--out DIR` | write every world to `DIR/<world>` and the index to `DIR/<name>.index.yaml`. Without it worlds go to the writable world root, and the index next to them |
| `--limit N` | only the first N spots, each at every call level, caller count and answer delay, and each world in its split of the full run |
| `--suite NAME` | write the suite bundles `NAME_test` and `NAME_tune` instead, see [Suite bundles](#suite-bundles). `NAME` is lowercase letters, digits and underscores. Not with `--out` or `--limit` |
| `--robot`, `--episodes`, `--timeout` | the robot, episodes and sim-time budget of every stage in place of the manifest's `suite`, only with `--suite` |

It prints every rejected scenario with its reason and exits 1 when none was placed. Tasks on the same world configuration and seed share one world, which holds all their scenarios.

Run a task with the `search` robots mode. It sends no goal and only judges the robot on reaching the person, so a search driver has to move it:

```bash
export ARENA_WORLD_PATH=/opt/arena_ws/data/usar_mvp
arena launch world:=<world> task.robots:=search task.obstacles:=scenario task.scenario.file:=<task> acoustics:=arena robot.mobile.mapping:=slam robot.hearing:=srp robot.hearing.driver.enabled:=true
```

## Manifest

[`configs/usar/mvp.yaml`](../../../../configs/usar/mvp.yaml) is the MVP study: 10 worlds, 6 spots each at both call levels (120 scenarios), 2 worlds held out. [`configs/usar/study.yaml`](../../../../configs/usar/study.yaml) is the held-out test set of the study: 25 worlds in four groups (3 x 3 and 3 x 4 rooms, chains of six rooms, rings of six rooms, a hall of two wide rooms), 5 spots each at both call levels (250 scenarios), all held out, written as the bundle `usar_test` with `--suite usar`. [`configs/usar/tune.yaml`](../../../../configs/usar/tune.yaml) is the tuning set on seed 7: a 3 x 3 and a 3 x 4 rooms world, 2 spots each at both call levels (8 scenarios), on the turtlebot, written as the bundle `usar_tune` with `--suite usar`. [`configs/usar/tune_open.yaml`](../../../../configs/usar/tune_open.yaml) is the same tuning set with `doors: false`, open doorways without leaves, on the Jackal, written as the bundle `usar_open_tune` with `--suite usar_open`. `doors` enters the world keys, so its worlds and spots are its own. [`configs/usar/callers.yaml`](../../../../configs/usar/callers.yaml) hides 1, 2 or 3 people who answer after 0, 1, 2 or 4 s or a random delay (30 scenarios on one held-out 3 x 4 world), written as the bundle `usar_callers_test` with `--suite usar_callers`.

| Key | Meaning |
|---|---|
| `name`, `seed` | index name; world seeds are `seed * 1000 + variant` |
| `worlds` | list of world groups, each with its own `world`, `world_variants`, `corners` and `test_worlds`. A manifest with one group may give these four keys at the top level instead, but not both forms |
| `world` | `rooms` configuration axes of a group, each a value, a list or a stepped span, gridded |
| `world_variants` | world seeds per world configuration, default 1 |
| `spots_per_world` | hiding spots on each world, each written once per call level |
| `test_worlds` | worlds of the group held out from tuning and training, the first in world key order, at most all of them, default 0 |
| `corners` | turns on the route from the robot's start to the person, asked of the group's worlds |
| `call_levels` | `weak`, `loud`, each with its `call_db` volume, and every spot calls at every level |
| `hiding` | `random`, or `adversarial`: the spot whose call points furthest from the route's first leg |
| `callers` | numbers of people hidden per spot, such as `[1, 2, 3]`. Default: one person, written as a timer instead of a [caller](../../../../AUTHORING.md#callers) of the scenario |
| `answer_delays` | seconds from the end of a call-out to the answer, or `random`, one scenario per value. Default: nobody answers |
| `call_asset`, `call_period_s`, `call_on_s` | the looped sound the person calls with, on for `call_on_s` every `call_period_s` |
| `agent_type` | pedestrian profile of the person |
| `suite` | what every stage of a suite bundle runs: `robot` (default `auto`), `episodes` (3), `timeout` (`300s`), the find test `search: {radius, line_of_sight, dwell_s}` (1.0, true, 0.0) and `callout_every_s`, fixed call-outs of the robots (0 = none, only with `callers` or `answer_delays`, and no multiple of `call_period_s`, which would tie every call-out to one moment of a person's own calls) |

Groups let one study mix building shapes that no single grid spans, such as 3 x 3 rooms beside a 1 x 6 chain, and give each shape the corner counts it can offer. A world configuration and seed belongs to one group only, so every world sits in exactly one split.

The spot axes `corners` and `hiding` are taken in turn across the spots of a group, corners fastest, so a small study still spans every corner count, and `spots_per_world` equal to their product asks for every combination on every world. A combination that none of a world's sampled candidates matches is rejected and printed. The call levels are paired: a spot is placed once, and its scenarios differ only in the call volume, so weak against loud compares the same search. `callers` and `answer_delays` are paired the same way: the delays of a spot differ in nothing but the delay, and the people of a smaller task are the first of a larger one.

## Placement

The robot starts at the centre of the `entrance` zone, facing the building's centre. Candidate spots are drawn inside every room, clear of its walls and at least 3 m from the start. The route to a spot is the shortest chain of doors from [`shared/route.py`](../../shared/route.py), and its corners are the turns sharper than `TURN_RAD` along start, door middles and spot. A task is rejected when no spot has its corner count. Several people hide in rooms of their own, at least 3 m apart and each at the task's corner count, and a task with too few such rooms is rejected.

## Output

Each scenario writes `scenarios/<spot>__<level>/` into its world, `<spot>` being `t<index>__c<corners>__<hiding>`. With `callers` or `answer_delays` the name goes on with `__n<people>` and `__a<delay>`, a decimal point written as `p`:

| File | Content |
|---|---|
| `scenario.yaml` | the standing person `caller`, the looped sound `call` at its position, toggled by two `every:` timeline entries, and the robot's `start` without phases. With `callers` or `answer_delays` a `callers:` list replaces the timeline, and further people are `caller_2` with `call_2` and so on, each at a drawn phase of the call period |
| `types/` | the person's standing behavior tree |
| `provenance.yaml` | the task with its `spot`, its split, the route, corners, doors, misdirection and call settings, the same for each of several `callers`, and the launch keys that run it |

`<name>.index.yaml` lists the worlds of each split and every task with its status.

## Suite bundles

`--suite NAME` writes each split that has worlds as one directory under `suites/` of the imported asset root (`$ARENA_ASSETS_DIR_IMPORTED`, else `$ARENA_ASSETS_DIR/_imported`), the test split first. A bundle already there is replaced when its index names the same manifest and seed, and the bundle of a split that has no worlds any more is removed on the same condition. Any other directory of that name is left alone and stops the run with exit 1, a dry run included. Every bundle is built in a staging directory under `suites/` and swapped in only once all of them are built, so a failed run leaves the old bundles in place. There `arena evaluation benchmark --suite NAME_test` finds it and `arena asset push suite NAME_test` publishes it.

```
suites/NAME_test/
|-- suite.yaml              one stage per scenario
|-- NAME_test.index.yaml    manifest, seed, split, worlds, tasks and checksum
|-- README.md               coverage table: world, corners, call level, hiding, rooms, and the callers and answer delays if set
`-- worlds/<world>/         the world with its scenarios/
```

Every stage runs `modes: {robots: search, obstacles: scenario}` on its scenario with the manifest's `suite`: by default 3 episodes of at most 300 s, judged with `search: {radius: 1.0, line_of_sight: true, dwell_s: 0.0}`, on `robot: auto`, the robot of the contestant's planner. `--robot`, `--episodes` and `--timeout` override the manifest. With `answer_delays` the suite's `launch:` sets `auditory.pedestrian_listeners.enabled`, so the people hear the call-outs, and with `suite.callout_every_s` every stage selects the `callers` module with that interval. A stage names no seed, so the benchmark runs its episodes on seeds 0, 1 and so on. `python -m arena_evaluation.experiments.usar analyze` pairs the runs on a bundle against the baseline. It does not score bundles with `callers` or `answer_delays` yet, whose finds are in the recorded [`caller`](../../../../AUTHORING.md#callers) entities.

A bundle is written only when every task was placed, otherwise the run prints the rejections and exits 1. The same manifest writes the same bytes wherever it runs, and nothing in a bundle names a path outside it. `checksum` in the index is the SHA-256 over every other file of the bundle by relative path, without the dot files an asset cache adds, so a copy can be told from a regenerated one.
