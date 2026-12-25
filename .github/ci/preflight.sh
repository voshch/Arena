#!/bin/bash
set -eo pipefail
if [ $# -lt 1 ] || [ $# -gt 2 ] || [[ $1 == -* ]]; then
  echo "usage: preflight.sh <sim> [planner]" >&2
  echo "  launches Arena headless in <sim> and runs the two short episodes of map_empty's preflight scenario with the jackal," >&2
  echo "  under its default nav2 planner or the learned <planner>, whose package is built and weights are fetched" >&2
  echo "  run it from the repo root with install/setup.bash sourced, the run lands in \$ARENA_DATA_DIR/benchmarks/e2e-<sim>-<planner>" >&2
  echo "  exit 0 when the robot drives, 3 when an episode is wedged or weak, another code when the launch or the runner failed" >&2
  exit 2
fi
sim=$1
planner=${2:-default}
export ARENA_DIR=$PWD ARENA_WS_DIR=${ARENA_WS_DIR:-$PWD} ARENA_DATA_DIR=${ARENA_DATA_DIR:-$PWD/data} FASTDDS_DEFAULT_PROFILES_FILE=${FASTDDS_DEFAULT_PROFILES_FILE:-$PWD/_meta/docker/fastdds.local.xml}
run=e2e-$sim-$planner
mapfile -t args < <(python - "$planner" <<'PY'
import json
import sys

sys.path.insert(0, "_meta")
from arena_cli.features import planners

planner = sys.argv[1]
contestant = {"name": planner}
if planner != "default":
    contestant["mobile"] = {"driver": "drl", "planner": planner}
print("--suite", json.dumps(planners.preflight_suite(["jackal"])), "--contest", json.dumps([contestant]), *planners.PREFLIGHT_VERDICT, sep="\n")
PY
)
status=0
timeout --signal=INT --kill-after=60 600 ros2 run arena_evaluation benchmark "${args[@]}" --run-id "$run" "sim:=$sim" || status=$?
if [ $status -ne 0 ]; then
  echo "preflight $sim $planner failed (exit $status), the end of its logs:"
  find "$ARENA_DATA_DIR/benchmarks/$run" -maxdepth 1 -name '*.log' -exec tail -n 150 {} +
fi
exit $status
