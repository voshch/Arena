#!/bin/bash
set -eo pipefail
if [ $# -ne 1 ] || [ ! -f "$1" ]; then
  echo "usage: run-suites.sh <package list file>" >&2
  echo "  runs colcon test of every listed package side by side into log/suites/<package>.txt, each on its own ROS_DOMAIN_ID," >&2
  echo "  a lone package on one pytest-xdist worker per core, worker n on ROS domain ARENA_TEST_DOMAIN_BASE + n," >&2
  echo "  and the packages owning a GATED path under branch coverage of those paths into coverage/<package>.coverage" >&2
  exit 2
fi
export WORKERS=1 ARENA_TEST_DOMAIN_BASE=40 COVERAGE_PACKAGES="" COVERAGE_ARGS=""
if [ "$(wc -l < "$1")" -eq 1 ]; then
  WORKERS=$(nproc)
fi
if [ -n "$GATED" ]; then
  COVERAGE_PACKAGES=" $(.github/ci/owning-packages.sh $GATED) "
  COVERAGE_ARGS="--cov-branch --cov-report= $(for p in $GATED; do [ -d "$p" ] && echo "--cov=$PWD/$p" || echo "--cov=$(dirname "$PWD/$p")"; done | paste -sd' ')"
fi
mkdir -p log/suites coverage
suite() {
  local opts="--durations=25"
  if [ "$WORKERS" -gt 1 ]; then
    opts="$opts -n $WORKERS"
  fi
  if [[ $COVERAGE_PACKAGES == *" $2 "* ]]; then
    opts="$opts $COVERAGE_ARGS"
    if [ -d "$(colcon list --packages-select "$2" -p)/tests/unit" ]; then
      opts="$opts --cov-context=test"
    fi
    export COVERAGE_FILE=$PWD/coverage/$2.coverage
  fi
  local pytest_args=()
  for opt in $opts; do
    pytest_args+=(" $opt")
  done
  if ROS_DOMAIN_ID=$((10 + $1)) PYTEST_ADDOPTS=$opts colcon --log-base "log/suites/$2" test --packages-select "$2" --event-handlers console_cohesion+ --return-code-on-test-failure --pytest-args "${pytest_args[@]}" > "log/suites/$2.txt" 2>&1; then
    echo "passed $2"
  else
    echo "failed $2"
    return 1
  fi
}
export -f suite
status=0
awk '{ print NR, $1 }' "$1" | xargs -P "$(nproc)" -L 1 bash -c 'suite "$@"' _ || status=$?
cat log/suites/*.txt
exit $status
