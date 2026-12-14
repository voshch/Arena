#!/bin/bash
set -eo pipefail
ci=$(dirname "$0")
if [ $# -ne 1 ]; then
  echo "usage: shard-packages.sh <shard>" >&2
  echo "  prints the tested packages of one suites job: <shard> is a package of shards.sh, which runs alone, or rest," >&2
  echo "  every other tested package, longest first by test-seconds, packages it does not list first of all" >&2
  exit 2
fi
mapfile -t own < <("$ci/shards.sh")
tested=$("$ci/tested-packages.sh")
if [ "$1" != rest ]; then
  if ! printf '%s\n' "${own[@]}" | grep -qxF "$1" || ! grep -qxF "$1" <<< "$tested"; then
    echo "$1 is no tested package of its own job, the shards are: ${own[*]} rest" >&2
    exit 1
  fi
  echo "$1"
  exit 0
fi
grep -vxF -f <(printf '%s\n' "${own[@]}") <<< "$tested" \
  | awk 'NR == FNR { seconds[$1] = $2; next } { print ($1 in seconds ? seconds[$1] : "inf"), $1 }' "$ci/test-seconds" - \
  | sort -k1,1gr -k2,2 | awk '{ print $2 }'
