#!/bin/bash
set -eo pipefail
if [ $# -ne 1 ] || [ ! -f "$1" ]; then
  echo "usage: first-boot.sh <first boot log>" >&2
  echo "  judges the first boot of a fresh install from inside its container, run from the workspace root:" >&2
  echo "  <first boot log> is the container's own output (docker logs), which carries the first arena update and arena build" >&2
  echo "  exit 1 when that update skipped a step, that build left a package failed, aborted or not processed," >&2
  echo "  or a package of the workspace has no install, each named on stderr, exit 0 with one line per check otherwise" >&2
  exit 2
fi
status=0
log=$(tr -d '\r' < "$1" | sed 's/\x1b\[[0-9;]*[A-Za-z]//g')
skipped=$(grep -a '^skipped:' <<< "$log" | tail -n 1 | sed 's/^skipped: *//')
if [ "$skipped" = none ]; then
  echo "first update skipped nothing"
else
  echo "first update skipped: ${skipped:-no summary in the log}" >&2
  status=1
fi
if ! grep -aq '^Summary: [0-9]* packages\? finished' <<< "$log"; then
  echo "first build left no summary in the log" >&2
  status=1
elif unbuilt=$(grep -aE '^ +[0-9]+ packages? (failed|aborted|not processed)' <<< "$log"); then
  echo "first build left packages unbuilt:" >&2
  echo "$unbuilt" >&2
  status=1
else
  echo "first build finished every package"
fi
mapfile -t names < <(colcon list --names-only --base-paths src)
missing=()
for name in "${names[@]}"; do
  [ -e "install/$name/share/colcon-core/packages/$name" ] || missing+=("$name")
done
if [ ${#names[@]} -eq 0 ] || [ ${#missing[@]} -gt 0 ]; then
  echo "${#missing[@]} of ${#names[@]} workspace packages have no install: ${missing[*]}" >&2
  status=1
else
  echo "${#names[@]} of ${#names[@]} workspace packages are installed"
fi
exit $status
