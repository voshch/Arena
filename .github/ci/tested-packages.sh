#!/bin/bash
set -eo pipefail
source /opt/ros/$ROS_DISTRO/setup.bash
colcon list --base-paths . -t | while read -r name path type; do
  case "$path" in deps/rosnav_rl) ;; deps/* | */deps/* | arena_tools* | arena_planners/planners/* | arena_planners/detectors/*) continue ;; esac
  if [ -d "$path/test" ] || [ -d "$path/tests" ] || python3 -c 'import sys; from pathlib import Path; sys.path.insert(0, "_meta"); from arena_cli.testsum import suite_files, suite_roots; path = Path(sys.argv[1]).resolve(); sys.exit(not suite_files([root for root in suite_roots(path, sys.argv[2].strip("()")) if root != path]))' "$path" "$type"; then echo "$name"; fi
done | sort -u
