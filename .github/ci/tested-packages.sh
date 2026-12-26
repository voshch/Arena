#!/bin/bash
set -eo pipefail
source /opt/ros/$ROS_DISTRO/setup.bash
colcon list --base-paths . -t | while read -r name path type; do
  case "$path" in
    deps/rosnav_rl) ;;
    arena_isaac/isaacsim_msgs | arena_mujoco/arena_mujoco_msgs | arena_robots/deps/arena_omni_drive_controller | arena_robots/deps/arena_swerve_controller | deps/hri/libhri/hri | deps/hri/hri_rviz | deps/nav2/nav2_mask_overlay_layer | deps/rviz_display_control/rviz_display_control_msgs | deps/rviz_viewport_control/viewport_control_msgs | deps/rviz_viewport_control/viewport_cutaway)
      echo "$name"
      continue
      ;;
    deps/* | */deps/* | arena_tools* | arena_planners/planners/* | arena_planners/detectors/*) continue ;;
  esac
  if [ -d "$path/test" ] || [ -d "$path/tests" ] || python3 -c 'import sys; from pathlib import Path; sys.path.insert(0, "_meta"); from arena_cli.testsum import suite_files, suite_roots; path = Path(sys.argv[1]).resolve(); sys.exit(not suite_files([root for root in suite_roots(path, sys.argv[2].strip("()")) if root != path]))' "$path" "$type"; then echo "$name"; fi
done | sort -u
