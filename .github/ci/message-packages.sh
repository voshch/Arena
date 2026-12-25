#!/bin/bash
set -eo pipefail
if [ $# -eq 0 ]; then
  echo "usage: message-packages.sh <package>...: prints, as GITHUB_OUTPUT lines, the *_msgs packages up to the given ones," >&2
  echo "  their build and install paths, and a hash of their sources and the venv's numpy that keys their cached build" >&2
  exit 2
fi
source /opt/ros/$ROS_DISTRO/setup.bash
mapfile -t names < <(colcon list --packages-up-to "$@" --names-only | grep '_msgs$' || true)
echo "packages=${names[*]}"
if [ ${#names[@]} -eq 0 ]; then
  echo "hash=none"
  echo "paths=."
  exit 0
fi
hash=$({
  /opt/venv/bin/python -c 'import numpy; print(numpy.__version__)'
  colcon list --packages-select "${names[@]}" -p | xargs -I{} find -L {} -type f -not -path '*/.git/*' -print0 | sort -z | xargs -0 sha256sum
} | sha256sum | cut -d' ' -f1)
echo "hash=$hash"
echo "paths<<EOF"
for name in "${names[@]}"; do
  echo "build/$name"
  echo "install/$name"
done
echo "EOF"
