#!/bin/bash
set -eo pipefail
repo=ghcr.io/${GITHUB_REPOSITORY_OWNER,,}/arena-ci
distro=$(cat .ros-distro)
base=ros:$distro
current=$repo:$distro-$(date -u +%GW%V)
image=$base
for ref in "$repo:$distro-$(date -u -d '7 days ago' +%GW%V)" "$current"; do
  if docker manifest inspect "$ref" > /dev/null 2>&1; then image=$ref; fi
done
echo "running in $image"
{
  echo "image=$image"
  echo "current=$current"
  echo "base=$base"
} >> "$GITHUB_OUTPUT"
