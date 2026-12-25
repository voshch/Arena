#!/bin/bash
set -eo pipefail
if [ $# -ne 1 ] || [ -z "$GATED" ]; then
  echo "usage: GATED='<path>...' gated-diff.sh <base commit>" >&2
  echo "  writes gated.diff, the diff from <base commit> to HEAD under the GATED paths (inside a submodule, between its old and new pin)," >&2
  echo "  and prints gated=true when it is not empty, else gated=false, as a GITHUB_OUTPUT line" >&2
  echo "  a <base commit> of all zeros, the push that creates a branch, gives an empty diff" >&2
  exit 2
fi
base=$1
if [ -z "${base//0/}" ]; then
  : > gated.diff
  echo "gated=false"
  exit 0
fi
git config --global --add safe.directory '*'
git cat-file -e "$base^{commit}" 2>/dev/null || git fetch -q --no-tags --depth=1 origin "$base"
subs=$(git config -f .gitmodules --get-regexp '\.path$' | awk '{print $2}')
: > gated.diff
for path in $GATED; do
  sub=$(for s in $subs; do case "$path/" in "$s"/*) echo "$s" ;; esac; done)
  if [ -z "$sub" ]; then
    git diff --no-ext-diff "$base" HEAD -- "$path" >> gated.diff
    continue
  fi
  old=$(git rev-parse -q --verify "$base:$sub" || git hash-object -t tree /dev/null)
  git -C "$sub" cat-file -e "$old" 2>/dev/null || git -C "$sub" fetch -q --no-tags --depth=1 origin "$old"
  git -C "$sub" diff --no-ext-diff --src-prefix="a/$sub/" --dst-prefix="b/$sub/" "$old" HEAD -- "${path#"$sub"/}" >> gated.diff
done
echo "gated=$([ -s gated.diff ] && echo true || echo false)"
