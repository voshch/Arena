#!/bin/bash
set -eo pipefail
awk '$2 >= 300 && $3 == "parallel" { print $1 }' "$(dirname "$0")/test-seconds"
