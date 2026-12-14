#!/bin/bash
set -eo pipefail
awk '$2 >= 400 { print $1 }' "$(dirname "$0")/test-seconds"
