"""Convert ROS interface definitions to .idl the way a package build does, each line of stdin naming a source directory, a package and a file, tab separated.

Usage: python3 -m arena_cli.adapt_interfaces OUT

Writes OUT/<package>/<msg|srv|action>/<name>.idl and leaves out what does not convert.
"""

import contextlib
import sys
from pathlib import Path


def main() -> None:
    from rosidl_adapter import convert_to_idl

    out = Path(sys.argv[1])
    for line in sys.stdin.read().splitlines():
        src, package, file = line.split("\t")
        with contextlib.suppress(Exception):
            convert_to_idl(Path(src), package, Path(file), out / package)


if __name__ == "__main__":
    main()
