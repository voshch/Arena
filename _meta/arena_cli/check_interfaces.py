"""Refuse as `arena evaluation benchmark` does while an interface package the roots need is not built from its definitions.

Usage: python3 -m arena_cli.check_interfaces [ROOT...]

The launch roots always count, each ROOT adds a package whose interface dependencies count too.
Exits 0 when every package is current or ARENA_ALLOW_STALE=1, 1 with the refusal on stderr (its
first line names the stale packages, its second the command that rebuilds them), 2 on an option.
"""

import sys

from arena_cli.build import require_built_interfaces
from arena_cli.common import CLIError


def main(argv: list[str]) -> int:
    if argv in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    options = [arg for arg in argv if arg.startswith("-")]
    if options:
        print(f"unknown option {options[0]!r}, the arguments are package names\n\n{__doc__}", file=sys.stderr)
        return 2
    try:
        require_built_interfaces(*argv)
    except CLIError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
