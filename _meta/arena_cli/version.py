"""arena version: which Arena is installed here."""

import os
import platform
import sys

from arena_cli import common, settings, upstream
from arena_cli.common import CLIError, make_verb


def run(argv: list[str]) -> None:
    """Show Arena's version, with -v also ROS, Python, simulators and features."""
    if set(argv) - {"-v", "--verbose"}:
        raise CLIError("usage: arena version [-v]")
    defaults = settings._defaults()
    from arena_bringup import branding, logo

    if sys.stdout.isatty() and sys.stderr.isatty() and not os.environ.get("CI") and not defaults.resolve_anon():
        logo.at_source(upstream.available(common._env("ARENA_DIR"), branding.head()[0])[0])
    else:
        common._row("arena", branding.version())
    if argv:
        installed = common._reg_list()
        sims = defaults.available_sims(installed)
        common._row("ros", common._env("ARENA_ROS_DISTRO"))
        common._row("python", platform.python_version())
        common._row("sims", ", ".join(sims) or "none")
        common._row("features", ", ".join(name for name in installed if name not in sims))


VERB = make_verb("version", run)
