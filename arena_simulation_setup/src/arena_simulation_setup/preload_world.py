"""Entry point of `ros2 run arena_simulation_setup preload_world`, exiting 130 on Ctrl-C from its first line on."""

import sys


def main() -> None:
    try:
        from arena_simulation_setup import preload

        code = preload.main()
    except KeyboardInterrupt:
        code = 130
    sys.exit(code)
