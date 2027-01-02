"""Arena's logo in a terminal: a picture where the terminal draws one, else its three bars, else only the facts beside it."""

import base64
import dataclasses
import functools
import math
import os
import re
import select
import sys
import termios
import time
import tty

from arena_bringup import branding, defaults, mark

ROWS = 3
ANSWER_S = 2.0
MIN_COLUMNS = 60

DEVICE = rb"\033\[\?([\d;]*)c"
INKS = {
    "dark": ((244, 244, 244), (232, 48, 48), (166, 144, 144), (244, 244, 244)),
    "light": ((53, 53, 53), (171, 0, 0), (166, 144, 144), (0, 0, 0)),
}
NEWS = "33"
QUIET = "2"
BARS = ("39", "38;5;160", "38;5;138")
BAR_COLUMNS = 3
BAR_HEIGHTS = (12, 18, 24)


@dataclasses.dataclass(frozen=True)
class Terminal:
    """What the terminal says about itself."""

    name: str = ""
    ground: str = ""
    cell: tuple[int, int] = (0, 0)
    pictures: bool = False


def _color() -> bool:
    return not os.environ.get("NO_COLOR") and os.environ.get("TERM", "dumb") not in ("dumb", "linux")


def _styled(style: str, text: str) -> str:
    return f"\033[{style}m{text}\033[0m" if _color() else text


def _blocks() -> bool:
    return "utf" in (sys.stderr.encoding or "").lower() and os.environ.get("TERM") != "linux"


def _ask(fd: int, queries: bytes) -> bytes:
    """The answer to queries, up to the device attributes, which every terminal sends."""
    os.write(fd, queries + b"\033[c")
    end = time.monotonic() + ANSWER_S
    answer = b""
    while not re.search(DEVICE, answer):
        if not select.select([fd], [], [], max(0.0, end - time.monotonic()))[0]:
            termios.tcflush(fd, termios.TCIFLUSH)
            return b""
        answer += os.read(fd, 4096)
    return answer


@functools.cache
def terminal() -> Terminal:
    """Ask the terminal of this process for its name, ground, cell size and pictures, unless input is waiting that the answer would mix with."""
    try:
        fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    except OSError:
        return Terminal()
    if os.tcgetpgrp(fd) != os.getpgrp():
        os.close(fd)
        return Terminal()
    before = termios.tcgetattr(fd)
    try:
        tty.setraw(fd, termios.TCSADRAIN)
        if select.select([fd], [], [], 0)[0]:
            return Terminal()
        answer = _ask(fd, b"\033[>0q\033]11;?\033\\\033[16t")
        named = re.search(rb"\033P>\|([^\033]*)", answer)
        name = named[1].decode(errors="replace") if named else ""
        pictures = bool(name) and not name.startswith("tmux") and b"_Gi=31;OK" in _ask(fd, b"\033_Gi=31,s=1,v=1,a=q,t=d,f=24;AAAA\033\\")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, before)
        os.close(fd)
    rgb = re.search(rb"\]11;rgb:(\w\w)\w*/(\w\w)\w*/(\w\w)", answer)
    size = re.search(rb"\033\[6;(\d+);(\d+)t", answer)
    cell = (int(size[2]), int(size[1])) if size else (0, 0)
    ground = "" if rgb is None else "light" if sum(int(part, 16) for part in rgb.groups()) > 382 else "dark"
    return Terminal(name, ground, cell, pictures and all(cell))


def picture(term: Terminal, rows: int) -> tuple[str, int]:
    """The command that draws the mark rows high at the cursor without moving it, and its width in columns."""
    width, height = term.cell
    columns = math.ceil(rows * height * mark.WIDTH / mark.HEIGHT / width)
    data = base64.b64encode(mark.png(columns * width, rows * height, INKS[term.ground or "dark"])).decode()
    chunks = [data[i : i + 4096] for i in range(0, len(data), 4096)]
    out = ""
    for i, chunk in enumerate(chunks):
        head = f"a=T,f=100,c={columns},r={rows},C=1,q=2," if i == 0 else ""
        out += f"\033_G{head}m={int(i < len(chunks) - 1)};{chunk}\033\\"
    return out, columns


def _bars() -> list[str]:
    """The mark's three upright bars in block characters, ROWS lines high."""
    lines = []
    for row in range(ROWS):
        cells = []
        for style, height in zip(BARS, BAR_HEIGHTS, strict=True):
            filled = min(8, max(0, height - 8 * (ROWS - 1 - row)))
            if filled == 8:
                cells.append(f"\033[{style};7m{' ' * BAR_COLUMNS}\033[0m")
            else:
                cells.append(f"\033[{style}m{(chr(0x2580 + filled) if filled else ' ') * BAR_COLUMNS}\033[0m")
        lines.append(" ".join(cells))
    return lines


def _facts(news: bool) -> list[str]:
    """The name, the checkout, and what is known before the environment is sourced."""
    fork = os.environ.get("ARENA_FORK", "")
    where = f"fork {fork}" if fork else "dev container" if os.environ.get("ARENA_CONTAINER") else "host"
    given = os.environ.get("ROS_DOMAIN_ID", "")
    domain = given or os.environ["ARENA_FORK_DOMAIN_ID"] if os.environ.get("ARENA_FORK_DOMAIN_ID") else defaults.workspace_setting("ROS_DOMAIN_ID") or given or "1"
    network = "isolated" if os.environ.get("ARENA_ISOLATED") else defaults.workspace_setting("ARENA_NET") or "local"
    name = f"{_styled('1', branding.NAME)}  {_styled(QUIET, branding.version())}"
    if news:
        name += f"  {_styled(NEWS, 'update available')}"
    return [
        name,
        f"{where}, GPU {'on' if os.path.exists('/dev/nvidiactl') else 'off'}",
        f"ROS domain {domain}, network {network}",
    ]


def greeting(term: Terminal, news: bool) -> str:
    """The mark with the facts beside it, its three bars without pictures, or the facts alone."""
    facts = _facts(news)
    if not term.pictures:
        leads = [f"{bars}  " for bars in _bars()] if _color() and _blocks() else [""] * ROWS
        return "".join(f"  {lead}{fact}\n" for lead, fact in zip(leads, facts, strict=True)) + "\n"
    drawn, columns = picture(term, ROWS)
    out = "\n" * ROWS + f"\033[{ROWS}A\0337\033[2C{drawn}\033[?7l"
    for i, fact in enumerate(facts):
        out += f"\0338{f'\033[{i}B' if i else ''}\033[{columns + 4}C{fact}"
    return out + f"\033[?7h\0338\033[{ROWS}B\n"


def line(words: list[str]) -> str:
    """The mark's three bars, the name, the version and words in one line."""
    bars = "\033[39m\u2583\033[38;5;160m\u2585\033[38;5;138m\u2587\033[0m " if _color() and _blocks() else ""
    return f"  {bars}{_styled('1', branding.NAME)}  {_styled(QUIET, branding.version())}   {'   '.join(words)}\n"


def _write(text: str) -> None:
    sys.stderr.flush()
    os.write(2, text.encode())


def at_launch(anon: bool, words: list[str]) -> None:
    """Write `line` to a real terminal, nothing with anon, to a file or pipe, or in CI."""
    if not anon and not os.environ.get("CI") and sys.stdout.isatty() and sys.stderr.isatty():
        _write(line(words))


def theme(given: str = "") -> str:
    """`defaults.resolve_theme`, asking the terminal when neither the value given nor the setting decides."""
    fixed = defaults.resolve_theme(given, terminal="")
    if fixed:
        return fixed
    asked = Terminal() if os.environ.get("CI") or not _color() else terminal()
    return asked.ground or os.environ.get("ARENA_TERMINAL_THEME") or "dark"


def at_return(where: str, news: bool) -> None:
    """Write `line` with the fork and the workspace, for a terminal that saw `greeting` already."""
    fork = os.environ.get("ARENA_FORK", "")
    _write(line([*([f"fork {fork}"] if fork else []), where, *([_styled(NEWS, "update available")] if news else [])]))


def at_source(news: bool) -> str:
    """Write `greeting`, with a word on news when the upstream has any, and return the ground of the terminal."""
    term = terminal() if _color() and os.get_terminal_size(2).columns >= MIN_COLUMNS else Terminal()
    _write(greeting(term, news))
    return term.ground
