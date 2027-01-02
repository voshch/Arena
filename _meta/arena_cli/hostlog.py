"""The output of a host verb as clean text: the whole of it in a file, without package noise and with one status line for whoever follows."""

import fcntl
import os
import pty
import re
import select
import struct
import subprocess
import sys
import termios
import time
from typing import TextIO

STATUS_S = 1.0
SILENT_S = 5.0
KEPT_S = 30.0
STATUS_COLUMNS = 78
RUN_ENV = "ARENA_LOGGED"
REPLACE = "\x1b[1A\x1b[2K"

_MOVE = re.compile(r"\x1b\[\d*[ABEFHf]")
_STYLE = re.compile(r"\x1b\[[\d;]*m")
_CONTROL = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-ln-~]|\x1b[@-Z\\-_()=>][0-9A-B]?|[\x00-\x08\x0b-\x1a\x1c-\x1f\x7f]")
_SPINNER = re.compile(r"^[\s\u2800-\u28ff\u2588\u2591]+")
_BAR = re.compile(
    r"^\d+% \[|^Progress: \[|^\[[^\]]+\] \[\d+/\d+ complete\]|[\u2800-\u28ff\u2588\u2591\u2501]|\d[\d.]* ?[kKMG]?i?B ?/ ?\d[\d.]* ?[kKMG]?i?B|\(\d+/\d+\)\s*$"
    r"|^\s*(Building|Preparing packages|Resolving dependencies|Installing wheels)\b.*(@ file|\.\.\.)"
)
_ROW = re.compile(r"\[[\u2800-\u28ff]\]\s*")
_SINCE = re.compile(r"\(\d+[\dhms. ]*\)$")
_STATUS = re.compile(r"^\[(?:\d+ h \d+ min|\d+ min \d+ s|\d+ s)\] ")
_COLCON = re.compile(r"^\[[^\]]+\] \[(\d+)/(\d+) complete\](?: \[[^\]]*ongoing\])?(.*)$")
_JOB = re.compile(r"\[([^\s:\]]+)(?::\S+)?(?: (\d+%))? - ([^\]]+)\]")
_NOISE = re.compile(
    r"^(#\d+ \d+\.\d+( |$)|#\d+ (sha256:|resolve |extracting |transferring |naming |writing |exporting |reading )|#\d+ \.\.\.$"
    r"|(Get|Hit|Ign|Fetched|Selecting previously|Preparing to unpack|Unpacking|Setting up|Processing triggers|Created symlink|update-alternatives:|Adding |Removing |\(Reading database)[: \d(]"
    r"|(Reading|Building|Preparing) (package lists|dependency tree|state information)"
    r"|(remote|Receiving objects|Resolving deltas|Counting objects|Compressing objects|Updating files): "
    r"|\s*[+~-] \S+==\S+|\d+% \[|Progress: \[|--> |[0-9a-f]{64}$|Skip distro |\[Processing: |[MADU]\t|Solving dependencies|debconf: |Extracting templates |\S+ (is already the newest version|set to manually installed)|Skipping submodule |Need to get |After this operation|\d+ upgraded, )"
)
_HASH = re.compile(r"^(--> )?(Using cache )?[0-9a-f]{12,64}$")
_COMMAND = re.compile(r"^(BUILDING: |INDEXING: |Building paths: |#\d+ \[|(\[\d+/\d+\] )?STEP \d+/\d+: )")
COMMAND_COLUMNS = 120
_LISTED = re.compile(r"^(The following .*packages|(Suggested|Recommended) packages:|There is no tracking information|If you wish to set tracking|If you want to create a new branch|Or undo this operation)")
_ADVICE = re.compile(
    r"^(You are in 'detached HEAD'|changes and commit them|state without impacting|do so \(now or later\)|Turn off this advice|Please specify which branch|See git-pull\(1\)|Your branch (is|and) "
    r"|\(use \"git |  git (switch|pull|branch|push) )"
)


def _told(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min {rest} s" if minutes else f"{rest} s"


def read(raw: str) -> tuple[str, str]:
    """What a line does on a terminal, `line`, `row` when it takes the place of the one above or `bar` when it redraws progress, and the text it leaves there, styles kept."""
    raw = raw.rstrip("\r")
    moved = list(_MOVE.finditer(raw))
    parts = raw[moved[-1].end() :] if moved else raw
    drawn = [_CONTROL.sub("", part).rstrip() for part in parts.split("\r")]
    styled = next((part for part in reversed(drawn) if _STYLE.sub("", part).strip()), "")
    text = _STYLE.sub("", styled).rstrip()
    spun = _SPINNER.match(text)
    if (spun and spun.group().strip()) or _ROW.search(text) or _STATUS.match(text) or _COLCON.match(text) or ((moved or len(drawn) > 1) and (not text.strip() or _BAR.search(text))):
        return "bar", text
    return ("row" if moved else "line"), styled


def doing(text: str) -> str:
    """What a progress bar says is being done."""
    built = _COLCON.match(text)
    if not built:
        said = " ".join(_ROW.sub("", _SPINNER.sub("", text)).split())
        phase = re.match(r"(\[\d+/\d+\] )?\S+==\S+", said)
        return f"{'installing' if phase[1] else 'resolving'} python packages, {said}" if phase else said
    jobs = [f"{name}{f' {share}' if share else ''} ({re.sub(r'[.][0-9]+s', 's', since)})" for name, share, since in _JOB.findall(built[3])]
    more = f" and {len(jobs) - 2} more" if len(jobs) > 2 else ""
    return (f"building {', '.join(jobs[:2])}{more}, " if jobs else "") + f"{built[1]} of {built[2]} packages done"


def noise(text: str) -> bool:
    """Whether a line only says which package or layer a step is at."""
    return bool(_NOISE.match(text) or _LISTED.match(text) or _ADVICE.match(text))


class Log:
    """Shows lines as they come and progress as one line that takes its own place. With a file, that gets every line in plain text and the progress every KEPT_S, and the noise is not shown."""

    def __init__(self, file: TextIO | None, started: float) -> None:
        self.file = file
        self.started = self.shown = self.kept = self.noted = self.since = started
        self.doing = self.last = ""
        self.timed = False
        self.fresh = False
        self.status_up = False
        self.bar_read = False
        self.row = ""
        self.steps: set[str] = set()
        self.listing = False
        self.stderr: list[str] = []
        self.stderr_open = False
        self.blank = {True: True, False: True}

    def _keep(self, text: str, now: float) -> None:
        if self.file and (text or not self.blank[False]):
            print(text, file=self.file, flush=True)
        self.blank[False] = not text
        self.kept = now

    def _show(self, text: str, now: float, over: bool = False, status: bool = False) -> None:
        if not text and self.blank[True]:
            return
        print(f"{REPLACE * (self.status_up + over)}{text}", flush=True)
        self.blank[True] = not text
        self.status_up = status
        self.shown = now

    def _keep_row(self, now: float) -> None:
        if self.row:
            self._keep(self.row, now)
            self.row = ""

    def _held(self, text: str, styled: str, now: float) -> bool:
        """Whether a line is stderr of a package, which is shown only when the package did not finish."""
        if self.file and text.startswith("--- stderr: "):
            self.stderr, self.stderr_open = [styled], True
        elif self.stderr_open:
            self.stderr.append(styled)
            self.stderr_open = text != "---"
        else:
            held, self.stderr = self.stderr, []
            for line in held if not text.startswith("Finished <<<") else []:
                self._show(_STYLE.sub("", line).rstrip(), now)
            return False
        return True

    def bar(self, styled: str) -> None:
        text = _STYLE.sub("", styled).rstrip()
        if not text:
            return
        inner = _STATUS.match(text)
        self.doing = text[inner.end() :] if inner else doing(text)
        self.timed = bool(inner or _COLCON.match(text) or _SINCE.search(text))
        self.fresh = True
        self.bar_read = True

    def line(self, raw: str, now: float) -> None:
        kind, styled = read(raw)
        text = _STYLE.sub("", styled).rstrip()
        if kind == "bar":
            self.bar(text)
            return
        over = kind == "row" and not self.bar_read
        self.bar_read = False
        if over:
            self.row = text
            self._show(text if self.file else styled, now, over=True)
            return
        self._keep_row(now)
        self.listing = bool(_LISTED.match(text)) or (self.listing and text.startswith("  "))
        hidden = bool(self.file) and (self.listing or noise(text) or text in self.steps or (not text and bool(self.steps)))
        if text:
            self.steps = self.steps | {text} if re.match(r"#\d+ ", text) else set()
        self._keep(text, now)
        if self._held(text, styled, now):
            return
        if hidden:
            if text and not _HASH.search(text):
                self.doing, self.timed, self.fresh = " ".join(text.split()), False, True
            return
        self.last = " ".join(text.split()) or self.last
        if self.file and _COMMAND.match(text):
            text = " ".join(text.split())
            text = text if len(text) <= COMMAND_COLUMNS else f"{text[: COMMAND_COLUMNS - 3]}..."
        self._show(text if self.file else styled, now)
        self.doing, self.timed, self.fresh, self.since = "", False, False, now

    def status(self, now: float) -> str:
        """How long all of it has run, what is being done and since when."""
        since = "" if self.timed else f" ({_told(now - self.since)})"
        room = STATUS_COLUMNS - len(_told(now - self.started)) - len(since) - 3
        what = self.doing or (f"still running, last: {self.last}" if self.last else "still running")
        return f"[{_told(now - self.started)}] {what if len(what) <= room else what[: room - 3] + '...'}{since}"

    def beat(self, now: float) -> None:
        """Bring the status line up to date: at most every STATUS_S with news, every SILENT_S without."""
        if now - self.shown >= (STATUS_S if self.fresh else SILENT_S):
            self.fresh = False
            self._show(self.status(now), now, status=True)
        if now - self.noted >= KEPT_S and (self.bar_read or now - self.kept >= KEPT_S):
            self._keep_row(now)
            self._keep(self.status(now), now)
            self.noted = now


def pump(log: Log, source: int, ended: subprocess.Popen[bytes] | None = None) -> None:
    """Feed what source holds to the log, line by line and a bar as soon as it is drawn, until it closes or the process is over."""
    rest = b""
    while True:
        if select.select([source], [], [], 0.2)[0]:
            try:
                chunk = os.read(source, 65536)
            except OSError:
                break
            if not chunk:
                break
            *lines, rest = (rest + chunk).split(b"\n")
            for line in lines:
                log.line(line.decode("utf-8", "replace"), time.monotonic())
            cut = rest.rfind(b"\r", 0, max(len(rest) - 1, 0))
            if cut >= 0:
                log.bar(read(rest[:cut].decode("utf-8", "replace"))[1])
                rest = rest[cut + 1 :]
        elif ended and ended.poll() is not None:
            break
        log.beat(time.monotonic())
    if rest:
        log.line(rest.decode("utf-8", "replace"), time.monotonic())


def run(command: list[str]) -> int:
    """Run a command on a terminal of its own, so that it draws its progress, and show that as clean lines at once."""
    ours, theirs = pty.openpty()
    fcntl.ioctl(theirs, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 200, 0, 0))
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=theirs, stderr=theirs, env={**os.environ, "PAGER": "cat", "GIT_PAGER": "cat", RUN_ENV: "1"})
    os.close(theirs)
    pump(Log(None, time.monotonic()), ours, process)
    code = process.wait()
    return code if code >= 0 else 128 - code


def main(argv: list[str]) -> int:
    """`--run COMMAND...` shows a command, else stdin is shown, and kept in the file argv names."""
    if argv[:1] == ["--run"]:
        return run(argv[1:])
    if not argv:
        pump(Log(None, time.monotonic()), 0)
        return 0
    with open(argv[0], "a", encoding="utf-8") as file:
        pump(Log(file, time.monotonic()), 0)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
