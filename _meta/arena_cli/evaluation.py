"""arena evaluation: recording, metrics, benchmarking."""

from arena_cli import common
from arena_cli.build import require_built_interfaces
from arena_cli.common import CLIError, Verb, make_verb

DESCRIPTION = "arena_evaluation for recording, metrics, and benchmarking."


def benchmark_argv(argv: list[str]) -> list[str]:
    """The command line of one benchmark runner in this container."""
    return ["ros2", "run", "arena_evaluation", "benchmark", *argv]


def benchmark(argv: list[str]) -> None:
    """run a benchmark suite (ros2 run arena_evaluation benchmark), `--lanes N` runs it as one run across N lanes, each in its own fork pinned per `--lane-cpus auto|off|<cpus>/<cpus>/...` (auto: lanes spread over the L3 caches)"""
    from arena_cli import fork

    n, rest = fork.split_lanes(argv)
    if n is None:
        if any(a == "--lane-cpus" or a.startswith("--lane-cpus=") for a in rest):
            raise CLIError("--lane-cpus pins the lanes of a --lanes run: add --lanes N, or drop --lane-cpus")
        require_built_interfaces("arena_evaluation")
        common._exec_launch(*benchmark_argv(rest))
    else:
        fork.run_shared(n, rest)


def list_(argv: list[str]) -> None:
    """list available evaluations"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation_cli", "list", *argv)


def status(argv: list[str]) -> None:
    """show status of a running or completed evaluation"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation_cli", "status", *argv)


def tail(argv: list[str]) -> None:
    """stream live output of a running evaluation"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation_cli", "tail", *argv)


def ps_(argv: list[str]) -> None:
    """list running arena processes (benchmark runner, sim, nodes)"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation_cli", "ps", *argv)


def console(argv: list[str]) -> None:
    """tail a benchmark run's console log, the runner.log every run writes"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation_cli", "console", *argv)


def serve(argv: list[str]) -> None:
    """serve the live web dashboard of benchmark runs on http://127.0.0.1:8765 until Ctrl-C (--port, --host, --data-root, --run-id)"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation_cli", "serve", *argv)


def acoustic(argv: list[str]) -> None:
    """acoustic field visualization (list, animate, snapshot)"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation", "acoustic", *argv)


def extract(argv: list[str]) -> None:
    """extract MCAP topics into the Parquet cache"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation", "extract", *argv)


def run(argv: list[str]) -> None:
    """process recording and generate HTML report"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation", "run", *argv)


def process(argv: list[str]) -> None:
    """process recording to generate metrics.parquet"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation", "process", *argv)


def report(argv: list[str]) -> None:
    """generate HTML report from processed metrics"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation", "report", *argv)


def plot(argv: list[str]) -> None:
    """generate static PNG plots from processed metrics"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation", "plot", *argv)


def query(argv: list[str]) -> None:
    """run a stored query or read-only SQL on a run and export the result"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation", "query", *argv)


def perception(argv: list[str]) -> None:
    """score the robots' perceived pedestrians against the simulator's (robot.mobile.peds:=perceived)"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation", "perception", *argv)


def kill(argv: list[str]) -> None:
    """stop arena processes by PID, --kind KIND or --all, SIGINT first (bare kill stops nothing and lists them)"""
    common._exec("ros2", "run", "arena_evaluation", "evaluation_cli", "kill", *argv)


COMMANDS: dict[str, Verb] = {
    v.name: v
    for v in [
        make_verb("benchmark", benchmark, passthrough=True),
        make_verb("list", list_, passthrough=True),
        make_verb("status", status, passthrough=True),
        make_verb("tail", tail, passthrough=True),
        make_verb("ps", ps_, passthrough=True),
        make_verb("kill", kill, passthrough=True),
        make_verb("console", console, passthrough=True),
        make_verb("serve", serve, passthrough=True),
        make_verb("extract", extract, passthrough=True),
        make_verb("run", run, passthrough=True),
        make_verb("process", process, passthrough=True),
        make_verb("report", report, passthrough=True),
        make_verb("plot", plot, passthrough=True),
        make_verb("query", query, passthrough=True),
        make_verb("acoustic", acoustic, passthrough=True),
        make_verb("perception", perception, passthrough=True),
    ]
}
