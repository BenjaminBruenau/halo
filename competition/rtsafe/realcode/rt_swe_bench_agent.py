"""The coding agent (agent.py) on RT-SWE-Bench's real tasks: bugs and allocations in ros2_controllers, taken from its
issues, its history and its open violations. RT-SWE-Bench's own scripts/evaluate.sh judges them (tests and R, it has no
R+). As with --check tests there, the agent can build the package and run the tests that are in the repository.

    python -m competition.rtsafe.realcode.rt_swe_bench_agent --benchmark <rt-swe-bench> --match 'rt-00[1235]|rt-013' \\
        --out <dir> --model <served name> [--thinking] [--seeds 0,1]

It starts containers of the benchmark's image, so it runs on a host with Docker.
"""

import argparse
import json
import os
import shutil
import subprocess
from functools import partial
from pathlib import Path

from competition.rtsafe.eval.endpoint import endpoint
from competition.rtsafe.eval.repo_files_eval import RepoVerdict
from competition.rtsafe.eval.repo_tasks import IMAGE, REPO
from competition.rtsafe.realcode.agent import SolveWithTests, add_session_options, run_sessions
from competition.rtsafe.realcode.task_score import broken

LOGS = {"build_pkg.log": "build.log", "test_pkg.log": "test.log"}  # its names for the logs that task_score.py reads
ALL_PASS = "0 errors, 0 failures"


class SolveRtSweBench(SolveWithTests):
    def load(self) -> dict:
        return {"image": IMAGE, "repo": REPO} | super().load()

    def evaluate(self, task: Path, patch: str, log: Path) -> RepoVerdict:
        log.mkdir(parents=True, exist_ok=True)
        (log / "patch.diff").write_text(patch)
        scorer = self.task_dir.parent.parent / "scripts" / "evaluate.sh"
        with self.slots:
            line = subprocess.run(["bash", str(scorer), str(task), str(log / "patch.diff") if patch else "none"],
                                  check=True, env={**os.environ, "LOG_DIR": str(log)}, capture_output=True,
                                  text=True).stdout
        for theirs, ours in LOGS.items():
            if (log / theirs).exists():
                shutil.copy(log / theirs, log / ours)
        return RepoVerdict.model_validate_json(line.strip().splitlines()[-1])

    def run(self, patch: str, log: Path) -> RepoVerdict:
        return self.evaluate(self.task_dir, patch, log)

    def run_tests(self, patch: str, log: Path) -> str:
        task = log / self.name
        shutil.copytree(self.task_dir, task, ignore=shutil.ignore_patterns("reference.diff", "naive.diff", "oracle.txt"))
        (task / "task.json").write_text(json.dumps({k: v for k, v in self.meta.items() if k != "test_patch"}))
        v = self.evaluate(task, patch, log)
        return broken(v.model_copy(update={"F": int(ALL_PASS in v.tests)}), log)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, required=True, help="a checkout of RT-SWE-Bench")
    add_session_options(parser)
    args = parser.parse_args()
    folders = sorted(p.parent for p in (args.benchmark.resolve() / "tasks").glob("*/task.json"))
    run_sessions(args, endpoint(parser, args), {f.name: partial(SolveRtSweBench, f) for f in folders})


if __name__ == "__main__":
    main()
