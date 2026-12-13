"""The coding agent of realcode/agent.py on the synthetic kernels: it reads spec.md, changes kernel.hpp, and its check is
the kernel scorer (hidden test, malloc-guard, real-time hazards) in a bwrap sandbox. A check takes seconds instead of
the minutes of a repository build, so this is the quick source of agent sessions, for training and for measuring.

It runs in the scorer image, which has the compilers, malloc-guard and the openai package:

    VLLM_SERVER_URL=... python -m competition.rtsafe.eval.kernel_agent --kernels <kernel dirs>... \\
        --malloc-guard /opt/malloc_guard --model <served name> --out <dir> [--kinds implement,remediate,...]

--out must lie outside /tmp, which the sandbox replaces. The sessions have the same form as those on real code.
"""

import argparse
import shutil
import threading
from functools import partial
from pathlib import Path

from competition.rtsafe.eval.endpoint import endpoint
from competition.rtsafe.eval.kernel_eval import KINDS, TASK_TEXT, Task, alloc_report, hazard_report, load_tasks
from competition.rtsafe.eval.repo_files_eval import RepoVerdict
from competition.rtsafe.realcode.agent import Solve, add_session_options, run_sessions
from competition.rtsafe.scorer.framework import FRAMEWORK_DIR, uses_framework
from competition.rtsafe.scorer.verdict import ScoredVerdict, score_kernel

SOURCE = "kernel.hpp"
VERDICT = "verdict.json"  # the kernel scorer's whole verdict, beside the candidate it belongs to
SYSTEM = """{role} The folder holds spec.md, the specification of one C++20 class, and kernel.hpp, its header-only
implementation. Solve the user's task by changing kernel.hpp with the tools. {check} compiles kernel.hpp into a hidden
test, runs it and reports heap allocations, locks, waits and output in the real-time methods. {talk} Keep the public API
exactly as in spec.md. {end}"""


def kernel_feedback(v: ScoredVerdict) -> str:
    if v.build == 0:
        return f"The build failed.\n{v.build_error}"
    if v.F == 1 and v.Rplus == 1:
        return "The build works, the hidden test passes and the real-time methods are clean."
    parts = ["The build works."]
    parts.append(f"The hidden test fails: {v.mismatch or v.run_error}" if v.F == 0 else "The hidden test passes.")
    if v.R == 0:
        parts.append(alloc_report(v))
    elif v.Rplus == 0:
        parts.append(f"The real-time methods are not clean:\n{hazard_report(v)}")
    return "\n\n".join(parts)


class SolveKernel(Solve):
    system = SYSTEM

    def __init__(self, task: Task, malloc_guard: Path, logs: Path, slots: threading.Semaphore):
        self.task, self.malloc_guard = task, malloc_guard
        self.logs, self.slots = logs, slots
        self.name, self.meta = task.id, {"repo": task.kernel}
        self.verdicts = {}

    def fill(self, root: Path) -> None:
        self.root = root
        shutil.copyfile(self.task.kernel_dir / "spec.md", root / "spec.md")
        shutil.copyfile(self.task.start, root / SOURCE)
        if uses_framework(self.task.start.read_text()):
            shutil.copytree(FRAMEWORK_DIR, root / FRAMEWORK_DIR.name)

    def prompt(self) -> str:
        return TASK_TEXT[self.task.kind]

    def run(self, patch: str, log: Path) -> RepoVerdict:
        log.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / SOURCE, log / SOURCE)
        with self.slots:
            v = score_kernel(self.task.kernel_dir, log / SOURCE, self.malloc_guard)
        (log / VERDICT).write_text(v.model_dump_json())
        return RepoVerdict(applied=1, build=v.build, F=v.F, R=v.R, Rplus=v.Rplus, tests=v.mismatch, logs=str(log))

    def check(self, patch: str) -> str:
        return kernel_feedback(ScoredVerdict.model_validate_json((self.verdict(patch)[1] / VERDICT).read_text()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernels", type=Path, nargs="+", required=True, help="folders of kernel folders")
    parser.add_argument("--malloc-guard", type=Path, required=True)
    parser.add_argument("--kinds", default=",".join(KINDS))
    add_session_options(parser)
    args = parser.parse_args()
    args.out = args.out.resolve()
    tasks = [t for root in args.kernels for t in load_tasks(root.resolve()) if t.kind in args.kinds.split(",")]
    run_sessions(args, endpoint(parser, args), {t.id: partial(SolveKernel, t, args.malloc_guard) for t in tasks})


if __name__ == "__main__":
    main()
