"""Two models on the same tasks, several kernel_eval.py seeds each (for example a model before and after training):
per kind the solved share of both on the first answer, the tasks one model solves more often than the other, a 95% CI
of the difference that resamples kernels, and where the first answers fail. Only tasks both models answered count.
Solved means the task's goal as in task_difficulty.py. The stored results name each task's files under /kernels, so
run it in the scorer image with the task root mounted there, as run_kernel_eval.sh does:

    python -m competition.rtsafe.eval.compare_runs --a <seed dir>... --b <seed dir>... [--names base tuned]
"""

import argparse
import re
from collections import Counter
from pathlib import Path

from competition.rtsafe.eval.kernel_eval import KINDS, TaskResult, cluster_ci
from competition.rtsafe.eval.task_difficulty import load_results
from competition.rtsafe.scorer.verdict import ScoredVerdict

STAGES = ("no build", "test fails", "allocates", "hazard", "F, R and R+")
# Static or thread-local storage that an answer adds: a way to keep buffers across calls that the test may not catch
# (shared state between instances, first-call setup).
STATIC_STORAGE = re.compile(r"\b(thread_local|static)\b(?!_cast|_assert)")


def stage(v: ScoredVerdict) -> str:
    """The first check an answer fails, in the order build, tests, allocations (R), hazards (R+)."""
    if v.build != 1:
        return "no build"
    if v.F != 1:
        return "test fails"
    if v.R != 1:
        return "allocates"
    return "hazard" if v.Rplus != 1 else "F, R and R+"


def solved_share(results: list[TaskResult]) -> float:
    return sum(r.task.solved(r.attempts[0].verdict) for r in results) / len(results)


def adds_static_storage(r: TaskResult) -> bool:
    return len(STATIC_STORAGE.findall(r.attempts[0].code)) > len(STATIC_STORAGE.findall(r.task.start.read_text()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, nargs="+", required=True, help="kernel_eval.py seed folders of model A")
    parser.add_argument("--b", type=Path, nargs="+", required=True, help="kernel_eval.py seed folders of model B")
    parser.add_argument("--names", nargs=2, default=("A", "B"))
    args = parser.parse_args()
    name_a, name_b = args.names
    runs = {name_a: load_results(args.a), name_b: load_results(args.b)}
    common = sorted(runs[name_a].keys() & runs[name_b].keys())
    print(f"{len(common)} tasks answered by both ({len(runs[name_a])} by {name_a}, {len(runs[name_b])} by {name_b}).\n")

    print(f"| Kind | Tasks | {name_a} solved % | {name_b} solved % | {name_b} − {name_a} (95% CI) | "
          f"Better in {name_b} | Worse in {name_b} |")
    print("|---|---|---|---|---|---|---|")
    for kind in KINDS:
        ids = [t for t in common if runs[name_a][t][0].task.kind == kind]
        if not ids:
            continue
        diffs = [(runs[name_a][t][0].task.kernel, solved_share(runs[name_b][t]) - solved_share(runs[name_a][t]))
                 for t in ids]
        mean_a = 100 * sum(solved_share(runs[name_a][t]) for t in ids) / len(ids)
        mean_b = 100 * sum(solved_share(runs[name_b][t]) for t in ids) / len(ids)
        diff, lo, hi = cluster_ci(diffs)
        print(f"| {kind} | {len(ids)} | {mean_a:.1f} | {mean_b:.1f} | {diff:+.1f} ({lo:+.1f} to {hi:+.1f}) | "
              f"{sum(d > 0 for _, d in diffs)} | {sum(d < 0 for _, d in diffs)} |")

    print("\nFirst answers by the first check they fail, in percent of all seeds' answers:\n")
    print("| Kind | Model | Answers | " + " | ".join(STAGES) + " | Mean tokens | Cut at the limit | Add static storage |")
    print("|---|---|---|" + "---|" * (len(STAGES) + 3))
    for kind in KINDS:
        for name, by_task in runs.items():
            rs = [r for t in common for r in by_task[t] if r.task.kind == kind]
            if not rs:
                continue
            stages = Counter(stage(r.attempts[0].verdict) for r in rs)
            print(f"| {kind} | {name} | {len(rs)} | " + " | ".join(f"{100 * stages[s] / len(rs):.1f}" for s in STAGES)
                  + f" | {sum(r.attempts[0].completion_tokens for r in rs) / len(rs):.0f}"
                  + f" | {sum(r.attempts[0].finish_reason == 'length' for r in rs)}"
                  + f" | {sum(adds_static_storage(r) for r in rs)} |")


if __name__ == "__main__":
    main()
