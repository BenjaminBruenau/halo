"""Per-task pass rates from several kernel_eval.py runs of one model (one run per seed), to tell hard tasks from easy
ones. A task the model solves in every sample teaches it little. A task it solves in some samples is where training can
help most, and one it never solves may be out of reach or broken. Solved means the task's goal on the first answer
(Task.solved: F and R, or F and R+ for harden tasks).

    python -m competition.rtsafe.eval.task_difficulty <seed dir>... --out difficulty.jsonl
"""

import argparse
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.eval.kernel_eval import TaskResult


class TaskDifficulty(BaseModel):
    id: str
    kernel: str
    kind: str
    group: str
    samples: int
    solved: float  # share of samples whose first answer reached the task's goal
    resolved: float  # share of samples whose first answer passed the test (F)

    @property
    def band(self) -> str:
        return "always" if self.solved == 1 else "never" if self.solved == 0 else "sometimes"


def load_results(seed_dirs: list[Path]) -> dict[str, list[TaskResult]]:
    """Every seed's result of each task, by task id."""
    by_task: dict[str, list[TaskResult]] = defaultdict(list)
    for seed_dir in seed_dirs:
        for line in (seed_dir / "results.jsonl").read_text().splitlines():
            result = TaskResult.model_validate_json(line)
            by_task[result.task.id].append(result)
    return by_task


def task_difficulty(seed_dirs: list[Path]) -> list[TaskDifficulty]:
    """One record per task id found in any seed's results.jsonl."""
    out = []
    for task_id, results in sorted(load_results(seed_dirs).items()):
        task = results[0].task
        firsts = [r.attempts[0].verdict for r in results]
        out.append(TaskDifficulty(id=task_id, kernel=task.kernel, kind=task.kind, group=task.group,
                                  samples=len(results),
                                  solved=sum(task.solved(v) for v in firsts) / len(firsts),
                                  resolved=sum(v.F == 1 for v in firsts) / len(firsts)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seed_dirs", type=Path, nargs="+", help="kernel_eval.py output folders of one model")
    parser.add_argument("--out", type=Path, required=True, help="JSON lines, one record per task")
    args = parser.parse_args()
    records = task_difficulty(args.seed_dirs)
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in records))
    groups: dict[tuple[str, str], list[TaskDifficulty]] = defaultdict(list)
    for r in records:
        groups[(r.kind, r.group)].append(r)
    print("| Kind | Group | Tasks | Mean solved | Always | Sometimes | Never |")
    print("|---|---|---|---|---|---|---|")
    for (kind, group), rs in sorted(groups.items()):
        bands = Counter(r.band for r in rs)
        print(f"| {kind} | {group} | {len(rs)} | {statistics.mean(r.solved for r in rs):.2f} | {bands['always']} | "
              f"{bands['sometimes']} | {bands['never']} |")


if __name__ == "__main__":
    main()
