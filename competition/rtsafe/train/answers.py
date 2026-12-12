"""The answers kernel_eval.py runs stored, grouped by task and limited to one split of the kernels: the input of the
training-row builders (sft_data.py, grpo_data.py). Each --set names a task root, then the seed folders that ran on it.
The task root decides which tasks count: answers to tasks it does not hold (for example of kernels left out of a newer
set) are skipped and counted."""

import argparse
from pathlib import Path

from competition.rtsafe.eval.kernel_eval import Attempt, Task, TaskResult, load_tasks
from competition.rtsafe.train.splits import Splits

SeedAnswer = tuple[str, Attempt]  # the seed folder and one attempt stored in it


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="train")
    parser.add_argument("--condition", default="C0", help="the prompt condition of the rows")
    parser.add_argument("--set", nargs="+", action="append", required=True, metavar="PATH",
                        help="a task root, then the kernel_eval.py seed folders that ran on it")
    parser.add_argument("--out", type=Path, required=True)


def split_answers(sets: list[list[str]], splits_file: Path, split: str) -> tuple[list[tuple[Task, list[SeedAnswer]]],
                                                                                    int]:
    """The tasks of the split that have answers, each with every (seed folder, attempt), in the order of the sets
    and then of task id. Also returns the count of answered tasks the task roots do not hold. Raises on kernels the
    splits file does not know."""
    splits = Splits.model_validate_json(splits_file.read_text())
    out: list[tuple[Task, list[SeedAnswer]]] = []
    unknown: set[str] = set()
    skipped = 0
    for task_root, *seed_dirs in sets:
        tasks = {t.id: t for t in load_tasks(Path(task_root))}
        answers: dict[str, list[SeedAnswer]] = {}
        for seed_dir in seed_dirs:
            for line in (Path(seed_dir) / "results.jsonl").read_text().splitlines():
                result = TaskResult.model_validate_json(line)
                answers.setdefault(result.task.id, []).extend((seed_dir, a) for a in result.attempts)
        for task_id, task_answers in sorted(answers.items()):
            task = tasks.get(task_id)
            if task is None:
                skipped += 1
                continue
            kernel = splits.kernels.get(task.kernel)
            if kernel is None:
                unknown.add(task.kernel)
            elif kernel.split == split:
                out.append((task, task_answers))
    if unknown:
        raise ValueError(f"kernels missing from the splits file: {sorted(unknown)}")
    return out, skipped
