"""SFT rows from verified answers: for each task of the chosen split, the answers that kernel_eval.py scored as F, R
and R+ (whatever the task kind), each as one conversation with the eval's own prompt and the answer in one fenced
block, the format the eval asks for. An answer found in a later repair round counts too, because it answers the same
task. At most --per-task distinct answers per task, the earliest rounds first, so easy tasks do not dominate. Which
answers count is described in answers.py.

    python -m competition.rtsafe.train.sft_data --splits splits.json --split train --condition C0 --out rows.jsonl \\
        --set <task root> <seed dir>... [--set <task root> <seed dir>...]
"""

import argparse
from collections import Counter

from pydantic import BaseModel

from competition.rtsafe.eval.kernel_eval import Attempt, Task, build_messages
from competition.rtsafe.train.answers import SeedAnswer, add_arguments, split_answers


class Row(BaseModel):
    messages: list[dict[str, str]]
    task: str
    kind: str
    group: str
    kernel: str
    source_run: str  # the seed folder the answer comes from
    round: int


def verified(a: Attempt) -> bool:
    return a.verdict.F == 1 and a.verdict.R == 1 and a.verdict.Rplus == 1


def rows_for(task: Task, answers: list[SeedAnswer], condition: str, per_task: int) -> list[Row]:
    """Up to per_task rows with distinct code, earliest round first."""
    out, seen = [], set()
    for run, a in sorted(answers, key=lambda ra: (ra[1].round, ra[0])):
        if len(out) == per_task or not verified(a) or a.code in seen:
            continue
        seen.add(a.code)
        messages = [*build_messages(task, condition), {"role": "assistant", "content": f"```cpp\n{a.code}```"}]
        out.append(Row(messages=messages, task=task.id, kind=task.kind, group=task.group, kernel=task.kernel,
                       source_run=run, round=a.round))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument("--per-task", type=int, default=2)
    args = parser.parse_args()
    answered, skipped = split_answers(args.set, args.splits, args.split)
    rows = [row for task, answers in answered for row in rows_for(task, answers, args.condition, args.per_task)]
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    by_kind = Counter(r.kind for r in rows)
    print(f"{len(rows)} rows from {len({r.task for r in rows})} tasks: "
          + ", ".join(f"{k} {n}" for k, n in sorted(by_kind.items()))
          + f". Skipped {skipped} answered tasks that the task roots do not hold.")


if __name__ == "__main__":
    main()
