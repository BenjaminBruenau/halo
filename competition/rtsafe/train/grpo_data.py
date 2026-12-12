"""Offline GRPO rows from sampled answers: one group per task of the chosen split, with the first answer of every seed
(kernel_eval.py runs without repair rounds) as completions and a graded reward for each. A group whose rewards are all
equal carries no signal, so it is left out and counted. The completion is the model's whole reply
(answers/<task>/round_0.reply.txt), because the policy learns from what it wrote. Which answers count is described in
answers.py.

    python -m competition.rtsafe.train.grpo_data --splits splits.json --split train --condition C0 --out rows.jsonl \\
        --set <task root> <seed dir>... [--set <task root> <seed dir>...]
"""

import argparse
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.eval.kernel_eval import build_messages
from competition.rtsafe.scorer.verdict import ScoredVerdict
from competition.rtsafe.train.answers import add_arguments, split_answers


class Row(BaseModel):
    prompt: list[dict[str, str]]
    completions: list[list[dict[str, str]]]
    rewards: list[float]
    task: str
    kind: str
    kernel: str
    seeds: list[str]  # the seed folder of each completion


def reward(v: ScoredVerdict) -> float:
    """0 no build, 0.25 a test fails, 0.5 to 0.7 the tests pass and real-time calls allocate (more for a smaller share
    of allocating calls), 0.8 F and R, 1.0 F, R and R+. The steps follow the order in which a fix has to happen."""
    if v.build != 1:
        return 0.0
    if v.F != 1:
        return 0.25
    if v.R != 1:
        alloc = v.alloc
        share = alloc.allocating_cycles / alloc.cycles if alloc is not None and alloc.cycles else 1.0
        return 0.5 + 0.2 * (1.0 - share)
    return 1.0 if v.Rplus == 1 else 0.8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    args = parser.parse_args()
    answered, skipped = split_answers(args.set, args.splits, args.split)
    rows: list[Row] = []
    uniform: Counter[tuple[str, float]] = Counter()
    for task, answers in answered:
        first = sorted((run, a) for run, a in answers if a.round == 0)
        rewards = [reward(a.verdict) for _, a in first]
        if len(set(rewards)) < 2:
            uniform[task.kind, rewards[0]] += 1
            continue
        replies = [(Path(run) / "answers" / task.id / "round_0.reply.txt").read_text() for run, _ in first]
        rows.append(Row(prompt=build_messages(task, args.condition),
                        completions=[[{"role": "assistant", "content": r}] for r in replies], rewards=rewards,
                        task=task.id, kind=task.kind, kernel=task.kernel, seeds=[run for run, _ in first]))
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    by_kind = Counter(r.kind for r in rows)
    print(f"{len(rows)} groups with mixed rewards from {len(answered)} tasks: "
          + ", ".join(f"{k} {n}" for k, n in sorted(by_kind.items()))
          + f". Skipped {skipped} answered tasks that the task roots do not hold.")
    print("Left out, all completions with one reward: "
          + (", ".join(f"{k} at {r:g}: {n}" for (k, r), n in sorted(uniform.items())) or "none"))


if __name__ == "__main__":
    main()
