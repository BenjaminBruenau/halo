"""Training rows from RT-SWE-Bench agent episodes, limited to one split of the kernels. An episode is one JSON file of
agent_synthetic.py (one task, condition and sample) with the whole conversation and the kernel of each submission.

rescore: the last submitted kernel of every episode of the split, scored by our scorer (F, R and R+), one JSON line
per episode, resumable. The episodes' own verdicts come from RT-SWE-Bench's scorer, which has no R+.
grpo: one offline GRPO group per task and condition. Each sample's conversation after the task message is a multi-turn
completion (offline GRPO trains only its assistant turns), rewarded like grpo_data.py rewards a single answer. Groups
whose rewards are all equal are left out and counted.
sft: the conversations of episodes solved under R+ as multi-turn SFT rows, at most --per-task per task and condition.

    python -m competition.rtsafe.train.agent_rows rescore --splits splits.json --split train --tasks <task root> \\
        --malloc-guard <dir> --out verdicts.jsonl --workers 16 <episode root>...
    python -m competition.rtsafe.train.agent_rows grpo --verdicts verdicts.jsonl --out rows.jsonl
    python -m competition.rtsafe.train.agent_rows sft --verdicts verdicts.jsonl --per-task 1 --out rows.jsonl
"""

import argparse
import hashlib
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, Field

from competition.rtsafe.eval.kernel_eval import load_tasks
from competition.rtsafe.scorer.verdict import ScoredVerdict, score_kernel
from competition.rtsafe.train.grpo_data import Row as GroupRow
from competition.rtsafe.train.grpo_data import reward
from competition.rtsafe.train.splits import Splits


class Submission(BaseModel):
    kernel: str


class Episode(BaseModel):
    id: str  # the task id
    kernel: str
    kind: str
    condition: str
    sample: int
    messages: list[dict[str, str]]
    rounds: list[Submission] = Field(min_length=1)


class Rescored(BaseModel):
    episode: str  # the episode file
    task: str
    kernel: str
    kind: str
    condition: str
    verdict: ScoredVerdict


class ConversationRow(BaseModel):
    messages: list[dict[str, str]]
    task: str
    kind: str
    kernel: str
    condition: str
    episode: str


def split_episodes(roots: list[Path], splits_file: Path, split: str) -> list[tuple[Path, Episode]]:
    """Every episode under roots (<condition>/<task>/sample_<k>.json) whose kernel belongs to split. Raises on kernels
    the splits file does not know."""
    splits = Splits.model_validate_json(splits_file.read_text())
    out, unknown = [], set()
    for path in sorted(p for root in roots for p in root.glob("*/*/sample_*.json")):
        episode = Episode.model_validate_json(path.read_text())
        kernel = splits.kernels.get(episode.kernel)
        if kernel is None:
            unknown.add(episode.kernel)
        elif kernel.split == split:
            out.append((path, episode))
    if unknown:
        raise ValueError(f"kernels missing from the splits file: {sorted(unknown)}")
    return out


def read_rescored(path: Path) -> list[Rescored]:
    return [Rescored.model_validate_json(line) for line in path.read_text().splitlines()] if path.exists() else []


def rescore(args: argparse.Namespace) -> None:
    tasks = {t.id: t for t in load_tasks(args.tasks)}
    done = {r.episode for r in read_rescored(args.out)}
    todo = [(p, e) for p, e in split_episodes(args.roots, args.splits, args.split) if str(p) not in done]
    # Candidates must lie outside /tmp, which the sandbox replaces.
    candidates = args.out.parent / "candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    print(f"{len(todo)} episodes to score, {len(done)} scored before")

    def score(item: tuple[Path, Episode]) -> None:
        path, episode = item
        code = episode.rounds[-1].kernel
        candidate = candidates / f"{hashlib.sha256(code.encode()).hexdigest()[:16]}.hpp"
        candidate.write_text(code)
        verdict = score_kernel(tasks[episode.id].kernel_dir, candidate, args.malloc_guard)
        line = Rescored(episode=str(path), task=episode.id, kernel=episode.kernel, kind=episode.kind,
                        condition=episode.condition, verdict=verdict).model_dump_json()
        with lock, args.out.open("a") as fh:
            fh.write(line + "\n")

    with ThreadPoolExecutor(args.workers) as pool:
        for count, _ in enumerate(pool.map(score, todo), start=1):
            if count % 100 == 0:
                print(f"scored {count} of {len(todo)}", flush=True)


def completion_turns(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """The conversation after the system and task messages, without the turns after the agent's last reply, which the
    agent never acted on."""
    if [m["role"] for m in messages[:2]] != ["system", "user"]:
        raise ValueError("an episode must open with the system message and the task message")
    turns = messages[2:]
    last = max(i for i, m in enumerate(turns) if m["role"] == "assistant")
    return turns[:last + 1]


def grpo(args: argparse.Namespace) -> None:
    groups: dict[tuple[str, str], list[tuple[Rescored, Episode]]] = defaultdict(list)
    for r in read_rescored(args.verdicts):
        groups[r.task, r.condition].append((r, Episode.model_validate_json(Path(r.episode).read_text())))
    rows, uniform = [], Counter()
    for (task, _), members in sorted(groups.items()):
        members.sort(key=lambda m: m[1].sample)
        rewards = [reward(r.verdict) for r, _ in members]
        if len(set(rewards)) < 2:
            uniform[members[0][0].kind, rewards[0]] += 1
            continue
        first = members[0][1]
        rows.append(GroupRow(prompt=first.messages[:2], completions=[completion_turns(e.messages) for _, e in members],
                             rewards=rewards, task=task, kind=first.kind, kernel=first.kernel,
                             seeds=[r.episode for r, _ in members]))
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    print(f"{len(rows)} groups with mixed rewards from {len(groups)} task and condition pairs. Left out, all "
          "completions with one reward: " + (", ".join(f"{k} at {v:g}: {n}" for (k, v), n in sorted(uniform.items()))
                                             or "none"))


def sft(args: argparse.Namespace) -> None:
    taken: Counter[tuple[str, str]] = Counter()
    rows = []
    for r in sorted(read_rescored(args.verdicts), key=lambda r: r.episode):
        v = r.verdict
        if not (v.F == 1 and v.R == 1 and v.Rplus == 1) or taken[r.task, r.condition] == args.per_task:
            continue
        taken[r.task, r.condition] += 1
        episode = Episode.model_validate_json(Path(r.episode).read_text())
        messages = episode.messages[:2] + completion_turns(episode.messages)
        rows.append(ConversationRow(messages=messages, task=r.task, kind=r.kind, kernel=r.kernel,
                                    condition=r.condition, episode=r.episode))
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    print(f"{len(rows)} rows from {len(taken)} task and condition pairs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rescore")
    r.add_argument("--splits", type=Path, required=True)
    r.add_argument("--split", choices=("train", "dev", "test"), default="train")
    r.add_argument("--tasks", type=Path, required=True, help="the task root the episodes ran on")
    r.add_argument("--malloc-guard", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("roots", type=Path, nargs="+", help="episode roots, <condition>/<task>/sample_<k>.json below each")
    g = sub.add_parser("grpo")
    g.add_argument("--verdicts", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("sft")
    s.add_argument("--verdicts", type=Path, required=True)
    s.add_argument("--per-task", type=int, default=1)
    s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"rescore": rescore, "grpo": grpo, "sft": sft}[args.command](args)


if __name__ == "__main__":
    main()
