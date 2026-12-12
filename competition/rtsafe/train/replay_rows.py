"""Replay rows against drift: general prompts answered by the base model itself, mixed into the SFT set so that the
tuned model keeps its behavior outside the trained tasks (its answer length and reasoning, and how it follows a stated
format). Only the prompts come from a public dataset, the answers are the base model's own.

    python -m competition.rtsafe.train.replay_rows prompts --dataset HuggingFaceTB/smoltalk --config all \\
        --exclude-sources smol-constraints,apigen-80k --count 600 --against <eval prompts.jsonl>... --out prompts.jsonl
    VLLM_SERVER_URL=... python -m competition.rtsafe.train.replay_rows answer --model <served base model> \\
        --prompts prompts.jsonl --out rows.jsonl [--thinking]

answer writes each row as it arrives and skips the prompts whose rows are stored, so a stopped run can go on. With
--thinking the model reasons first and the row holds the reasoning too (the server needs --reasoning-parser gemma4).
Then a prompt without a system turn gets SYSTEM, see chat_rows.py. An answer cut at its token limit is left out: it
would teach the model to stop in the middle.

--against names lm-evaluation-harness sample files (samples_*.jsonl): a prompt that shares a run of OVERLAP_WORDS words
with one of their questions is dropped, so no general eval leaks into training.
"""

import argparse
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from datasets import load_dataset
from pydantic import BaseModel

from competition.rtsafe.eval.client import chat, request_seed
from competition.rtsafe.train.chat_rows import answered

MIN_CHARS, MAX_CHARS = 20, 4000
MAX_TOKENS = 2048
MAX_TOKENS_THINKING = 8192
SYSTEM = "You are a helpful assistant."
OVERLAP_WORDS = 10
WORD = re.compile(r"[a-z0-9]+")


class ReplayPrompt(BaseModel):
    id: int
    source: str
    messages: list[dict[str, str]]


class ReplayRow(BaseModel):
    messages: list[dict[str, str]]
    task: str
    source: str
    completion_tokens: int


def word_runs(text: str) -> set[tuple[str, ...]]:
    words = WORD.findall(text.lower())
    return {tuple(words[i:i + OVERLAP_WORDS]) for i in range(len(words) - OVERLAP_WORDS + 1)}


def prompts(args: argparse.Namespace) -> None:
    held_out: set[tuple[str, ...]] = set()
    for path in args.against:
        for line in path.read_text().splitlines():
            doc = json.loads(line)["doc"]
            held_out |= word_runs(doc.get("prompt") or doc["question"])  # IFEval's field, then GSM8K's and MMLU-Pro's
    stream = load_dataset(args.dataset, args.config, split="train", streaming=True).shuffle(
        seed=args.seed, buffer_size=20_000)
    out: list[ReplayPrompt] = []
    overlapping = 0
    for i, row in enumerate(stream):
        # The turns before the first answer: a user turn, or a system and a user turn.
        first = next(k for k, m in enumerate(row["messages"]) if m["role"] == "assistant")
        turns = [{"role": m["role"], "content": m["content"]} for m in row["messages"][:first]]
        text = "\n".join(m["content"] for m in turns)
        if row["source"] in args.exclude_sources or not turns or not MIN_CHARS <= len(text) <= MAX_CHARS:
            continue
        if word_runs(text) & held_out:
            overlapping += 1
            continue
        out.append(ReplayPrompt(id=i, source=row["source"], messages=turns))
        if len(out) == args.count:
            break
    args.out.write_text("".join(p.model_dump_json() + "\n" for p in out))
    sources = sorted({p.source for p in out})
    print(f"{len(out)} prompts, {overlapping} dropped for overlap with the evals: "
          + ", ".join(f"{sum(p.source == s for p in out)} {s}" for s in sources))


def answer(args: argparse.Namespace) -> None:
    items = [ReplayPrompt.model_validate_json(line) for line in args.prompts.read_text().splitlines()]
    stored = {ReplayRow.model_validate_json(line).task for line in args.out.read_text().splitlines()} \
        if args.out.exists() else set()
    todo = [p for p in items if f"replay.{p.id}" not in stored]
    print(f"{len(todo)} prompts to answer, {len(stored)} stored before", flush=True)
    random.Random(0).shuffle(todo)
    max_tokens = MAX_TOKENS_THINKING if args.thinking else MAX_TOKENS
    lock = threading.Lock()

    def one(p: ReplayPrompt) -> bool:
        prompt = p.messages
        if args.thinking and prompt[0]["role"] != "system":
            prompt = [{"role": "system", "content": SYSTEM}, *prompt]
        reply = chat(os.environ["VLLM_SERVER_URL"], args.model, prompt, request_seed(0, f"replay/{p.id}"), max_tokens,
                     thinking=args.thinking)
        if reply.finish_reason != "stop":
            return False
        row = ReplayRow(messages=answered(prompt, reply.reply, reply.reasoning), task=f"replay.{p.id}",
                        source=p.source, completion_tokens=reply.tokens)
        with lock, args.out.open("a") as fh:
            fh.write(row.model_dump_json() + "\n")
        return True

    with ThreadPoolExecutor(args.workers) as pool:
        complete = sum(pool.map(one, todo))
    print(f"{complete} of {len(todo)} prompts answered to the end")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--dataset", required=True)
    p.add_argument("--config")
    p.add_argument("--exclude-sources", type=lambda s: set(s.split(",")), default=set())
    p.add_argument("--against", type=Path, nargs="+", required=True, help="lm-evaluation-harness sample files")
    p.add_argument("--count", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("answer")
    a.add_argument("--model", required=True)
    a.add_argument("--prompts", type=Path, required=True)
    a.add_argument("--workers", type=int, default=32)
    a.add_argument("--thinking", action="store_true")
    for x in (p, a):
        x.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"prompts": prompts, "answer": answer}[args.command](args)


if __name__ == "__main__":
    main()
