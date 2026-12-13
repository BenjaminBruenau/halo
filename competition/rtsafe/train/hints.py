"""Hints for real-code tasks that the model we train does not solve alone. Every task comes with a fix that passed its
tests and probes, so a model that sees the fix can say in words where to look and why. The task with that hint goes
back to the model we train, which works the answer out itself:

    python -m competition.rtsafe.train.hints --tasks <tasks.jsonl> --benchmark <folder with tasks/<id>/>... \\
        --model <served name> --out <hinted tasks.jsonl>
    python -m competition.rtsafe.eval.repo_files_ask --tasks <hinted tasks.jsonl> --format edits --thinking ...

Its verified answers become training rows through edit_rows.py, which takes the task file without the hints: the row
holds the plain task, so the model learns to get there without help, in its own words. An answer that talks about the
hint is left out there.

A hint that quotes a line the fix adds, or any code block, is asked for again, at most ATTEMPTS times. endpoint.py names
the options for a paid endpoint. Each task is written as its hint arrives, and tasks stored in --out are skipped.
"""

import argparse
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from competition.rtsafe.eval.endpoint import Endpoint, add_endpoint_options, endpoint
from competition.rtsafe.eval.repo_files_eval import build_messages
from competition.rtsafe.eval.repo_tasks import RepoTask, load_exported

HEADING = "# Notes from a first look"
MENTIONS_HINT = re.compile(r"first look|\b(the|these|those|this|your) (notes?|hints?)\b|\bnotes? (say|mention|suggest|point)",
                           re.I)
ATTEMPTS = 3
MIN_QUOTE_CHARS = 12  # shorter added lines, such as a lone brace or "return;", say nothing about the fix
SYSTEM = """You help an engineer who is stuck on a task in a C++ repository. You see the task, the files and a change
that solves it. The engineer sees only the task and the files. Write what a colleague would say after a first look: in
three to five sentences, which behavior is wrong or missing, which function and which step of it to look at and what
that step has to do to be right. If the change writes a whole function, name the steps it needs, in order. Explain in
words. Do not quote lines of the change, do not show code blocks and do not mention that you have seen a change."""


def added_lines(reference: str) -> list[str]:
    lines = (line[1:].strip() for line in reference.splitlines() if line.startswith("+") and not line.startswith("+++"))
    return [line for line in lines if len(line) >= MIN_QUOTE_CHARS and not line.startswith("//")]


def gives_fix_away(hint: str, reference: str) -> bool:
    return "```" in hint or any(line.rstrip(";{ ") in hint for line in added_lines(reference))


def write_hint(task: RepoTask, reference: str, model: Endpoint, max_tokens: int) -> str | None:
    question = build_messages(task, "C0", "edits")[1]["content"]
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{question}\n\nA change that solves it:\n\n```diff\n{reference}\n```"}]
    for attempt in range(ATTEMPTS):
        answer = model.ask(messages, attempt, f"hint/{task.id}", max_tokens)
        if answer.finish_reason == "stop" and answer.reply.strip() and not gives_fix_away(answer.reply, reference):
            return answer.reply.strip()
    return None


def reference_of(task: RepoTask, benchmarks: list[Path]) -> str:
    folder = next(b / "tasks" / task.id for b in benchmarks if (b / "tasks" / task.id).is_dir())
    return (folder / "reference.diff").read_text()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True, help="tasks exported by repo_tasks, JSON lines")
    parser.add_argument("--benchmark", type=Path, nargs="+", required=True, help="folders that hold tasks/<id>/")
    parser.add_argument("--out", type=Path, required=True)
    add_endpoint_options(parser)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    model = endpoint(parser, args)
    stored = {t.id for t in load_exported(args.out)} if args.out.exists() else set()
    todo = [t for t in load_exported(args.tasks) if t.id not in stored]
    lock = threading.Lock()

    def one(task: RepoTask) -> bool:
        hint = write_hint(task, reference_of(task, args.benchmark), model, args.max_tokens)
        if hint is None:
            return False
        hinted = task.model_copy(update={"issue": f"{task.issue.strip()}\n\n{HEADING}\n\n{hint}\n"})
        with lock, args.out.open("a") as f:
            f.write(hinted.model_dump_json() + "\n")
        return True

    with ThreadPoolExecutor(args.workers) as pool:
        written = sum(pool.map(one, todo))
    print(f"{written} hints for {len(todo)} tasks, {len(stored)} stored before. The others gave the fix away or were cut")


if __name__ == "__main__":
    main()
