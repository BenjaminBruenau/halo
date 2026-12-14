"""Asks a model questions whose answers were measured, grades every answer by rule and turns right ones into training
rows. The questions come from heap_facts.py (small functions) and cause_reviews.py (code of real libraries). An answer is
right only if it names every place and no other one.

    python -m competition.rtsafe.realcode.graded_answers ask --questions <questions.jsonl> --answers <answers.jsonl> \\
        --model <served name> --thinking --seeds 0,1 [--advice <file>]
    python -m competition.rtsafe.realcode.graded_answers table --questions ... --answers ...
    python -m competition.rtsafe.realcode.graded_answers rows --questions ... --answers ... --out <rows.jsonl>

Every answer is on disk as soon as it arrives, and the same command goes on after a stop. With --advice the model gets a
private note in its instructions. The rows leave it out, and answers that speak of it are no rows, as in
train/session_rows.py.
"""

import argparse
import random
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from competition.rtsafe.eval.endpoint import Endpoint, add_endpoint_options, endpoint
from competition.rtsafe.train.chat_rows import TrainingRow, answered
from competition.rtsafe.train.session_rows import QUOTE_WORDS, SPEAKS_OF_ADVICE, word_runs

SYSTEMS = (
    "You are a C++ engineer who reviews real-time code.",
    "You help a team with a C++ code base.",
    "You are a careful C++ programmer.",
)
ANSWER = re.compile(r"(?ms)^\W*Answer:\W*(.*)\Z")
LETTER = re.compile(r"\b([A-E])\b")
PLACE = re.compile(r"([\w./-]+\.\w+):(\d+)")


class Question(BaseModel):
    id: str
    prompt: str
    kind: Literal["letters", "lines"]
    truth: list[list[str]]  # one entry per right item, each with every way to name it
    about: list[str]  # what the question was made from, for the tables


class Answer(BaseModel):
    id: str
    seed: int
    model: str
    reply: str
    reasoning: str
    finish_reason: str
    right: bool


def named(question: Question, reply: str) -> set[str] | None:
    """What the answer names. None: it does not end as it was asked to."""
    end = ANSWER.search(reply)
    if not end:
        return None
    if question.kind == "letters":
        return set(LETTER.findall(end[1].splitlines()[0] if end[1].strip() else ""))
    return {f"{path}:{line}" for path, line in PLACE.findall(end[1])}


def found(question: Question, given: set[str]) -> int:
    return sum(bool(given & set(ways)) for ways in question.truth)


def is_right(question: Question, reply: str) -> bool:
    given = named(question, reply)
    return given is not None and found(question, given) == len(question.truth) and given <= set(sum(question.truth, []))


def system_for(question: Question) -> str:
    return random.Random(question.id).choice(SYSTEMS)


def ask(args: argparse.Namespace, model: Endpoint) -> None:
    advice = f"\n\n{args.advice.read_text().strip()}" if args.advice else ""
    done = {(a.id, a.seed) for a in read_answers([args.answers])} if args.answers.exists() else set()
    todo = [(q, int(s)) for s in args.seeds.split(",") for q in read_questions([args.questions])
            if (q.id, int(s)) not in done]
    args.answers.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(question: Question, seed: int) -> bool:
        messages = [{"role": "system", "content": system_for(question) + advice},
                    {"role": "user", "content": question.prompt}]
        c = model.ask(messages, seed, f"question/{question.id}", args.max_tokens)
        answer = Answer(id=question.id, seed=seed, model=args.model, reply=c.reply, reasoning=c.reasoning,
                        finish_reason=c.finish_reason, right=is_right(question, c.reply))
        with lock, args.answers.open("a") as f:
            f.write(answer.model_dump_json() + "\n")
        return answer.right

    right = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for k, job in enumerate(as_completed([pool.submit(one, q, s) for q, s in todo]), 1):
            right += job.result()
            if k % 100 == 0 or k == len(todo):
                print(f"{k} of {len(todo)} answers, {right} right", flush=True)


def read_questions(paths: list[Path]) -> list[Question]:
    return [Question.model_validate_json(line) for p in paths for line in p.read_text().splitlines()]


def read_answers(paths: list[Path]) -> list[Answer]:
    return [Answer.model_validate_json(line) for p in paths for line in p.read_text().splitlines()]


def table(args: argparse.Namespace) -> None:
    """Right answers, items found and items named wrongly, for all questions and by the number of right items."""
    questions = {q.id: q for q in read_questions(args.questions)}
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for a in read_answers(args.answers):
        if a.id not in questions:
            continue
        q = questions[a.id]
        given = named(q, a.reply)
        for group in ("all", "nothing to find" if not q.truth else "something to find"):
            counts[group] += Counter(
                answers=1, right=is_right(q, a.reply), unfinished=given is None, items=len(q.truth),
                found=found(q, given or set()), wrong=len((given or set()) - set(sum(q.truth, []))))
    print("| Questions with | Answers | Right | Without an answer | Items | Found | Named wrongly |\n|---|---|---|---|---|---|---|")
    for group, c in counts.items():
        print(f"| {group} | {c['answers']} | {c['right']} ({100 * c['right'] / c['answers']:.0f}%) | {c['unfinished']} | "
              f"{c['items']} | {c['found']} ({100 * c['found'] / max(1, c['items']):.0f}%) | {c['wrong']} |")


def rows(args: argparse.Namespace) -> None:
    questions = {q.id: q for q in read_questions(args.questions)}
    runs = word_runs(args.advice.read_text()) if args.advice else set()
    by_question: dict[str, list[Answer]] = defaultdict(list)
    spoke = 0
    for a in read_answers(args.answers):
        if a.id not in questions or not is_right(questions[a.id], a.reply) or a.finish_reason != "stop" or not a.reasoning.strip():
            continue
        text = f"{a.reasoning}\n{a.reply}"
        if args.advice and (SPEAKS_OF_ADVICE.search(text) or word_runs(text) & runs):
            spoke += 1
            continue
        by_question[a.id].append(a)
    out = []
    for name, answers in by_question.items():
        q = questions[name]
        prompt = [{"role": "system", "content": system_for(q)}, {"role": "user", "content": q.prompt}]
        # The shortest right answers: they get to the point.
        for a in sorted(answers, key=lambda a: len(a.reasoning))[:args.per_question]:
            out.append(TrainingRow(task=name, messages=answered(prompt, a.reply, a.reasoning)))
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in out))
    print(f"{len(out)} rows from {len(by_question)} of {len(questions)} questions, {spoke} answers spoke of the advice "
          f"({QUOTE_WORDS} words in a row or its name)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a, t, r = (sub.add_parser(name) for name in ("ask", "table", "rows"))
    a.add_argument("--questions", type=Path, required=True)
    a.add_argument("--answers", type=Path, required=True)
    add_endpoint_options(a)
    a.add_argument("--seeds", default="0")
    a.add_argument("--workers", type=int, default=16)
    a.add_argument("--max-tokens", type=int, default=12288)
    for p in (t, r):
        p.add_argument("--questions", type=Path, required=True, nargs="+")
        p.add_argument("--answers", type=Path, required=True, nargs="+")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--per-question", type=int, default=1)
    for p in (a, r):
        p.add_argument("--advice", type=Path)
    args = parser.parse_args()
    if args.command == "ask":
        ask(args, endpoint(a, args))
    else:
        {"table": table, "rows": rows}[args.command](args)


if __name__ == "__main__":
    main()
