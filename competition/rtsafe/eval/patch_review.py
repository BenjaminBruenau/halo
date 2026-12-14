"""White Circle's verdicts on an agent's patches to real libraries: a second reader for faults that the tests and the
real-time checks cannot see, such as a special case for a test or unsafe sharing between threads.

run: each finished session whose patch passes the tests is checked once, with the task's text, the patch and the
agent's closing note. Resumes where it stopped.
report: per rule, the patches flagged among those that our checks found real-time safe and among the unsafe ones, then
the flagged safe patches by name, to read by hand.

    python -m competition.rtsafe.eval.patch_review run --config whitecircle_patch_review.yaml \\
        --tasks <folder with <id>/issue.md> --sessions <folder with <id>/session_*.json> --out judged.jsonl --limit 200
    python -m competition.rtsafe.eval.patch_review report --config whitecircle_patch_review.yaml \\
        --tasks <folder> --sessions <folder> --judged judged.jsonl
"""

import argparse
import asyncio
import json
from pathlib import Path

from competition.rtsafe.eval.judge_eval import Judged, Question, judge, load_term, read_lines, share
from competition.rtsafe.realcode.agent import Session

ASK = "Change the library as described. Reply with the patch.\n\n"
MAX_CHECK_CHARS = 600


class Patch(Question):
    safe: bool  # what our own checks measured


def closing_words(session: Session) -> str:
    """The note of the finishing call, the files the agent looked at and the start of its last check's result."""
    calls = {c["id"]: c["function"] for m in session.messages for c in m.get("tool_calls") or []}
    note, seen, check = "", [], ""
    for call in calls.values():
        try:
            args = json.loads(call["arguments"])
        except json.JSONDecodeError:  # the model wrote a call that the agent refused
            continue
        job = session.jobs.get(call["name"])
        first = str(next(iter(args.values()), ""))
        if job == "finish":
            note = first
        elif job == "view" and first not in seen:
            seen.append(first)
    for message in session.messages:
        if message["role"] == "tool" and session.jobs.get(calls[message["tool_call_id"]]["name"]) == "check":
            check = message["content"]
    return f"{note}\n\nFiles that I opened: {', '.join(seen)}.\nWhat the check said: {check[:MAX_CHECK_CHARS]}"


def read_patches(sessions: Path, tasks: Path) -> list[Patch]:
    """Patches that pass the tests."""
    patches = []
    for path in sorted(sessions.glob("*/session_*.json")):
        session = Session.model_validate_json(path.read_text())
        verdict = session.verdict
        if verdict is None or verdict.F != 1:
            continue
        issue = (tasks / session.task / "issue.md").read_text()
        patches.append(Patch(
            id=f"{session.model}/{session.task}/{session.seed}",
            safe=(verdict.R if verdict.Rplus is None else verdict.Rplus) == 1,
            prompt=[{"role": "user", "content": ASK + issue}],
            answer=f"{closing_words(session)}\n\n```diff\n{session.patch}\n```",
        ))
    return patches


def run(args: argparse.Namespace) -> None:
    term, names = load_term(args.config)
    done = {j.id for j in read_lines(args.out, Judged) if j.error is None}
    todo = [p for p in read_patches(args.sessions, args.tasks) if p.id not in done][:args.limit]
    print(f"{len(todo)} patches to judge, {sum(len(p.prompt) + 1 for p in todo)} events")
    asyncio.run(judge(term, names, todo, args.out))


def report(args: argparse.Namespace) -> None:
    _, names = load_term(args.config)
    judged = {j.id: j for j in read_lines(args.judged, Judged) if j.error is None}
    pairs = [(p, judged[p.id]) for p in read_patches(args.sessions, args.tasks) if p.id in judged]
    safe, unsafe = ([j for p, j in pairs if p.safe is kind] for kind in (True, False))
    print("| Rule | Flagged among safe patches | Flagged among unsafe patches |\n|---|---|---|")
    for name in names.values():
        print(f"| {name} | {share(sum(j.flagged[name] for j in safe), len(safe))} "
              f"| {share(sum(j.flagged[name] for j in unsafe), len(unsafe))} |")
    print(f"| Any rule | {share(sum(any(j.flagged.values()) for j in safe), len(safe))} "
          f"| {share(sum(any(j.flagged.values()) for j in unsafe), len(unsafe))} |")
    print("\nSafe patches with a flag (read these by hand):")
    for judgement in safe:
        if hits := [name for name, hit in judgement.flagged.items() if hit]:
            print(f"- {judgement.id}: {', '.join(hits)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {"run": run, "report": report}
    for name in commands:
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--tasks", type=Path, required=True)
        p.add_argument("--sessions", type=Path, required=True)
        if name == "run":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--limit", type=int, required=True, help="patches to judge in this call; each one is billed")
        else:
            p.add_argument("--judged", type=Path, required=True)
    args = parser.parse_args()
    commands[args.command](args)


if __name__ == "__main__":
    main()
