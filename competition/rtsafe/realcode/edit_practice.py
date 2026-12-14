"""Short practice in exact edits: the user names the old and the new lines, the agent looks at the file and replaces them.
An edit tool needs the text exactly as it stands in the file, and Gemma 4 often takes the tab behind the line number of a
listing for a part of the line, so its edits fail in code that is indented with tabs. The changes come from the reference
patches of training tasks, and part of the files that use spaces are turned into files with tabs.

    python -m competition.rtsafe.realcode.edit_practice make --tasks <dir>... --out <questions.jsonl> [--per-file 3]
    python -m competition.rtsafe.realcode.edit_practice ask --questions <questions.jsonl> --answers <answers.jsonl> \\
        --model <served name> --thinking --seeds 0,1
    python -m competition.rtsafe.realcode.edit_practice rows --questions ... --answers ... --out <rows.jsonl>

make needs Docker for the files of the images. ask works on one file in a temporary folder and runs nothing. An answer
is right if its first edit leaves the file exactly as it should be, apart from empty lines. An edit that only starts all
its lines with the same white space too much or too little is put right by rule (agent.in_place). Right ones and ones
put right become rows, with --as-written only the right ones.
"""

import argparse
import difflib
import json
import random
import re
import tempfile
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

from competition.rtsafe.eval.endpoint import Endpoint, add_endpoint_options, endpoint
from competition.rtsafe.eval.repo_tasks import apply_patch, read_files
from competition.rtsafe.realcode.agent import ROLES, SYSTEM_TESTS, Workspace, clipped, in_place
from competition.rtsafe.realcode.agent_tools import draw_tools
from competition.rtsafe.train.chat_rows import THINKING_SWITCH, Function, Message, ToolCall, TrainingRow
from competition.rtsafe.train.session_rows import own_reasoning

MOST_LINES = 14  # of the old and of the new text
MOST_REPLIES = 5
REPLACE = (
    "In `{path}` replace\n\n```cpp\n{old}\n```\n\nwith\n\n```cpp\n{new}\n```",
    "Please change `{path}`. These lines\n\n```cpp\n{old}\n```\n\nshould become\n\n```cpp\n{new}\n```\n\nNothing else changes.",
    "`{path}` still has this:\n\n```cpp\n{old}\n```\n\nMake it\n\n```cpp\n{new}\n```\n\nand keep the indentation of the file.",
)
LAST = "\n\nEverything else is changed already, only this edit is missing."  # the folder holds nothing but the file


class Practice(BaseModel):
    id: str
    repo: str
    path: str
    prompt: str
    text: str
    expected: str
    tabs: bool


class Attempt(BaseModel):
    id: str
    seed: int
    model: str
    tools: str
    messages: list[dict]
    right: bool  # as the model wrote it
    put_right: bool


def with_tabs(text: str) -> str:
    """text with tabs where it was indented with spaces."""
    widths = [len(m[0]) for m in re.finditer(r"(?m)^ +(?=\S)", text)]
    unit = next((u for u in (4, 2, 3) if widths and sum(w % u == 0 for w in widths) > 0.9 * len(widths)), 4)
    return re.sub(r"(?m)^ +(?=\S)", lambda m: "\t" * (len(m[0]) // unit) + " " * (len(m[0]) % unit), text)


def as_quoted(lines: list[str]) -> str:
    """Lines as a user writes them into a message: four spaces per tab, and the first line starts at the margin."""
    lines = [line.expandtabs(4).rstrip() for line in lines]
    margin = min(len(line) - len(line.lstrip()) for line in lines if line)
    return "\n".join(line[margin:] for line in lines)


def code_lines(text: str) -> list[str]:
    return [line.rstrip() for line in text.splitlines() if line.strip()]


class Change(NamedTuple):
    old: list[str]
    new: list[str]
    before: str  # the finished file with only this place as it was


def changes(old: str, new: str) -> list[Change]:
    """The places where new replaces lines, each in a file that holds all other changes already. Places where lines only
    go are left out: a careful agent first asks whether something still needs them."""
    a, b = old.splitlines(), new.splitlines()
    found = []
    for tag, i, j, k, n in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        lines = [*b[:k], *a[i:j], *b[n:]]
        stripped, wanted = [x.strip() for x in lines], [x.strip() for x in a[i:j]]
        if (tag == "replace" and j - i <= MOST_LINES and n - k <= MOST_LINES
                and all(any(re.search(r"\w", x) for x in text) for text in (a[i:j], b[k:n]))
                and sum(stripped[s:s + j - i] == wanted for s in range(len(lines) - (j - i) + 1)) == 1):
            found.append(Change(a[i:j], b[k:n], "\n".join(lines) + "\n"))
    return found


def make(args: argparse.Namespace) -> None:
    left_out = set(args.leave_out.read_text().split()) if args.leave_out else set()
    by_file: dict[tuple[str, str], list[Practice]] = defaultdict(list)
    images: dict[tuple[str, str], str] = {}
    for folder in sorted(f for d in args.tasks for f in d.iterdir()):
        meta = json.loads((folder / "task.json").read_text())
        if meta.get("parts") or folder.name in left_out:
            continue
        for path in meta["files"]:
            if (meta["image"], path) not in images:
                images[meta["image"], path] = read_files(meta["image"], meta["repo"], [path])[path]
        files = {path: images[meta["image"], path] for path in meta["files"]}
        start = apply_patch(files, folder / "base.diff") if (folder / "base.diff").read_text() else files
        end = apply_patch(start, folder / "reference.diff")
        for path in files:
            for k, change in enumerate(changes(start[path], end[path])):
                rng = random.Random(f"{folder.name}/{path}/{k}")
                tabs = "\n\t" in start[path]
                turned = not tabs and rng.random() < args.turn
                text, expected = (with_tabs(t) if turned else t for t in (change.before, end[path]))
                by_file[meta["repo"], path].append(Practice(
                    id=f"{folder.name}.edit.{Path(path).stem}{k}", repo=meta["repo"], path=path, text=text,
                    prompt=rng.choice(REPLACE).format(path=path, old=as_quoted(change.old), new=as_quoted(change.new)) + LAST,
                    expected=expected, tabs=tabs or turned))
    chosen = [q for name in sorted(by_file) for q in random.Random(str(name)).sample(
        by_file[name], min(args.per_file, len(by_file[name])))]
    args.out.write_text("".join(q.model_dump_json() + "\n" for q in chosen))
    print(f"{len(chosen)} questions, {sum(q.tabs for q in chosen)} with tabs, {dict(Counter(q.repo for q in chosen))}")


def attempt(question: Practice, model: Endpoint, seed: int, max_tokens: int) -> Attempt:
    rng = random.Random(f"{question.id}/{seed}")
    names = draw_tools(rng)
    end = "" if names.finish else "When the work is done and the check is clean, reply without a tool call."
    system = SYSTEM_TESTS.format(role=rng.choice(ROLES[1:]), repo=question.repo, check=names.check, end=end,
                                 talk="").replace("  ", " ").strip()
    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": question.prompt}]
    tools, right, put_right = names.declarations(False), False, False
    with tempfile.TemporaryDirectory(prefix="rtsafe-edit-") as tmp:
        file = Path(tmp) / question.path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(question.text)
        files = Workspace(Path(tmp))
        for step in range(MOST_REPLIES):
            reply = model.respond(messages, seed, f"practice/{question.id}/{step}", max_tokens, tools).choices[0]
            messages.append({"content": "", **reply.message.model_dump(mode="json", exclude_none=True)})
            calls = reply.message.tool_calls or []
            if len(calls) != 1 or (job := names.jobs.get(calls[0].function.name)) not in ("search", "view", "edit"):
                break
            try:
                written = calls[0].function.arguments
                given = json.loads(written)
                if job == "edit":
                    files.edit(given[names.path], *(given[k] for k in names.old_new))
                    right = code_lines(file.read_text()) == code_lines(question.expected)
                    if not right:
                        file.write_text(question.text)
                        given = json.loads(fixed := in_place(written, names, files))
                        files.edit(given[names.path], *(given[k] for k in names.old_new))
                        put_right = code_lines(file.read_text()) == code_lines(question.expected)
                        messages[-1]["tool_calls"][0]["function"]["arguments"] = fixed if put_right else written
                    break
                result = files.search(given[names.pattern], given.get(names.path) or ".") if job == "search" else \
                    files.view(given[names.path], *(int(given.get(k) or 0) or d for k, d in zip(names.lines, (1, None),
                                                                                                strict=True)))
            except (KeyError, TypeError, ValueError):  # arguments a model left out or wrote wrongly
                break
            messages.append({"role": "tool", "tool_call_id": calls[0].id, "content": clipped(result)})
    return Attempt(id=question.id, seed=seed, model=model.model, tools=json.dumps(tools), messages=messages, right=right,
                   put_right=put_right)


def ask(args: argparse.Namespace, model: Endpoint) -> None:
    done = {(a.id, a.seed) for a in read(args.answers, Attempt)} if args.answers.exists() else set()
    todo = [(q, int(s)) for s in args.seeds.split(",") for q in read(args.questions, Practice) if (q.id, int(s)) not in done]
    lock, counts = threading.Lock(), Counter()

    def one(question: Practice, seed: int) -> None:
        a = attempt(question, model, seed, args.max_tokens)
        with lock, args.answers.open("a") as f:
            f.write(a.model_dump_json() + "\n")
            counts[question.tabs, "right" if a.right else "put right" if a.put_right else "wrong"] += 1

    with ThreadPoolExecutor(args.workers) as pool:
        for job in as_completed([pool.submit(one, q, s) for q, s in todo]):
            job.result()
    for tabs in (True, False):
        print(f"{'tabs' if tabs else 'spaces'}: { {how: n for (t, how), n in counts.items() if t == tabs} }")


def read[T: BaseModel](path: Path, kind: type[T]) -> list[T]:
    return [kind.model_validate_json(line) for line in path.read_text().splitlines()]


def rows(args: argparse.Namespace) -> None:
    best: dict[str, Attempt] = {}
    for a in read(args.answers, Attempt):
        usable = a.right or (a.put_right and not args.as_written)
        if usable and (a.id not in best or len(a.messages) < len(best[a.id].messages)):
            best[a.id] = a
    out = []
    for a in best.values():
        turns = [Message(role=m["role"], content=m["content"], tool_call_id=m.get("tool_call_id"),
                         reasoning_content=own_reasoning(m) or None if m["role"] == "assistant" else None,
                         tool_calls=[ToolCall(id=c["id"], function=Function(**{k: c["function"][k] for k in (
                             "name", "arguments")})) for c in m.get("tool_calls") or []] or None) for m in a.messages]
        turns[0].content = THINKING_SWITCH + turns[0].content
        row = TrainingRow(messages=turns, tools=a.tools, task=a.id)
        if len(row.model_dump_json()) <= args.max_row_chars:
            out.append(row)
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in out))
    print(f"{len(out)} rows from {len(best)} questions with a right edit, {sum(a.put_right for a in best.values())} of them put right")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m, a, r = (sub.add_parser(name) for name in ("make", "ask", "rows"))
    m.add_argument("--tasks", type=Path, nargs="+", required=True)
    m.add_argument("--leave-out", type=Path, help="ids of tasks that must never become rows, one per line")
    m.add_argument("--per-file", type=int, default=3)
    m.add_argument("--turn", type=float, default=0.6, help="share of the files with spaces that get tabs")
    m.add_argument("--out", type=Path, required=True)
    for p in (a, r):
        p.add_argument("--answers", type=Path, required=True)
    a.add_argument("--questions", type=Path, required=True)
    add_endpoint_options(a)
    a.add_argument("--seeds", default="0")
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--max-tokens", type=int, default=4096)
    r.add_argument("--max-row-chars", type=int, default=40_000)
    r.add_argument("--as-written", action="store_true", help="leave out the answers that were put right by rule")
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "ask":
        ask(args, endpoint(a, args))
    else:
        {"make": make, "rows": rows}[args.command](args)


if __name__ == "__main__":
    main()
