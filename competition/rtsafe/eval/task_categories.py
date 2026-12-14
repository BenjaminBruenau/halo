"""Three labels for every real-code task, by fixed rules, so results can be read per label and new tasks get theirs the
same way. They go into the task's task.json.

kind (set by the miners): bugfix, partial (an emptied function), feature, remediate (a heap allocation) or harden (a
lock, a wait or output).

ambiguity: what the task's text leaves open. A text can name the place to change (a function or one of the files), and
it can say what is right (the failed check with its values, what the guard counted, the declarations of a feature, a
description of the function). low: both. medium: one of them. high: neither, such as a bug report that only lists the
failing tests.

difficulty: how often reference models solve the task on their first answer. easy: at least half of their answers.
medium: fewer. hard: none. Choose reference models that the benchmark does not compare. A label from a model's own
answers would make its later gains on hard tasks and its losses on easy ones look bigger than they are.

    python3 -m competition.rtsafe.eval.task_categories --benchmark <folder with tasks/> --tasks <tasks.jsonl> \\
        --answers <scored answer folder of a reference model>...
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from competition.rtsafe.eval.repo_files_eval import Answer
from competition.rtsafe.eval.repo_tasks import load_exported

Level = Literal["low", "medium", "high"]
Difficulty = Literal["easy", "medium", "hard"]
COMMENT = re.compile(r"^\s*(//|/?\*)")
MIN_COMMENT_WORDS = 5  # shorter ones are headings such as "// Getters"
# A declaration inside a sentence, such as `void reset(int n);`. A mere name, such as `reset()`, is none.
DECLARATION = re.compile(r"`[^`\n]*[\w>][ &*]+\w[\w:]*\([^`\n]*\)[^`\n]*`")


def is_described(function: str, files: dict[str, str]) -> bool:
    """Whether a comment stands directly above a declaration of the function in one of the files."""
    name = re.escape(re.sub(r"<.*?>", "", function).rsplit("::", 1)[-1])
    # Only type names and the like stand before the name. A call has a blank, an operator or a bracket there.
    declaration = re.compile(rf"^\s*(?!return\b)[\w:\[<][\w:<>,&*\[\]\s]*?(?<!\w){name}\s*\(")
    for text in files.values():
        lines = text.splitlines()
        for i in (i for i, line in enumerate(lines) if declaration.match(line)):
            while i > 0 and not COMMENT.match(lines[i - 1]) and not re.search(r"^\s*$|[;{}]\s*$", lines[i - 1]):
                i -= 1  # such as template <class Scalar>
            first = i
            while first > 0 and COMMENT.match(lines[first - 1]):
                first -= 1
            if len(re.findall(r"[A-Za-z]{2,}", " ".join(lines[first:i]))) >= MIN_COMMENT_WORDS:
                return True
    return False


def ambiguity(kind: str, issue: str, files: Iterable[str], described: bool = False) -> Level:
    """files: paths of the files to change. described: whether a comment describes the emptied function (partial)."""
    names_place = kind == "partial" or any(path in issue for path in files)
    if kind == "partial":
        says_what = described
    elif kind in ("remediate", "harden"):
        says_what = True
    else:
        says_what = "```" in issue or kind == "feature" and DECLARATION.search(issue) is not None
    return ("high", "medium", "low")[names_place + says_what]


def difficulty(solved: list[bool]) -> Difficulty:
    share = sum(solved) / len(solved)
    return "easy" if share >= 0.5 else "medium" if share > 0 else "hard"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, required=True, help="a folder with tasks/<id>/task.json")
    parser.add_argument("--tasks", type=Path, required=True, help="the same tasks exported by repo_tasks, JSON lines")
    parser.add_argument("--answers", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    solved: dict[str, list[bool]] = defaultdict(list)
    for path in sorted(p for folder in args.answers for p in folder.glob("*/*/seed_*.json")):
        answer = Answer.model_validate_json(path.read_text())
        if answer.diff and answer.verdict is None:
            raise ValueError(f"{path} is not scored yet")
        solved[answer.task].append(answer.verdict is not None and answer.verdict.F == 1 and answer.verdict.Rplus == 1)
    table: Counter[tuple[str, Level, Difficulty | None]] = Counter()
    for task in load_exported(args.tasks):
        path = args.benchmark / "tasks" / task.id / "task.json"
        meta = json.loads(path.read_text())
        described = meta["kind"] == "partial" and is_described(meta["function"], task.files)
        meta["ambiguity"] = ambiguity(meta["kind"], task.issue, task.files, described)
        meta["difficulty"] = difficulty(solved[task.id]) if solved[task.id] else None
        path.write_text(json.dumps(meta, indent=2) + "\n")
        table[meta["kind"], meta["ambiguity"], meta["difficulty"]] += 1
    print("| Kind | Ambiguity | Difficulty | Tasks |\n|---|---|---|---|")
    for (kind, level, hard), n in sorted(table.items(), key=str):
        print(f"| {kind} | {level} | {hard or 'not measured'} | {n} |")


if __name__ == "__main__":
    main()
