"""SFT rows from verified answers to real-code tasks and to the kernel tasks of kernel_bugs.py.

The answers were asked in formats drawn per task (repo_files_ask.py --format drawn). Each goes into its row word for
word, with the prompt it was asked with, so the model learns from its own words.

An answer counts if it passes F and R+ and states each change once, which means that every SEARCH text occurs in the
file as given. A reply that edits the same lines again after second thoughts is left out even if it passes, because
such replies are how most failed answers look. So is a reply that talks about the hint it was given (hints.py), because
the row shows the task without it. Per task, a few distinct answers are drawn, counted apart for answers given with
thinking (their rows hold the reasoning too, see chat_rows.py) and without. They are drawn at random: the shortest ones
would teach the model to think less than it does. A row longer than --max-row-chars loses files the answer does not
edit, because training rows are shorter than served prompts.

    python -m competition.rtsafe.train.edit_rows --out rows.jsonl [--per-task 2] [--exclude-rules logical,...] \\
        [--repos ruckig,q] --set <tasks.jsonl> <answers dir>... [--set ...]

--repos keeps the tasks of the named repositories, so held-out repositories never reach a training set.
--exclude-rules drops the tasks whose id ends in one of the mutation rules held out for the eval.
"""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from competition.rtsafe.eval.answer_formats import drawn_prompt, stated_edits
from competition.rtsafe.eval.repo_files_eval import Answer, resolve_path
from competition.rtsafe.eval.repo_tasks import RepoTask, load_exported
from competition.rtsafe.train.chat_rows import TrainingRow, answered
from competition.rtsafe.train.hints import MENTIONS_HINT


class EditRow(TrainingRow):
    repo: str
    source_run: str  # the answers folder the reply comes from
    style: str
    completion_tokens: int


def states_each_change_once(task: RepoTask, answer: Answer) -> bool:
    paths = [(resolve_path(e.path, task.files), e.search) for e in stated_edits(task, answer)]
    return all(path is None or task.files[path].count(search) == 1 for path, search in paths)


def trimmed(task: RepoTask, edited: list[str], max_chars: int) -> RepoTask | None:
    """task with the edited files and as many others, in an order seeded by its id, as fit max_chars with the issue.
    None if the edited files alone do not fit."""
    room = max_chars - len(task.issue) - sum(len(task.files[p]) for p in edited)
    if room < 0:
        return None
    others = sorted(set(task.files) - set(edited))
    keep = set(edited)
    for path in random.Random(task.id).sample(others, len(others)):
        if len(task.files[path]) <= room:
            room -= len(task.files[path])
            keep.add(path)
    return task.model_copy(update={"files": {p: text for p, text in task.files.items() if p in keep}})


def rows_for(task: RepoTask, answers: list[tuple[str, Answer]], per_task: int, max_chars: int) -> list[EditRow]:
    """The rows of one task from answers of one mode, with or without thinking."""
    out, seen = [], set()
    answers = sorted(answers, key=lambda ra: (ra[0], ra[1].seed))
    for run, a in random.Random(task.id).sample(answers, len(answers)):
        solved = a.verdict is not None and a.verdict.F == 1 and a.verdict.Rplus == 1
        if len(out) == per_task or not solved or a.diff in seen or not states_each_change_once(task, a):
            continue
        if MENTIONS_HINT.search(a.reasoning + a.reply):
            continue
        shown = trimmed(task, a.changed, max_chars - len(a.reasoning) - len(a.reply))
        if shown is None:
            continue
        seen.add(a.diff)
        style, prompt = drawn_prompt(task, a.seed, shown.files)
        out.append(EditRow(messages=answered(prompt, a.reply, a.reasoning), task=task.id, repo=task.repo,
                           source_run=run, style=style.name, completion_tokens=a.completion_tokens))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", nargs="+", type=Path, action="append", required=True, metavar="PATH",
                        help="an exported task file, then the answer folders of its tasks")
    parser.add_argument("--repos", type=lambda s: set(s.split(",")), required=True)
    parser.add_argument("--exclude-rules", type=lambda s: tuple(f".{r}" for r in s.split(",")), default=())
    parser.add_argument("--per-task", type=int, default=2)
    parser.add_argument("--max-row-chars", type=int, default=45_000, help="about 3.5 characters per token")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows: list[EditRow] = []
    tasks_seen: Counter[str] = Counter()
    for task_file, *folders in args.set:
        answers: dict[str, list[tuple[str, Answer]]] = defaultdict(list)
        for folder in folders:
            for path in sorted(folder.glob("*/*/seed_*.json")):
                answer = Answer.model_validate_json(path.read_text())
                if answer.format != "drawn":
                    raise ValueError(f"{path} was asked in the {answer.format} format, not in a drawn one")
                answers[answer.task].append((str(folder), answer))
        for task in load_exported(task_file):
            if task.repo in args.repos and not task.id.endswith(args.exclude_rules) and answers[task.id]:
                tasks_seen[task.repo] += 1
                for thinking in (False, True):
                    of_mode = [(run, a) for run, a in answers[task.id] if bool(a.reasoning) == thinking]
                    rows += rows_for(task, of_mode, args.per_task, args.max_row_chars)
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    for repo, n in sorted(tasks_seen.items()):
        mine = [r for r in rows if r.repo == repo]
        thinking = sum(r.messages[-1].reasoning_content is not None for r in mine)
        print(f"{repo}: {len(mine)} rows ({thinking} with thinking) from {len({r.task for r in mine})} of {n} answered "
              "tasks")


if __name__ == "__main__":
    main()
