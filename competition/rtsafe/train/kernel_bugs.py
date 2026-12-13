"""Bugfix tasks on verified kernels, as training data for real bugfix tasks: one of realcode/bug_tasks.py's mutation
rules changes a kernel's reference, and the task is kept if the changed code builds and fails the kernel's test. The
model gets the task in the real-code eval's form (an issue with the failed check, the file, SEARCH/REPLACE edits back),
but a kernel is scored in seconds. Every second task also shows the kernel's specification, because a real issue
sometimes says what the code should do and sometimes only what fails.

Training must not teach the rules themselves. So --rules names the ones to use, and the eval reports the tasks of the
other rules apart.

export writes the kernel eval's own tasks (implement, remediate, harden, partial) in the same form, so that they can be
asked in drawn formats and scored the same way. mine and score compile code, score runs model-written code in
verdict.py's sandbox, inside the scorer image:
    python -m competition.rtsafe.train.kernel_bugs mine --kernels <kernel root>... --rules <rule,...> \\
        --malloc-guard /opt/malloc_guard --out <tasks.jsonl> [--per-reference 4] [--seed 0]
    python -m competition.rtsafe.eval.repo_files_ask --tasks <tasks.jsonl> --format edits --conditions C0 ...
    python -m competition.rtsafe.train.kernel_bugs score --kernels <kernel root>... --tasks <tasks.jsonl> \\
        --malloc-guard /opt/malloc_guard --out <answers dir>
"""

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from competition.rtsafe.eval.answer_formats import changed_files
from competition.rtsafe.eval.kernel_eval import load_tasks, task_text
from competition.rtsafe.eval.repo_files_eval import Answer, RepoVerdict
from competition.rtsafe.eval.repo_tasks import RepoTask, load_exported
from competition.rtsafe.injector.build_ladder import REFERENCES
from competition.rtsafe.realcode.bug_tasks import RULES, changes
from competition.rtsafe.scorer.verdict import RuntimeVerdict, score_kernel, score_runtime

FILE = "kernel.hpp"
OVERSAMPLE = 3  # changes tried per task wanted, since some do not build and some pass the test


def kernel_dirs(roots: list[Path]) -> dict[str, Path]:
    return {p.parent.name: p.parent for root in roots for p in sorted(root.glob("*/provenance.json"))
            if json.loads(p.read_text())["accepted"]}


def issue_text(verdict: RuntimeVerdict, spec: str | None) -> str:
    failed = verdict.mismatch or verdict.run_error
    text = (f"# Failing test for `{FILE}`\n\nOn the current code the test fails. Its first failed check:\n\n"
            f"```\n{failed}\n```\n\nFind the bug in the given file and fix it, so that the test passes.")
    return text + (f"\n\nThe code's specification:\n\n{spec.strip()}\n" if spec else "\n")


def mine(args: argparse.Namespace) -> None:
    rules = tuple(args.rules.split(","))
    tried: list[tuple[Path, str, str, str]] = []  # kernel folder, task id, rule, changed code
    for name, folder in kernel_dirs(args.kernels).items():
        for reference in REFERENCES:
            text = (folder / reference).read_text()
            rng = random.Random(f"{args.seed}/{name}/{reference}")
            for rule, start, end, new in changes(text, 0, len(text), rng, OVERSAMPLE * args.per_reference, rules):
                line = text.count("\n", 0, start) + 1
                task_id = f"{name}.{Path(reference).stem}.L{line}.{start}.{rule}"
                tried.append((folder, task_id, rule, text[:start] + new + text[end:]))
    with ThreadPoolExecutor(args.jobs) as pool:
        verdicts = list(pool.map(lambda t: score_runtime(t[0], None, args.malloc_guard, t[3].encode()), tried))
    kept: dict[str, int] = defaultdict(int)
    by_rule: Counter[str] = Counter()
    tasks = []
    for (folder, task_id, rule, changed), verdict in zip(tried, verdicts, strict=True):
        source = ".".join(task_id.split(".")[:2])
        if verdict.build == 0 or verdict.F == 1 or kept[source] == args.per_reference:
            continue
        kept[source] += 1
        by_rule[rule] += 1
        spec = (folder / "spec.md").read_text() if len(tasks) % 2 else None
        tasks.append(RepoTask(id=task_id, repo="realtime_kernels", package=folder.name,
                              issue=issue_text(verdict, spec), files={FILE: changed}, sites=[]))
    args.out.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
    print(f"{len(tried)} changes, {sum(v.build == 0 for v in verdicts)} do not build, "
          f"{sum(v.F for v in verdicts)} pass the test, {len(tasks)} tasks from {len({t.package for t in tasks})} "
          "kernels: " + ", ".join(f"{n} {r}" for r, n in by_rule.most_common()))


def export(args: argparse.Namespace) -> None:
    """The kernel eval's own tasks in the same form: the specification is the issue, the starting file the code."""
    tasks = [RepoTask(id=f"{t.id}.{t.kind}", repo="realtime_kernels", package=t.kernel_dir.name, issue=task_text(t),
                      files={FILE: t.start.read_text()}, sites=[]) for root in args.kernels for t in load_tasks(root)]
    args.out.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
    print(f"{len(tasks)} tasks: " + ", ".join(f"{n} {k}" for k, n in Counter(t.id.rsplit('.', 1)[1]
                                                                             for t in tasks).most_common()))


def score(args: argparse.Namespace) -> None:
    folders = kernel_dirs(args.kernels)
    tasks = {t.id: t for t in load_exported(args.tasks)}
    pending: dict[tuple[str, str], list[Path]] = defaultdict(list)  # the same patch is scored once
    for path in sorted(args.out.glob("*/*/seed_*.json")):
        answer = Answer.model_validate_json(path.read_text())
        if answer.diff and answer.verdict is None:
            pending[(answer.task, answer.diff)].append(path)

    def one(paths: list[Path]) -> None:
        first = Answer.model_validate_json(paths[0].read_text())
        task = tasks[first.task]
        candidate = paths[0].with_suffix(".hpp").resolve()
        candidate.write_text(changed_files(task, first)[FILE])
        v = score_kernel(folders[task.package], candidate, args.malloc_guard)
        verdict = RepoVerdict(applied=1, build=v.build, F=v.F, R=v.R, Rplus=v.Rplus,
                              tests=v.mismatch or v.run_error or v.build_error, logs="")
        for path in paths:
            answer = Answer.model_validate_json(path.read_text())
            path.write_text(answer.model_copy(update={"verdict": verdict}).model_dump_json(indent=1))

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(one, pending.values()))
    by_rule: dict[str, Counter[str]] = defaultdict(Counter)
    for path in args.out.glob("*/*/seed_*.json"):
        answer = Answer.model_validate_json(path.read_text())
        row = by_rule[answer.task.rsplit(".", 1)[1]]
        row["answers"] += 1
        row["no patch"] += not answer.diff
        row["solved"] += bool(answer.verdict and answer.verdict.F and answer.verdict.Rplus)
    print("| Rule | Answers | No patch | F and R+ |\n|---|---|---|---|")
    for rule, row in sorted(by_rule.items()):
        print(f"| {rule} | {row['answers']} | {row['no patch']} | {row['solved']} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--rules", default=",".join(RULES))
    m.add_argument("--per-reference", type=int, default=4, help="tasks kept per reference solution")
    m.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("export")
    s = sub.add_parser("score")
    s.add_argument("--tasks", type=Path, required=True)
    for p in (m, e, s):
        p.add_argument("--kernels", type=Path, nargs="+", required=True)
        p.add_argument("--out", type=Path, required=True)
    for p in (m, s):
        p.add_argument("--malloc-guard", type=Path, required=True)
        p.add_argument("--jobs", type=int, default=(os.cpu_count() or 2) // 2)
    args = parser.parse_args()
    {"mine": mine, "export": export, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
