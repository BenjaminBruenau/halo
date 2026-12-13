"""Bugfix tasks on real code from fixed mutation rules, with no model involved: one rule changes a function that runs in
every cycle of a real-time loop (the functions partial_tasks.py finds, screened the same way), the changed code is the
start state (base.diff) and the original code the reference (reference.diff). The rules prefer changes a reader does not
spot at a glance (swapped arguments, min and max swapped, a dropped update of a member, a wrong variable, a literal off
by one) over operator flips. The model gets the changed file and the other files with real-time functions the same
tests run, so finding the bug is part of the task.

validate.sh keeps a task (kind bugfix, origin mutation) only if its start state builds and fails a test and the
reference passes F, R and R+. finish then writes issue.md from the failing tests' output alone: the test names and their
assertion messages, never the function or the line.

From the repository root, on the host (it reads files from the target's image with Docker):
    python3 -m competition.rtsafe.realcode.bug_tasks mine --target <target folder> --coverage <coverage.jsonl> \
        --census <census.log> --out <dir> [--per-function 2] [--seed 0]
    bash competition/rtsafe/realcode/validate.sh <log dir> <dir>/tasks/*
    python3 -m competition.rtsafe.realcode.bug_tasks finish --logs <log dir> <dir>/tasks/*
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

from competition.rtsafe.eval.repo_tasks import file_patch, read_files
from competition.rtsafe.realcode.partial_tasks import (
    HERE,
    Candidate,
    Run,
    body_span,
    candidates,
    census_reports,
    declaring_header,
    masked,
    offset,
    probe_commands,
    screen,
)
from competition.rtsafe.realcode.test_failures import what_fails

IDENTIFIER = r"[A-Za-z_]\w*(?:(?:\.|->|::)[A-Za-z_]\w*)*"
# Each rule: a pattern over the comment- and literal-blanked body and the replacement of its match. Weights favour the
# changes that look like ordinary code.
RULES: dict[str, tuple[re.Pattern, object, int]] = {
    "swap_arguments": (
        re.compile(rf"(?<=[\w>]\()\s*({IDENTIFIER})\s*,\s*({IDENTIFIER})\s*(?=\))"),
        lambda m: f"{m.group(2)}, {m.group(1)}" if m.group(1) != m.group(2) else None,
        4,
    ),
    "min_max": (
        re.compile(r"\b(std::)?(min|max|fmin|fmax)(?=\s*[(<])"),
        lambda m: (m.group(1) or "") + {"min": "max", "max": "min", "fmin": "fmax", "fmax": "fmin"}[m.group(2)],
        4,
    ),
    "drop_member_update": (
        re.compile(r"(?m)^[ \t]*(?:this->)?[A-Za-z_]\w*_\s*(?:[-+*/]?=)(?!=)[^;{}]*;[ \t]*\n"),
        lambda m: "",
        4,
    ),
    "drop_sign": (re.compile(r"(?<=[(=,]\s)-(?=[A-Za-z_(])|(?<=[(=,])-(?=[A-Za-z_(])"), lambda m: "", 3),
    "swap_operands": (
        re.compile(rf"(?<![\w.>])({IDENTIFIER}) ([-/]) ({IDENTIFIER})(?![\w(\[])"),
        lambda m: f"{m.group(3)} {m.group(2)} {m.group(1)}" if m.group(1) != m.group(3) else None,
        3,
    ),
    "drop_abs": (
        re.compile(r"\b(?:std::)?f?abs\(([^()]*)\)"),
        lambda m: f"({m.group(1)})",
        3,
    ),
    "literal_off_by_one": (
        re.compile(r"(?<![\w.])([0-9]+)(?![\w.])"),
        lambda m: str(int(m.group(1)) + 1) if int(m.group(1)) < 64 else None,
        3,
    ),
    "compound_assignment": (
        re.compile(r"(?<=\s)(\+=|-=|\*=|/=)(?=\s)"),
        lambda m: {"+=": "-=", "-=": "+=", "*=": "/=", "/=": "*="}[m.group(1)],
        2,
    ),
    "boundary": (
        re.compile(r"(?<=\s)(<=|>=|<|>)(?=\s)"),
        lambda m: {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}[m.group(1)],
        1,
    ),
    "logical": (re.compile(r"(?<=\s)(&&|\|\|)(?=\s)"), lambda m: {"&&": "||", "||": "&&"}[m.group(1)], 1),
}
TASK_RULES = tuple(RULES)  # what the tasks are made with
# Plain to see for a reader, so no tasks, but good for measuring tests (feature_checks.py): each changes the result.
RULES |= {
    "other_sign": (re.compile(r"(?<=[\w)\]] )[+-](?= [\w(])"), lambda m: {"+": "-", "-": "+"}[m.group(0)], 4),
    "other_factor": (re.compile(r"(?<=[\w)\]] )[*/](?= [\w(])"), lambda m: {"*": "/", "/": "*"}[m.group(0)], 4),
    "other_number": (re.compile(r"(?<![\w.])([0-9]+)(?=\.[0-9]*f?(?![\w.]))"), lambda m: str(int(m.group(1)) + 1), 3),
}
# A math-heavy function often offers literals alone, so their share of a target's tasks is capped.
# The given files stay within this many tokens (about 4 characters each), so a 49,152-token context holds them, the
# issue and an 8,192-token answer.
MAX_PROMPT_TOKENS = 24_000
MAX_FILES = 6
CHARS_PER_TOKEN = 4
LITERAL_SHARE = 1 / 3
REALTIME_RULE = "On its normal path it must not allocate or free heap memory, lock a mutex, wait, sleep or do I/O, logging included."


class Mutant(BaseModel):
    id: str
    rule: str
    function: str
    file: str
    line: int  # the changed line in the original file
    original: str
    replacement: str


class Copy(NamedTuple):
    mutant: Mutant
    candidate: Candidate
    original: str  # the file before the change
    changed: str
    files: list[str]  # what the prompt shows


def changes(text: str, start: int, end: int, rng: random.Random, count: int,
            rules: tuple[str, ...] = TASK_RULES) -> list[tuple[str, int, int, str]]:
    """Up to count (rule, start, end, replacement) that each change text once between start and end, every changed copy
    different."""
    code = masked(text)
    sites: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for rule in rules:
        pattern, replace, _ = RULES[rule]
        for m in pattern.finditer(code, start, end):
            new = replace(m)
            if new is not None and new != m.group(0):
                sites[rule].append((m.start(), m.end(), new))
    chosen, seen = [], set()
    # The rule first, by its weight, then one of its sites: a body full of literals must not fill the set with literals.
    while sites and len(chosen) < count:
        rule = rng.choices(list(sites), weights=[RULES[r][2] for r in sites])[0]
        at, to, new = sites[rule].pop(rng.randrange(len(sites[rule])))
        if not sites[rule]:
            del sites[rule]
        changed = text[:at] + new + text[to:]
        if changed not in seen:
            seen.add(changed)
            chosen.append((rule, at, to, new))
    return chosen


def mutants(text: str, c: Candidate, rng: random.Random, count: int) -> list[tuple[Mutant, str]]:
    """Up to count changed copies of text, each with one rule applied once inside c's function body."""
    f = c.function
    open_at, close_at = body_span(masked(text), offset(text, f.start_line, f.start_column))
    out = []
    for rule, start, end, new in changes(text, open_at + 1, close_at, rng, count):
        line = text.count("\n", 0, start) + 1
        method = re.sub(r"\W+", "_", f.method).strip("_")
        mutant = Mutant(
            id=f"{f.package}.{Path(f.file).stem}.{method}.L{line}.{rule}",
            rule=rule,
            function=f.qualified,
            file=f.file,
            line=line,
            original=text[start:end],
            replacement=new,
        )
        out.append((mutant, text[:start] + new + text[end:]))
    return out


def companion_files(c: Candidate, found: list[Candidate]) -> list[str]:
    """Other files with a real-time function that one of c's tests runs, so the model has to find the bug."""
    tests = set(c.tests)
    return sorted({o.function.file for o in found if o.function.repo == c.function.repo and tests & set(o.tests)})


def prompt_files(mutated: str, preferred: list[str], others: list[str], sizes: dict[str, int], seed: str) -> list[str]:
    """The files the model gets: the mutated file, then the preferred ones (the declaring header), then the others in
    an order seeded by the task, while the total stays within MAX_PROMPT_TOKENS and MAX_FILES. A library whose one
    test runs every real-time file would otherwise give the whole library."""
    rng = random.Random(seed)
    rest = [p for p in others if p != mutated and p not in preferred]
    chosen, total = [mutated], sizes[mutated]
    for path in [p for p in preferred if p != mutated] + rng.sample(rest, len(rest)):
        if len(chosen) < MAX_FILES and total + sizes[path] <= MAX_PROMPT_TOKENS * CHARS_PER_TOKEN:
            chosen.append(path)
            total += sizes[path]
    return sorted(chosen)


def write_task(
    out: Path,
    m: Mutant,
    c: Candidate,
    original: str,
    changed: str,
    files: list[str],
    target: Path,
    image: str,
    commands: dict[str, list[str]],
    kind: str = "bugfix",
) -> None:
    by_package: dict[str, list[str]] = defaultdict(list)
    for t in c.tests:
        package, name = t.split("/", 1)
        by_package[package].append(re.escape(name))
    f = c.function
    task = {
        "id": m.id,
        "track": 1,
        "kind": kind,
        "origin": "mutation",
        "source": f"mutation {m.rule}: {m.original!r} to {m.replacement!r} in {f.qualified} (line {m.line})",
        "image": image,
        "target": str(target.relative_to(HERE)),
        "repo": f.repo,
        "package": f.package,
        "issue": "issue.md",
        "base_patch": "base.diff",
        "files": files,
        "rebuild": [f.package],
        "tests": [[p, f"^({'|'.join(names)})$"] for p, names in sorted(by_package.items())],
        "probes": [commands[p] for p in c.probes],
        "functions": [f.qualified],
        "rule": m.rule,
    }
    folder = out / "tasks" / m.id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "task.json").write_text(json.dumps(task, indent=2) + "\n")
    (folder / "base.diff").write_text(file_patch(f.file, original, changed))
    (folder / "reference.diff").write_text(file_patch(f.file, changed, original))


class Mining:
    """The functions of a target that tasks can be made from, and its source files."""

    def __init__(self, target: Path, coverage: Path, census: Path):
        runs = [Run.model_validate_json(line) for line in coverage.read_text().splitlines()]
        self.target = target.resolve()
        self.image = (self.target / "image.txt").read_text().strip()
        self.commands = probe_commands(self.target)
        self.found = [c for c in candidates(runs, census_reports(census)) if not screen(c, self.image)]
        self.sources: dict[tuple[str, str], str] = {}

    def copies(self, change: Callable[[str, Candidate], list[tuple[Mutant, str]]]) -> list[Copy]:
        """Every changed copy that change(the file's text, the function) makes, with the files its prompt shows."""
        made = []
        for c in self.found:
            f = c.function
            if (f.repo, f.file) not in self.sources:
                self.sources[(f.repo, f.file)] = read_files(self.image, f.repo, [f.file])[f.file]
            original = self.sources[(f.repo, f.file)]
            try:
                changed_copies = change(original, c)
            except ValueError:  # the source does not match gcov's ranges, as partial_tasks.py reports it
                continue
            header = declaring_header(self.image, f)
            others = companion_files(c, self.found)
            missing = [p for p in {*header, *others} if (f.repo, p) not in self.sources]
            self.sources.update({(f.repo, p): text for p, text in read_files(self.image, f.repo, missing).items()})
            sizes = {p: len(self.sources[(f.repo, p)]) for p in {f.file, *header, *others}}
            made.extend(Copy(m, c, original, changed, prompt_files(f.file, header, others, sizes, m.id))
                        for m, changed in changed_copies)
        return made

    def write(self, out: Path, copy: Copy, kind: str) -> None:
        write_task(out, *copy, self.target, self.image, self.commands, kind)


def mine(args: argparse.Namespace) -> None:
    mining = Mining(args.target, args.coverage, args.census)
    rng = random.Random(args.seed)
    made = mining.copies(lambda text, c: mutants(text, c, rng, args.per_function))
    literals = [x for x in made if x.mutant.rule == "literal_off_by_one"]
    others = [x for x in made if x.mutant.rule != "literal_off_by_one"]
    keep = max(1, int(LITERAL_SHARE / (1 - LITERAL_SHARE) * len(others)))
    written: Counter[str] = Counter()
    for copy in others + rng.sample(literals, min(keep, len(literals))):
        mining.write(args.out, copy, "bugfix")
        written[copy.mutant.rule] += 1
    print(f"{len(mining.found)} functions, {written.total()} tasks: "
          + ", ".join(f"{v} {k}" for k, v in written.most_common()))


def finish(args: argparse.Namespace) -> None:
    kept: dict[str, int] = defaultdict(int)
    for folder in args.tasks:
        task = json.loads((folder / "task.json").read_text())
        verdict = {}
        for which in ("none", "reference"):
            result = args.logs / f"{task['id']}-{which}" / "result.json"
            verdict[which] = json.loads(result.read_text()) if result.exists() else None
        none, reference = verdict["none"], verdict["reference"]
        if none is None or reference is None:
            kept["not validated"] += 1
            continue
        valid = none["build"] == 1 and none["F"] == 0 and all(reference[k] == 1 for k in ("F", "R", "Rplus"))
        kept[f"{task['rule']} {'valid' if valid else 'invalid'}"] += 1
        if not valid:
            continue
        rule = f"Some of the code in the given files runs in every cycle of a real-time loop. {REALTIME_RULE}\n"
        tests = what_fails(args.logs / f"{task['id']}-none")
        # The easier form names the failed tests and quotes their checks. The main form is issue_writer.py's report.
        (folder / "issue_tests.md").write_text(
            f"# Failing tests in `{task['package']}`\n\n{tests}\nFind the bug in the given files and fix it, so that the "
            f"tests pass. {rule}"
        )
        report = folder / "report.md"
        main = (
            f"{report.read_text().strip()}\n\n{rule}" if report.exists() else (folder / "issue_tests.md").read_text()
        )
        (folder / "issue.md").write_text(main)
    print(", ".join(f"{v} {k}" for k, v in sorted(kept.items())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--coverage", type=Path, required=True, help="coverage.sh's coverage.jsonl")
    m.add_argument("--census", type=Path, required=True, help="census.sh's census.log for the same image")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--target", type=Path, default=HERE, help="the mining target (default: ros2_control's family)")
    m.add_argument("--per-function", type=int, default=2, help="mutants per function")
    m.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("finish")
    f.add_argument("--logs", type=Path, required=True, help="validate.sh's log dir")
    f.add_argument("tasks", type=Path, nargs="+")
    args = parser.parse_args()
    {"mine": mine, "finish": finish}[args.command](args)


if __name__ == "__main__":
    main()
