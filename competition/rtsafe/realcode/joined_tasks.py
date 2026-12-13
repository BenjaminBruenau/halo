"""Tasks whose faults sit in two or three files, joined from checked tasks of one library (bug_tasks.py, hazard_tasks.py).
The other task makers change one spot, but work on a real code base often ends in several files, and an agent that stops
after the first fault it finds has not done the job.

Bugs are joined with bugs, and allocations, locks and output with each other. The parts share a test program, or a
real-time loop for the second kind, so one person would meet them together. Every fault alone breaks the task: that is
what the check of its own task showed. So nobody solves a joined task with a part of the work.

From the repository root, on the host:
    python3 -m competition.rtsafe.realcode.joined_tasks join --from <folder with tasks/>... --out <dir> \\
        [--bugs 10] [--hazards 10] [--leave-out <file with task ids>] [--exclude-rules logical,...] [--seed 0]
    bash competition/rtsafe/realcode/validate.sh <log dir> <dir>/tasks/*
    python3 -m competition.rtsafe.realcode.joined_tasks finish --logs <log dir> <dir>/tasks/*
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

from competition.rtsafe.realcode.bug_tasks import REALTIME_RULE
from competition.rtsafe.realcode.test_failures import what_fails

HAZARDS = ("remediate", "harden")
CHANGED_FILE = re.compile(r"(?m)^diff --git a/(\S+)")
TEST_NAMES = re.compile(r"\^\((.*)\)\$")  # the form bug_tasks.py writes
MAX_USES = 2  # joined tasks that may hold the same fault


class Part(NamedTuple):
    folder: Path
    meta: dict
    file: str

    @property
    def tests(self) -> set[tuple[str, str]]:
        return {(package, name) for package, regex in self.meta["tests"]
                for name in TEST_NAMES.fullmatch(regex)[1].split("|")}

    @property
    def probes(self) -> set[tuple[str, ...]]:
        return {tuple(p) for p in self.meta["probes"]}

    @property
    def place(self) -> str:
        return f"{Path(self.file).stem}.{re.split('::', self.meta['functions'][0])[-1]}"


def load(folders: list[Path], left_out: set[str], rules: set[str]) -> list[Part]:
    """The tasks made by a rule that changes one file, each once."""
    parts: dict[str, Part] = {}
    for path in sorted(p for folder in folders for p in folder.glob("tasks/*/task.json")):
        meta = json.loads(path.read_text())
        if meta.get("origin") != "mutation" or not {"issue.md", "reference.diff"} <= {p.name for p in path.parent.iterdir()}:
            continue
        files = CHANGED_FILE.findall((path.parent / "base.diff").read_text())
        if len(files) == 1 and meta["id"] not in left_out and not rules & set(meta["rule"].split("+")):
            parts.setdefault(meta["id"], Part(path.parent, meta, files[0]))
    return list(parts.values())


def fits(p: Part, group: list[Part], hazards: bool) -> bool:
    first = group[0]
    shared = set.intersection(*((x.probes if hazards else x.tests) for x in [*group, p]))
    return (p.meta["image"] == first.meta["image"] and p.meta["repo"] == first.meta["repo"]
            and p.file not in {x.file for x in group} and bool(shared))


def groups(parts: list[Part], count: int, hazards: bool, rng: random.Random) -> list[list[Part]]:
    """Up to count groups of two or three parts, spread over the libraries in turn."""
    pool = [p for p in parts if (p.meta["kind"] in HAZARDS if hazards else p.meta["kind"] == "bugfix")]
    rng.shuffle(pool)
    by_repo: dict[str, list[Part]] = defaultdict(list)
    for p in pool:
        by_repo[p.meta["repo"]].append(p)
    uses: Counter[str] = Counter()
    chosen: list[list[Part]] = []
    seen: set[frozenset[str]] = set()
    while by_repo and len(chosen) < count:
        for repo in sorted(by_repo):
            found = None
            for first in sorted(by_repo[repo], key=lambda p: uses[p.meta["id"]]):
                group, size = [first], rng.choice((2, 2, 3))
                for p in sorted(by_repo[repo], key=lambda p: uses[p.meta["id"]]):
                    if len(group) < size and fits(p, group, hazards):
                        group.append(p)
                key = frozenset(p.place for p in group)
                if len(group) > 1 and key not in seen and all(uses[p.meta["id"]] < MAX_USES for p in group):
                    found = group
                    seen.add(key)
                    break
            if found is None:
                del by_repo[repo]
                continue
            uses.update(p.meta["id"] for p in found)
            chosen.append(found)
    return chosen[:count]


def write(group: list[Part], out: Path) -> None:
    group = sorted(group, key=lambda p: p.file)
    first = group[0].meta
    kinds = {p.meta["kind"] for p in group}
    tests: dict[str, set[str]] = defaultdict(set)
    for package, name in set().union(*(p.tests for p in group)):
        tests[package].add(name)
    kind = "remediate" if "remediate" in kinds else kinds.pop()
    name = f"{first['repo']}.joined.{kind}.{'-'.join(p.place for p in group)}"
    name = re.sub(r"[^\w.-]+", "_", name).strip("_")
    folder = out / "tasks" / name
    folder.mkdir(parents=True, exist_ok=True)
    for diff in ("base.diff", "reference.diff"):
        (folder / diff).write_text("".join((p.folder / diff).read_text() for p in group))
    task = {k: first[k] for k in ("image", "target", "repo", "package") if k in first} | {
        "id": name,
        "track": 1,
        "kind": kind,
        "origin": "mutation",
        "source": "; ".join(p.meta["source"] for p in group),
        "parts": [p.meta["id"] for p in group],
        "issue": "issue.md",
        "base_patch": "base.diff",
        "files": [p.file for p in group],
        "rebuild": sorted({r for p in group for r in p.meta["rebuild"]}),
        "tests": [[package, f"^({'|'.join(sorted(names))})$"] for package, names in sorted(tests.items())],
        "probes": sorted(set().union(*(p.probes for p in group))),
        "functions": [f for p in group for f in p.meta["functions"]],
        "rule": "+".join(p.meta["rule"] for p in group),
    }
    (folder / "task.json").write_text(json.dumps(task, indent=2) + "\n")


def join(args: argparse.Namespace) -> None:
    left_out = set(args.leave_out.read_text().split()) if args.leave_out else set()
    parts = load(args.sources, left_out, set(filter(None, args.exclude_rules.split(","))))
    rng = random.Random(args.seed)
    made = groups(parts, args.bugs, False, rng) + groups(parts, args.hazards, True, rng)
    for group in made:
        write(group, args.out)
    print(f"{len(made)} joined tasks from {len(parts)} tasks: " + ", ".join(
        f"{n} {repo} with {files} files" for (repo, files), n in sorted(Counter(
            (g[0].meta["repo"], len(g)) for g in made).items())))


def hazard_issue(package: str, probes: list[dict[str, int | str]]) -> str:
    seen = []
    for p in probes:
        counts = [f"{p['allocs']} heap allocations"] * bool(p["allocs"]) + [
            f"{p['hazards']} calls that can block (a lock, a wait, a free or output)"] * bool(p["hazards"])
        if counts:
            seen.append(f"- `{p['config']}`: {' and '.join(counts)} in {p['cycles']} cycles")
    return (f"# The real-time loops of `{package}` are not clean\n\nA check of the running loops counted:\n\n"
            + "\n".join(seen) + "\n\nThe tests pass, so the results are right. Find every cause and remove it. Keep the "
            f"results and the public API as they are. This code runs in every cycle of a real-time loop. {REALTIME_RULE}\n")


def finish(args: argparse.Namespace) -> None:
    kept: Counter[str] = Counter()
    for folder in args.tasks:
        task = json.loads((folder / "task.json").read_text())
        none, reference = (json.loads((args.logs / f"{task['id']}-{which}" / "result.json").read_text())
                           for which in ("none", "reference"))
        hazards = task["kind"] in HAZARDS
        valid = (none["build"] == 1 and none["F"] == hazards and not (hazards and none["Rplus"])
                 and all(reference[k] == 1 for k in ("F", "R", "Rplus")))
        kept[f"{task['kind']} {'valid' if valid else 'invalid'}"] += 1
        if valid:
            (folder / "issue.md").write_text(hazard_issue(task["package"], none["probes"]) if hazards else (
                f"# Failing tests in `{task['package']}`\n\n{what_fails(args.logs / (task['id'] + '-none'))}\nFind every "
                f"cause and fix it, so that the tests pass. Some of the code runs in every cycle of a real-time loop. "
                f"{REALTIME_RULE}\n"))
    print(", ".join(f"{v} {k}" for k, v in sorted(kept.items())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    j = sub.add_parser("join")
    j.add_argument("--from", dest="sources", type=Path, nargs="+", required=True, help="folders with tasks/<id>/")
    j.add_argument("--out", type=Path, required=True)
    j.add_argument("--bugs", type=int, default=10)
    j.add_argument("--hazards", type=int, default=10)
    j.add_argument("--leave-out", type=Path, help="ids of tasks that must not be a part")
    j.add_argument("--exclude-rules", default="", help="rules that no part may come from")
    j.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("finish")
    f.add_argument("--logs", type=Path, required=True, help="validate.sh's log dir")
    f.add_argument("tasks", type=Path, nargs="+")
    args = parser.parse_args()
    {"join": join, "finish": finish}[args.command](args)


if __name__ == "__main__":
    main()
