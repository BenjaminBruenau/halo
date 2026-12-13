"""Allocation and lock tasks whose start state a model wrote: code for a feature (feature_writer.py) that passes every
test and still allocates, locks or prints in the loop, from an agent session or a single answer. hazard_tasks.py plants one line that does so. Here the
cause is the design of the new code, such as a list that is copied and sorted in every cycle or a solver that takes its
memory on every call, so the fix is a change of that design, as in most real reports.

The start state is that code with the feature's tests, the reference is the clean code of the feature's author. For a
benchmark take code of a model that is not compared on it: everybody finds the own mistakes hardest to see.

From the repository root, on the host:
    python3 -m competition.rtsafe.realcode.unsafe_tasks make --features <folder with feature tasks>... --out <dir> \\
        [--sessions <output folder of agent.py>...] [--answers <output folder of eval/repo_files_ask.py>...] \\
        [--per-feature 1]
    bash competition/rtsafe/realcode/validate.sh <log dir> <dir>/tasks/*
    python3 -m competition.rtsafe.realcode.unsafe_tasks finish --logs <log dir> <dir>/tasks/*
"""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

from competition.rtsafe.eval.repo_files_eval import Answer
from competition.rtsafe.eval.repo_tasks import file_patch, read_files
from competition.rtsafe.realcode.agent import Session
from competition.rtsafe.realcode.bug_tasks import REALTIME_RULE
from competition.rtsafe.realcode.feature_checks import BLOCK, CHANGED_FILE, TEST_FILE, patched


class Written(NamedTuple):
    task: str
    patch: str
    by: str


def unsafe_code(args: argparse.Namespace) -> list[Written]:
    """The code that passes the tests and is not clean."""
    sessions = [Session.model_validate_json(p.read_text()) for folder in args.sessions
                for p in sorted(folder.glob("*/session_*.json"))]
    answers = [Answer.model_validate_json(p.read_text()) for folder in args.answers
               for p in sorted(folder.glob("*/*/seed_*.json"))]
    written = [(s.verdict, Written(s.task, s.patch, f"{s.model} as an agent, seed {s.seed}")) for s in sessions] + [
        (a.verdict, Written(a.task, a.diff, f"a single answer, seed {a.seed}")) for a in answers]
    return [w for v, w in written if v and v.F == 1 and not v.solved]


def without_tests(patch: str) -> str:
    return "".join(b for b in BLOCK.split(patch) if (m := CHANGED_FILE.match(b)) and not TEST_FILE.search(m[1]))


def make(args: argparse.Namespace) -> None:
    features = {p.name: p for folder in args.features for p in folder.iterdir()}
    unsafe: dict[str, list[Written]] = defaultdict(list)
    for w in unsafe_code(args):
        # The same feature is also asked for with shorter texts, whose ids have one more part.
        name = w.task if w.task in features else w.task.rpartition(".")[0]
        if name in features:
            unsafe[name].append(w)
    for name, versions in sorted(unsafe.items()):
        feature = features[name]
        meta = json.loads((feature / "task.json").read_text())
        author = (feature / "reference.diff").read_text()
        # Two versions of one feature often fail in the same way, so those with the fewest shared lines come first.
        for k, w in enumerate(different(versions)[: args.per_feature]):
            written = without_tests(w.patch)
            paths = sorted({*CHANGED_FILE.findall(written), *CHANGED_FILE.findall(author)})
            old = read_files(meta["image"], meta["repo"], paths)
            start, clean = patched(old, written), patched(old, author)
            out = args.out / "tasks" / f"{name}.unsafe{k}"
            shutil.copytree(feature / "probes", out / "probes", dirs_exist_ok=True)
            (out / "base.diff").write_text(written + (feature / "tests.diff").read_text())
            (out / "reference.diff").write_text("".join(file_patch(p, start[p], clean[p]) for p in paths
                                                        if start[p] != clean[p]))
            title = (feature / "issue.md").read_text().strip().splitlines()[0].strip("# ")
            (out / "task.json").write_text(json.dumps(meta | {
                "id": out.name, "kind": "remediate", "base_patch": "base.diff", "feature": name, "title": title,
                "written_by": w.by}, indent=2) + "\n")
    print(f"{sum(min(args.per_feature, len(v)) for v in unsafe.values())} tasks from {len(unsafe)} features")


def different(versions: list[Written]) -> list[Written]:
    """The versions in an order in which each shares as few added lines as possible with those before it."""
    added = [{line for line in v.patch.splitlines() if line.startswith("+") and line[1:].strip()} for v in versions]
    order = [0]
    while len(order) < len(versions):
        rest = [i for i in range(len(versions)) if i not in order]
        order.append(min(rest, key=lambda i: max(len(added[i] & added[j]) / len(added[i] | added[j]) for j in order)))
    return [versions[i] for i in order]


def issue(task: dict, probes: list[dict[str, int | str]]) -> str:
    p = max(probes, key=lambda p: p["allocs"] + p["hazards"])
    seen = " and ".join(
        [f"{p['allocs']} heap allocations in {p['allocating_cycles']} of {p['cycles']} cycles"] * bool(p["allocs"])
        + [f"{p['hazards']} calls that can block (a lock, a wait, a free or output) in {p['hazard_cycles']} of "
           f"{p['cycles']} cycles"] * bool(p["hazards"]))
    files = " and ".join(f"`{name}`" for name in task["files"] if not TEST_FILE.search(name))
    return (f"# {task['title']}: not clean in the real-time loop\n\nThis part of {files} works and its tests pass. But a "
            f"check around the loop that calls it counted {seen}.\n\nThis code runs in every cycle of a real-time loop. "
            f"{REALTIME_RULE} Allocating at set-up is fine. Find every cause and remove it. Keep the results and the "
            "public API as they are.\n")


def finish(args: argparse.Namespace) -> None:
    kept: Counter[str] = Counter()
    for folder in args.tasks:
        task = json.loads((folder / "task.json").read_text())
        none, reference = (json.loads((args.logs / f"{task['id']}-{which}" / "result.json").read_text())
                           for which in ("none", "reference"))
        valid = none["F"] == 1 and none["Rplus"] == 0 and all(reference[k] == 1 for k in ("F", "R", "Rplus"))
        kind = "harden" if none["R"] == 1 else "remediate"
        kept[f"{kind} {'valid' if valid else 'invalid'}"] += 1
        if valid:
            (folder / "task.json").write_text(json.dumps(task | {"kind": kind}, indent=2) + "\n")
            (folder / "issue.md").write_text(issue(task, none["probes"]))
    print(", ".join(f"{v} {k}" for k, v in sorted(kept.items())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make")
    m.add_argument("--sessions", type=Path, nargs="+", default=[], help="output folders of agent.py")
    m.add_argument("--answers", type=Path, nargs="+", default=[], help="scored output folders of eval/repo_files_ask.py")
    m.add_argument("--features", type=Path, nargs="+", required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--per-feature", type=int, default=1)
    f = sub.add_parser("finish")
    f.add_argument("--logs", type=Path, required=True, help="validate.sh's log dir")
    f.add_argument("tasks", type=Path, nargs="+")
    args = parser.parse_args()
    {"make": make, "finish": finish}[args.command](args)


if __name__ == "__main__":
    main()
