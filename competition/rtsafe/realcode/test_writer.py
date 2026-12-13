"""Hidden tests for functions whose upstream tests are weak. bug_tasks.py plants bugs that the upstream tests do not
notice, so those bugs make no task. Here a strong model, as an agent, adds test cases for the function in question.
It sees the correct code only and never hears about the planted bugs. Every test is then verified without a model:

    python -m competition.rtsafe.realcode.test_writer units --bugs <folder with tasks/<id>/>... --out <units dir>
    python -m competition.rtsafe.realcode.test_writer write --units <units dir> --out <sessions dir> --model ...
    python -m competition.rtsafe.realcode.test_writer verify --units <units dir> --out <sessions dir> \\
        [--answers <patches.jsonl>]

units makes one folder per function from the planted bugs that passed the upstream tests. write runs the agent of
agent.py with the correct code. verify keeps a test only if

1. it only adds lines to test files,
2. it passes on the correct code REPEATS times, each in a fresh container,
3. it passes on every other correct solution given in --answers (patches that solved a task on the same function and
   passed the upstream tests), so that it asks for the behavior and not for one implementation,
4. it catches at least one planted bug.

It writes verdicts.json for each unit. A planted bug that a kept test catches is a valid task with that hidden test.
"""

import argparse
import json
import re
import shutil
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.eval.endpoint import endpoint
from competition.rtsafe.eval.repo_files_eval import RepoVerdict
from competition.rtsafe.realcode.agent import Session, Solve, add_session_options, run_sessions
from competition.rtsafe.realcode.task_score import score

REPEATS = 3
TEST_FILE = re.compile(r"(^|/)tests?/")
CHANGED_FILE = re.compile(r"^diff --git a/(\S+)", re.M)
SYSTEM = """{role} The repository is {repo} (C++). The user names a function whose tests are weak. Its code is right.
Add test cases that pin down what the function promises, so that a later mistake in it makes a test fail. Read the
function, the code that calls it and the existing tests first. Then cover every branch, values on, just below and just
above each limit, both signs, unequal inputs wherever two could be swapped and the state kept from one call to the next.

A different correct implementation must pass your tests too. So test through the public API only, take expected values
from what the function means (a closed form, a round trip, a symmetry, a finite difference, a small example worked out
by hand) and not from its code, and use tolerances that fit the arithmetic. Do not test rounding, private members or
behavior the code leaves open.

Add your cases to existing test files, in their style, and change nothing else. {talk} {check} builds the repository
with your tests and runs them on the current code, where they must pass. {end}"""


class Unit(BaseModel):
    """One function and the planted bugs in it that the upstream tests miss."""

    function: str
    file: str
    bugs: list[str]


class Verification(BaseModel):
    only_adds_tests: bool
    passes: int  # of REPEATS runs on the correct code
    solutions_passed: int
    solutions: int
    caught: list[str]
    missed: list[str]

    @property
    def kept(self) -> bool:
        return (self.only_adds_tests and self.passes == REPEATS and self.solutions_passed == self.solutions
                and bool(self.caught))


def units(args: argparse.Namespace) -> None:
    groups: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for root in args.bugs:
        for folder in sorted((root / "tasks").iterdir()):
            runs = folder / "validation.jsonl"
            unpatched = json.loads(runs.read_text().splitlines()[0]) if runs.exists() else None
            if unpatched is not None and unpatched["F"] == 1:
                changed = CHANGED_FILE.findall((folder / "base.diff").read_text())
                meta = json.loads((folder / "task.json").read_text())
                groups[(meta["functions"][0], changed[0])].append(folder)
    for (function, file), folders in sorted(groups.items()):
        meta = json.loads((folders[0] / "task.json").read_text())
        name = f"{meta['repo']}.{Path(file).stem}.{re.sub(r'[^A-Za-z0-9_]+', '_', function.split('::')[-1])}"
        out = args.out / name
        (out / "bugs").mkdir(parents=True, exist_ok=True)
        for folder in folders:
            shutil.copytree(folder, out / "bugs" / folder.name, dirs_exist_ok=True)
        for key in ("base_patch", "origin", "source", "rule", "issue"):  # the correct code, and no word of the bugs
            meta.pop(key, None)
        (out / "task.json").write_text(json.dumps(meta | {"id": name}, indent=2))
        (out / "unit.json").write_text(Unit(function=function, file=file, bugs=[f.name for f in folders]).model_dump_json())
        print(f"{name}: {function}, {len(folders)} planted bugs missed by the upstream tests")


def with_tests(folder: Path, tests: str, out: Path) -> Path:
    """A copy of a task folder whose hidden tests are tests."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ("task.json", "base.diff"):
        if (folder / name).exists():
            shutil.copy(folder / name, out / name)
    (out / "tests.diff").write_text(tests)
    return out


def only_tests(patch: str) -> bool:
    return bool(patch) and all(TEST_FILE.search(name) for name in CHANGED_FILE.findall(patch))


class WriteTests(Solve):
    system = SYSTEM

    def prompt(self) -> str:
        unit = Unit.model_validate_json((self.task_dir / "unit.json").read_text())
        programs = ", ".join(f"`{regex}`" for _, regex in self.meta["tests"])
        return (f"The function is `{unit.function}` in `{unit.file}`. Only the test programs whose ctest name matches "
                f"{programs} run, so add your test cases there.")

    def run(self, patch: str, log: Path) -> RepoVerdict:
        return score(with_tests(self.task_dir, patch, log / "task"), "", log, self.slots)

    def check(self, patch: str) -> str:
        return super().check(patch) if only_tests(patch) else "error: add test cases first, and change test files only"


def verify(args: argparse.Namespace) -> None:
    slots = threading.Semaphore(args.jobs)
    solutions: dict[str, list[str]] = defaultdict(list)
    for line in args.answers.read_text().splitlines() if args.answers else ():
        answer = json.loads(line)  # {"function", "base", "patch"}
        solutions[answer["function"]].append(answer["patch"])

    def passes(folder: Path, tests: str, patch: str, log: Path) -> bool:
        v = score(with_tests(folder, tests, log / "task"), patch, log, slots)
        return v.F == 1

    def one(folder: Path) -> None:
        unit = Unit.model_validate_json((folder / "unit.json").read_text())
        path = args.out / folder.name / "session_0.json"
        if not path.exists():
            return
        patch = Session.model_validate_json(path.read_text()).patch
        logs = (args.out / folder.name / "verify").resolve()
        removed = [line for line in patch.splitlines() if line.startswith("-") and not line.startswith("---")]
        clean = only_tests(patch) and not removed
        runs, good, caught = 0, 0, []
        if clean:
            with ThreadPoolExecutor(8) as pool:
                runs = sum(pool.map(lambda k: passes(folder, patch, "", logs / f"correct_{k}"), range(REPEATS)))
                good = sum(pool.map(lambda k: passes(folder, patch, solutions[unit.function][k], logs / f"solution_{k}"),
                                    range(len(solutions[unit.function]))))
                found = list(pool.map(lambda b: not passes(folder / "bugs" / b, patch, "", logs / b), unit.bugs))
            caught = [b for b, hit in zip(unit.bugs, found, strict=True) if hit]
        v = Verification(only_adds_tests=clean, passes=runs, solutions_passed=good,
                         solutions=len(solutions[unit.function]), caught=caught,
                         missed=[b for b in unit.bugs if b not in caught])
        (args.out / folder.name / "verdicts.json").write_text(v.model_dump_json(indent=1))
        print(f"{folder.name}: {'kept' if v.kept else 'dropped'}, passes {v.passes} of {REPEATS}, other solutions "
              f"{v.solutions_passed} of {v.solutions}, catches {len(v.caught)} of {len(unit.bugs)} planted bugs", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, sorted(p.parent for p in args.units.glob("*/unit.json"))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    u, w, v = sub.add_parser("units"), sub.add_parser("write"), sub.add_parser("verify")
    u.add_argument("--bugs", type=Path, nargs="+", required=True, help="task folders of bug_tasks.py after validate.sh")
    u.add_argument("--out", type=Path, required=True)
    for p in (w, v):
        p.add_argument("--units", type=Path, required=True)
    add_session_options(w)
    v.add_argument("--out", type=Path, required=True, help="the sessions folder of write")
    v.add_argument("--answers", type=Path, help='JSON lines {"function", "patch"}: other correct solutions, as patches '
                                                "to the correct code")
    v.add_argument("--jobs", type=int, default=6, help="builds at once")
    args = parser.parse_args()
    if args.command == "write":
        folders = sorted(p.parent for p in args.units.resolve().glob("*/unit.json"))
        run_sessions(args, endpoint(w, args), {f.name: partial(WriteTests, f) for f in folders})
    else:
        {"units": units, "verify": verify}[args.command](args)


if __name__ == "__main__":
    main()
