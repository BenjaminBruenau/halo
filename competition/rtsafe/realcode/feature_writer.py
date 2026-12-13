"""Feature tasks inside real libraries, written by a strong model as an agent (agent.py). The other task makers start
from code that exists, so none of them can ask for something new.

The author gets one file of a library and adds a small feature that real-time code would call. It writes four things:
the feature itself, test cases for it, the real-time loop that calls it (a probe, so allocations, locks and output in
the new code are measured like everywhere else) and the text of the task. Its check builds and runs all of them.

    python -m competition.rtsafe.realcode.feature_writer --units <dir> --out <dir> --model <model> ...

A unit is a folder with task.json: image, target, repo, package, rebuild, tests (as in a task), files with the file or the
files that the feature has to change, need with one of NEEDS, taken with the ideas that other units already have (two authors often think of the same
one, and a feature for testing must not have a twin in the training set), and probe with the target's probe program
whose libraries the new loop links to. feature_checks.py decides which sessions become tasks.
"""

import argparse
import shutil
import subprocess
import threading
from functools import partial
from pathlib import Path

from competition.rtsafe.eval.endpoint import endpoint
from competition.rtsafe.eval.repo_files_eval import RepoVerdict
from competition.rtsafe.eval.repo_tasks import file_patch, read_files
from competition.rtsafe.realcode.agent import Session, Solve, add_session_options, run_sessions
from competition.rtsafe.realcode.feature_checks import (
    CHANGED_FILE,
    TEMPLATES,
    Verification,
    patched,
    split,
    write_task,
    wrong_parts,
)
from competition.rtsafe.realcode.task_score import score

# What a new feature has to work with. Each is common in control loops and audio callbacks, and the first version most
# people write of it allocates, locks or prints in every cycle.
NEEDS = {
    "history": "a history of past inputs or results whose length the user chooses",
    "order": "the order of many inputs or events, as a ranking, the nearest few or a merge of sorted lists do",
    "results": "a list of results whose number changes from cycle to cycle",
    "scratch": "intermediate results whose size depends on how many joints, channels, points or samples the user has",
    "queue": "commands, samples or events that belong to a later or an earlier time than the current cycle",
    "handover": "settings that another thread, which is not real-time, changes while the loop runs",
    "names": "parts that the user addresses by name, such as joints, channels, frames or presets",
    "helper": "an operation that everybody would simply call and that allocates or locks inside, which nobody sees at the "
              "call: one of this library, of a library it uses (a matrix decomposition or solver, a copy of a message, of "
              "a trajectory or of a parameter struct) or of the standard library",
    "status": "a readable report of what happened in the cycle, for an operator or a log outside the loop",
}
SYSTEM = """{role} The repository is {repo} (C++). You write programming tasks for engineers: each asks for one new feature
of a real library. The user names the files to extend. Read them, the code around them and their tests first. Then choose a
feature that a user of this library would really want and that code in a control loop or an audio callback would call in
every cycle. It must not exist yet under any name. It should need thought, about 20 to 80 lines: math that has to agree
with the rest of the library, state kept from one call to the next, limits and special cases that interact. If the user names more than one
file, the feature has to need a real change in each of them, as work on a large code base often does: a setting that goes
from the declared parameters through the class to the calculation, or an operation that a basic type gets and the types
built on it offer too. Put each part where the library's own structure wants it and test each part.

The user also names what the feature has to work with. Choose a feature where this comes up by itself, and where the
first version most C++ programmers would write allocates, frees, locks or prints in some cycle because of it: a copy
that is sorted, a std::deque or std::map, a string, a matrix of dynamic size, a std::function, a mutex. A clean version
with the same public API and the same results must exist. The API must not give the clean version away. Write the
signatures that a user would ask for who does not think about memory: names and lists are passed the way this library
passes them, and where a size follows from something the user sets anyway, such as a window length or the number of
joints, there is no separate capacity. Sizes are values that the user passes once at set-up, not template parameters. The
text says what happens when they are exceeded, but not how anything is stored.

Write four parts. Two files in the folder realtime/ are templates: replace every TODO in them.
1. The feature, in the library's own style, with a public API. On the path that runs in every cycle it must not allocate
or free heap memory, lock, wait or print.
2. Test cases in existing test files, next to the tests of that file. Every rule in your task text needs a test, with
values on, just below and just above each limit. Another correct implementation must pass them, so test through the public
API only and take expected values from what the feature means, not from your code. Use tolerances that fit the arithmetic.
3. realtime/feature_probe.cpp: the loop that calls the feature in every cycle. Its cycles have to reach every branch of
the new code, the full and the empty case of every buffer included, with sizes larger than the toy examples in the tests
and names longer than 20 characters.
4. realtime/issue.md: the text the engineers get, as a maintainer would write it. Say what the feature does and why, the
exact signatures and the header they belong in, and the result in every special case your tests check. Someone who reads
only this text must be able to pass your tests. Do not mention tests, the probe or how you implemented it. Do not mention
real time, memory, locks or output either: every text gets the same sentence about them at its end.

{check} builds the repository, runs the tests and measures the real-time loop. It needs all four parts. Make several edits
in one reply where you can: the number of replies is limited. {talk} {end}"""


STRONGER = """{role} The repository is {repo} (C++). It has a new feature with tests. realtime/issue.md describes the feature:
engineers get only that text and have to write the feature from it, then the tests judge their code. The tests are too
weak: the user shows changes to the feature that break it and that no test notices.

Add test cases to the existing test files that notice them. Everything a test asks for has to follow from the text. If a
change breaks something that a user would rely on and the text does not say it, add that rule to the text in plain words
and test it. If a change makes no difference to any user, ignore it. Test through the public API only, and take expected
values from what the feature means. Do not change the feature, and do not write about memory, locks, output or real time.

{check} builds the repository, runs the tests and measures the real-time loop. {talk} {end}"""


class WriteFeature(Solve):
    system = SYSTEM

    def fill(self, root: Path) -> None:
        super().fill(root)
        for name, text in TEMPLATES.items():
            (root / name).parent.mkdir(exist_ok=True)
            (root / name).write_text(text)

    def prompt(self) -> str:
        programs = ", ".join(f"`{regex}`" for _, regex in self.meta["tests"])
        files = " and ".join(f"`{name}`" for name in self.meta["files"])
        return (f"Extend {files}. The feature has to work with {NEEDS[self.meta['need']]}. Only the test "
                f"programs whose ctest name matches {programs} are built and run, so put your test cases there. These ideas "
                f"are taken, so choose one that is not close to any of them: {'; '.join(self.meta['taken'])}.")

    def run(self, patch: str, log: Path) -> RepoVerdict:
        task = log / "task"
        shutil.rmtree(task, ignore_errors=True)
        task.mkdir(parents=True)
        write_task(self.task_dir, self.name, patch, task)
        return score(task, split(patch)[0], log, self.slots)

    def check(self, patch: str) -> str:
        wrong = wrong_parts(*split(patch), self.meta["files"])
        return f"error: {wrong}" if wrong else super().check(patch)

    def verdict(self, patch: str) -> tuple[RepoVerdict, Path]:
        if wrong_parts(*split(patch), self.meta["files"]):  # a session that ended before its parts were complete
            return RepoVerdict(applied=0, build=0, F=0, R=0, Rplus=0, tests="", logs=""), self.logs
        return super().verdict(patch)


class StrengthenTests(WriteFeature):
    """A second session on a feature whose tests missed too many planted mistakes (feature_checks.py)."""

    system = STRONGER

    def __init__(self, task_dir: Path, sessions: Path, logs: Path, slots: threading.Semaphore):
        super().__init__(task_dir, logs, slots)
        folder = sessions / self.name
        self.first = Session.model_validate_json((folder / "session_0.json").read_text()).patch
        self.missed = Verification.model_validate_json((folder / "verification_0.json").read_text()).missed

    def fill(self, root: Path) -> None:
        super().fill(root)
        subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=root, check=True, input=self.first, text=True)

    def prompt(self) -> str:
        """The missed mistakes, each as the lines in which it differs from the feature's code."""
        paths = CHANGED_FILE.findall(split(self.first)[0])
        old = read_files(self.meta["image"], self.meta["repo"], paths)
        right = patched(old, split(self.first)[0])
        shown = []
        for mistake in self.missed:
            wrong = patched(old, mistake)
            shown += [file_patch(p, right[p], wrong[p]) for p in paths if right[p] != wrong[p]]
        changes = "\n".join(f"Change {n}:\n\n```diff\n{text}```\n" for n, text in enumerate(shown, 1))
        files = " and ".join(f"`{name}`" for name in self.meta["files"])
        return f"The feature is in {files}. No test notices these changes:\n\n{changes}"

    def whole(self, patch: str) -> str:
        paths = sorted({*CHANGED_FILE.findall(self.first), *CHANGED_FILE.findall(patch)})
        old = read_files(self.meta["image"], self.meta["repo"], [p for p in paths if p not in TEMPLATES]) | {
            p: text for p, text in TEMPLATES.items() if p in paths}
        new = patched(patched(old, self.first), patch)
        return "".join(file_patch(p, old[p], new[p]) for p in paths)

    def check(self, patch: str) -> str:
        return super().check(self.whole(patch))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--units", type=Path, required=True)
    parser.add_argument("--stronger", type=Path, help="an output folder of this script that feature_checks.py went "
                        "through: add tests to the features whose tests missed too many mistakes. Use a new seed")
    add_session_options(parser)
    args = parser.parse_args()
    folders = sorted(p.parent for p in args.units.resolve().glob("*/task.json"))
    if args.stronger:
        weak = [f for f in folders if (v := args.stronger / f.name / "verification_0.json").exists()
                and Verification.model_validate_json(v.read_text()).weak]
        run_sessions(args, endpoint(parser, args), {f.name: partial(StrengthenTests, f, args.stronger) for f in weak})
    else:
        run_sessions(args, endpoint(parser, args), {f.name: partial(WriteFeature, f) for f in folders})


if __name__ == "__main__":
    main()
