"""Tasks from features that maintainers of real libraries added. A strong model takes the feature out of today's code as an
agent (agent.py), and the task asks for it again: the start state is the library without the feature, the reference is
the maintainers' code and the hidden tests are the maintainers' tests. So people wrote everything that decides whether an
answer is right. The author only adds the text and the real-time loop that calls the feature (a probe).

From the repository root, on the host with the openai package, then with Docker:
    python -m competition.rtsafe.realcode.maintainer_features write --units <dir> --out <dir> --model <model> ...
    python -m competition.rtsafe.realcode.maintainer_features check --units <dir> --sessions <dir> --tasks <dir>/tasks [--match <regex>]

A unit is a folder with feature.diff, the change that added the feature, and task.json: image, target, repo, package,
rebuild, tests (as in a task), files with the files to look at, note with a sentence for the author (optional), guard
(score_task.sh), probe with the target's probe program whose libraries the new loop links to, and idle_only with the
names of test cases that count how often a thread ran and so fail on a busy machine (optional). Those are left out.

Whether a feature is a trap is measured afterwards: a direct version, written by a model that is not compared, has to
pass the tests and to allocate or lock in the loop.
"""

import argparse
import json
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from competition.rtsafe.eval.endpoint import endpoint
from competition.rtsafe.eval.repo_tasks import file_patch, read_files
from competition.rtsafe.realcode.agent import add_session_options, run_sessions
from competition.rtsafe.realcode.feature_checks import (
    BLOCK,
    CHANGED_FILE,
    GIVEAWAY,
    ISSUE,
    PROBE,
    REPEATS,
    TODO,
    Verification,
    notice,
    patched,
    planted,
    sessions_to_check,
)
from competition.rtsafe.realcode.report_writer import EXAMPLES, TemplateAssignment, parts, write_probe
from competition.rtsafe.realcode.task_score import broken, feedback, score, without_probes

# The sentence every text ends with. It asks for real-time safety as a team would and does not explain what that takes.
REQUEST = "The new code runs in every cycle of a real-time loop, so it has to be real-time safe."
CODE = re.compile(r"(?s)```.*?```|`[^`\n]*`")
PAPER = (".md", ".rst", ".txt")  # a change log or a manual, which no answer has to write
SYSTEM = """{role} The repository is {repo} (C++). You prepare programming tasks for engineers from features that the
maintainers of a real library added. The user shows the change that added a feature. Take the feature out of today's code,
so that an engineer can write it again from your text. The maintainers' own tests judge what the engineer writes.

Write four parts. Two files in the folder realtime/ are templates: replace every TODO in them.
1. The library without the feature. Take out every declaration, definition, member, parameter, special case and paragraph
of documentation that exists only for it. Later work has changed the same places, so go by the meaning and not by the
lines. Everything else stays as it is today, fixes that came with the feature but do not belong to it included. The result
reads as if nobody had thought of the feature yet: no empty branch, no unused member, no comment about something that is
missing. You cannot add or delete files and neither can the engineers, so leave the build files, package files and plugin
lists alone. Where a whole file exists only for the feature, leave the smallest content that builds, such as the includes
and an empty namespace, or a class whose methods do nothing where a plugin list or a build file needs the class.
2. The tests without the feature. Take out every test case that needs it and the helpers that only those use. Change no
other test and add none. If a test program has no test case left, leave one empty test case named builds.
3. realtime/feature_probe.cpp: the loop that calls the feature in every cycle, as a user of the library would, with input
that changes. Programs in realtime/examples/ show how loops of this library are set up. Its cycles have to reach every
branch that a normal cycle can take, with sizes larger than in the tests and names longer than 20 characters. What the
maintainers call at set-up or from another thread stays outside the guarded cycle. Each cycle also checks every result
that the feature gives, read back where it was written, and returns false if one is wrong. Take the expected values from
the rules in your text, worked out in the loop before the guarded cycle, and never from the feature itself.
4. realtime/issue.md: the text the engineers get, as a maintainer would ask for the feature. What it does and why a user
wants it. Then everything the tests need that a reader cannot find in the code that is left: the header and the exact
signature of each function and class, parameters with their type and default, topics, message fields, return values and
exceptions, and the result in every special case the tests check. An engineer who reads only this text and the code must
be able to pass the tests. Say what the feature does, never how it is written. Do not mention the tests, the loop, an
earlier version or that something was taken out. Do not mention real time, memory, locks or output either, apart from
names in the code: every text gets the same sentence about them at its end.

{check} builds and measures the library without the feature and today's library. It needs all four parts. Make several
edits in one reply where you can: the number of replies is limited. {talk} {end}"""


def wrong_parts(library: str, tests: str, own: dict[str, str]) -> str:
    """What the author still has to do before the parts can be checked."""
    todo = [name for name, text in own.items() if TODO in text]
    if todo:
        return f"{' and '.join(todo)} still {'hold' if len(todo) > 1 else 'holds'} a {TODO}"
    if said := sorted({m[0].lower() for m in GIVEAWAY.finditer(CODE.sub("", own[ISSUE]))}):
        return f"{ISSUE} must not mention {', '.join(said)}: every text gets the same sentence about that at its end"
    if not without_paper(library):
        return "the feature is still in the library"
    if not tests:
        return "the test cases of the feature are still in the test files"
    return ""


def without_paper(patch: str) -> str:
    return "".join(b for b in BLOCK.split(patch) if b and not CHANGED_FILE.match(b)[1].endswith(PAPER))


def without_cases(text: str, names: list[str]) -> str:
    """A test file without the test cases of these names."""
    for name in names:
        text = re.sub(rf"(?ms)^TEST(_F)?\(\w+, {name}\)\n\{{\n.*?^\}}\n+", "", text)
    return text


def write_task(unit: Path, name: str, patch: str, out: Path) -> None:
    """The task folder that evaluate.sh scores."""
    library, tests, own = parts(patch)
    meta = json.loads((unit / "task.json").read_text())
    idle_only = meta.pop("idle_only", [])
    write_probe(meta["target"], meta.pop("probe"), own[PROBE], out / "probes")
    meta.pop("note", None)
    (out / "issue.md").write_text(f"{own[ISSUE].strip()}\n\n{REQUEST}\n")
    (out / "base.diff").write_text(library + tests)
    for file, change in (("reference.diff", without_paper(library)), ("tests.diff", tests)):
        paths = CHANGED_FILE.findall(change)
        today = read_files(meta["image"], meta["repo"], paths)
        without = patched(today, change)
        (out / file).write_text("".join(file_patch(p, without[p], without_cases(today[p], idle_only)) for p in paths))
    meta |= {"id": name, "kind": "feature", "track": 1, "origin": "maintainers", "issue": "issue.md",
             "files": CHANGED_FILE.findall(without_paper(library)), "base_patch": "base.diff",
             "probes": [["feature_probe", "feature", "200"]]}
    (out / "task.json").write_text(json.dumps(meta, indent=2) + "\n")


class TakeOut(TemplateAssignment):
    system = SYSTEM

    def prompt(self) -> str:
        programs = ", ".join(f"`{regex}` of `{package}`" for package, regex in self.meta["tests"])
        files = ", ".join(f"`{name}`" for name in self.meta["files"])
        note = f" {self.meta['note']}" if "note" in self.meta else ""
        return (f"This change added the feature:\n\n```diff\n{(self.task_dir / 'feature.diff').read_text().strip()}\n```\n\n"
                f"Today it is in {files}.{note} Only the test programs whose ctest name matches {programs} are built and "
                f"run. The loop links to what `{EXAMPLES}/src/{self.meta['probe']}.cpp` links to.")

    def check(self, patch: str) -> str:
        if wrong := wrong_parts(*parts(patch)):
            return f"error: {wrong}"
        self.checks += 1
        log = self.logs / f"check_{self.checks}"
        shutil.rmtree(log, ignore_errors=True)
        task = log / "task"
        task.mkdir(parents=True)
        write_task(self.task_dir, self.name, patch, task)
        with ThreadPoolExecutor(3) as pool:
            visible = pool.submit(score, without_probes(task, log / "visible", "tests.diff"), "", log / "start", self.slots)
            hidden = pool.submit(score, without_probes(task, log / "hidden"), "", log / "start_hidden", self.slots)
            today = pool.submit(score, task, (task / "reference.diff").read_text(), log / "reference", self.slots)
        start, reference, missing = visible.result(), today.result(), hidden.result().F == 0
        self.last = patch, start.F == 1 and missing and reference.solved, reference
        return "\n\n".join((
            f"Without the feature: {broken(start, log / 'start') or 'The build works and the tests that are left pass.'}",
            "" if missing else "The maintainers' tests pass without the feature, so it is not taken out yet.",
            f"Today's code: {feedback(reference, log / 'reference')}")).replace("\n\n\n\n", "\n\n")


def check_sessions(args: argparse.Namespace) -> None:
    slots = threading.Semaphore(args.jobs)

    def one(path: Path) -> None:
        session = json.loads(path.read_text())
        seed, unit, name = session["seed"], args.units / path.parent.name, f"{path.parent.name}.maintainer{session['seed']}"
        logs = (path.parent / f"verify_{seed}").resolve()
        shutil.rmtree(logs, ignore_errors=True)
        task = logs / "task"
        task.mkdir(parents=True)
        v = Verification(parts=wrong_parts(*parts(session["patch"])), passes=0, passes_without=False, caught=0, planted=0,
                         missed=[])
        if not v.parts:
            write_task(unit, name, session["patch"], task)
            meta, reference = json.loads((task / "task.json").read_text()), (task / "reference.diff").read_text()
            with ThreadPoolExecutor(8) as pool:
                start = pool.submit(score, without_probes(task, logs / "visible", "tests.diff"), "", logs / "start", slots)
                hidden = pool.submit(score, without_probes(task, logs / "hidden"), "", logs / "start_hidden", slots)
                v.passes = sum(pool.map(lambda k: score(task, reference, logs / f"reference_{k}", slots).solved,
                                        range(REPEATS)))
                v.passes_without = hidden.result().F == 1
                if start.result().F == 0:
                    v.parts = "the library without the feature does not build or fails its other tests"
                elif v.passes == REPEATS and not v.passes_without:
                    without = patched(read_files(meta["image"], meta["repo"], meta["files"]),
                                      without_paper(parts(session["patch"])[0]))
                    notice(v, task, planted(meta, reference, name, without), logs, slots, pool)
        (path.parent / f"verification_{seed}.json").write_text(v.model_dump_json(indent=1))
        if v.kept:
            shutil.copytree(task, args.tasks / name, dirs_exist_ok=True)
        print(f"{name}: {'kept' if v.kept else 'dropped'}{', ' + v.parts if v.parts else ''}, the maintainers' code passes "
              f"{v.passes} of {REPEATS}, their tests notice {v.caught} of {v.planted} planted mistakes", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(one, sessions_to_check(args.sessions, args.match)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write")
    w.add_argument("--units", type=Path, required=True)
    add_session_options(w)
    c = sub.add_parser("check")
    c.add_argument("--units", type=Path, required=True)
    c.add_argument("--sessions", type=Path, required=True, help="the output folder of write")
    c.add_argument("--tasks", type=Path, required=True, help="the tasks/ folder that gets the tasks that pass")
    c.add_argument("--match", default="", help="only units whose name this regex finds")
    c.add_argument("--jobs", type=int, default=4, help="builds at once")
    args = parser.parse_args()
    if args.command == "check":
        check_sessions(args)
        return
    folders = sorted(p.parent for p in args.units.resolve().glob("*/task.json"))
    run_sessions(args, endpoint(w, args), {f.name: partial(TakeOut, f) for f in folders})


if __name__ == "__main__":
    main()
