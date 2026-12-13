"""Tasks from problems that real libraries have or had, reported as a user would. A strong model prepares them as an
agent (agent.py), in one of two ways:

- fixed: a maintainer once made this code safe for real-time loops. Later work changed the same lines, so the fix cannot
  be taken back by machine (issue_tasks.py does that where it can). The author brings today's code to the state it would
  have without the fix. That is the start state, and the reference is today's code, written by people.
- open: the author finds an operation that allocates, locks or prints in every cycle today and fixes it. The start state
  is today's code, and the reference is the author's fix.

In both ways the author also writes tests that pin the results down, the loop that shows the problem (a probe) and the
report. The tests have to pass with and without the change, only the loop tells the two states apart.

From the repository root, on the host with the openai package, then with Docker:
    python -m competition.rtsafe.realcode.report_writer write --units <dir> --out <dir> --model <model> ...
    python -m competition.rtsafe.realcode.report_writer check --units <dir> --sessions <dir> --tasks <dir>/tasks [--match <regex>]

A unit is a folder with task.json: image, target, repo, package, rebuild, tests (as in a task), files with the files to
look at, note with a sentence for the author (optional), probe with the target's probe program whose libraries the new loop links to, taken with the problems other units
have, guard (score_task.sh), and for a maintainer's fix the file fix.diff with that change.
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
from competition.rtsafe.eval.repo_files_eval import RepoVerdict
from competition.rtsafe.eval.repo_tasks import file_patch, read_files
from competition.rtsafe.realcode.agent import Session, Solve, add_session_options, run_sessions
from competition.rtsafe.realcode.feature_checks import (
    BLOCK,
    CHANGED_FILE,
    HERE,
    ISSUE,
    PROBE,
    REPEATS,
    TEMPLATES,
    TODO,
    Verification,
    notice,
    patched,
    planted,
    sessions_to_check,
    split,
)
from competition.rtsafe.realcode.task_score import feedback, score

EXAMPLES = "realtime/examples"
AROUND = 15  # lines before and after the fix that the tests have to protect too
FIXED = """The user shows a change with which a maintainer once made code of this library safe for real-time loops. Bring
today's code to the state it would have without that change: in the cycles of the loop it allocates, locks, waits or
prints again as it did before, and everything else stays as it is today. Later work has changed the same places, so carry
the old behavior over by its meaning, not by its lines. Change every place where the old problem was, and nothing that has
nothing to do with it. No comment and no name may hint at a problem or at a fix. The library's other tests still pass."""
OPEN = """The user names a part of the library. Find a problem in it as it is today: an operation that code in a real-time
loop calls in every cycle, with input as it occurs in practice, and that allocates or frees heap memory, locks, waits or
prints on its normal path. Set-up, errors and rare events do not count. Write the loop first and let the check measure it,
because what looks like an allocation often is none. Prefer a problem that takes thought: memory that a solver, a message,
a string, a std::function or a container takes inside, several causes in one call, or a cause in another file than the
call. Then fix it as a maintainer would accept it: the same results, the same public API, memory set up once, no static or
global storage, no limit that did not exist before."""
SYSTEM = """{role} The repository is {repo} (C++). You prepare programming tasks for engineers from real problems of a real
library. {way}

Write four parts. Two files in the folder realtime/ are templates: replace every TODO in them.
1. The change of the library, described above.
2. Test cases in existing test files that pin the results of the changed code down, above all what a careless rewrite
would break: order, limits, special values, repeated calls, a second call with another size. They test through the public
API, and they have to pass with your change and without it.
3. realtime/feature_probe.cpp: the loop of the report. It sets the objects up as a user would and calls the operation in
every cycle with changing input. Programs in realtime/examples/ show how loops of this library are set up.
4. realtime/issue.md: the report, as a user of the library files it. A title. Which call in which set-up shows it and what
a hook around one cycle counted, with the numbers of the check. That this runs in the real-time thread and must not do
that, and where it is fine, such as at construction or in configure. What has to stay the same. Do not name the cause,
the lines or a fix, and do not mention tests, a probe or an earlier version. An engineer who reads only this text must
know when the work is done.

{check} builds and measures both states, with your change and without it. It needs all four parts. Make several edits in one
reply where you can: the number of replies is limited. {talk} {end}"""


def parts(patch: str) -> tuple[str, str, dict[str, str]]:
    """(the library's changes, the tests' changes, the author's versions of the templates), without edits to the examples."""
    return split("".join(b for b in BLOCK.split(patch) if f"a/{EXAMPLES}/" not in b.split("\n", 1)[0]))


def wrong_parts(library: str, tests: str, own: dict[str, str]) -> str:
    """What the author still has to do before the parts can be checked."""
    todo = [name for name, text in own.items() if TODO in text]
    if todo:
        return f"{' and '.join(todo)} still {'hold' if len(todo) > 1 else 'holds'} a {TODO}"
    if not library:
        return "the library is not changed yet"
    if not tests:
        return "there are no test cases yet"
    if any(line.startswith("-") and not line.startswith("---") for line in tests.splitlines()):
        return "the change to the test files removes lines, it may only add some"
    return ""


def write_probe(target: str, program: str, source: str, probes: Path) -> None:
    """The target's probes with the new loop in place of program. Only the new loop is built: the ROS target has several
    programs, each with one add_probe call."""
    shutil.copytree(HERE / target / "probes", probes, dirs_exist_ok=True)
    cmake = (probes / "CMakeLists.txt").read_text()
    cmake = re.sub(rf"(?m)^add_probe\((?!{program}\b)\w+[^)]*\)\n", "", cmake)
    (probes / "CMakeLists.txt").write_text(re.sub(rf"\b{program}\b", "feature_probe", cmake))
    for old in (probes / "src").glob("*.cpp"):
        old.unlink()
    (probes / "src" / "feature_probe.cpp").write_text(source)


def write_task(unit: Path, name: str, patch: str, out: Path) -> None:
    """The task folder that evaluate.sh scores. With a maintainer's fix the start state is the author's change (base.diff)
    and the reference its reverse."""
    library, tests, own = parts(patch)
    meta = json.loads((unit / "task.json").read_text())
    write_probe(meta["target"], meta.pop("probe"), own[PROBE], out / "probes")
    meta.pop("taken")
    meta.pop("note", None)
    (out / "tests.diff").write_text(tests)
    (out / "issue.md").write_text(own[ISSUE].strip() + "\n")
    paths = CHANGED_FILE.findall(library)
    meta |= {"id": name, "kind": "remediate", "track": 1, "origin": "report", "issue": "issue.md", "files": paths,
             "probes": [["feature_probe", "report", "200"]]}
    if (unit / "fix.diff").exists():
        today = read_files(meta["image"], meta["repo"], paths)
        before = patched(today, library)
        (out / "base.diff").write_text(library)
        (out / "reference.diff").write_text("".join(file_patch(p, before[p], today[p]) for p in paths))
        meta["base_patch"] = "base.diff"
    else:
        (out / "reference.diff").write_text(library)
    (out / "task.json").write_text(json.dumps(meta, indent=2) + "\n")


class TemplateAssignment(Solve):
    """Prepare a task: change the library and its tests, and fill in the templates of the loop and the text."""

    last: tuple[str, bool, RepoVerdict] | None = None  # the patch of the last check, if both states are right, its verdict

    def fill(self, root: Path) -> None:
        super().fill(root)
        for name, text in TEMPLATES.items():
            (root / name).parent.mkdir(exist_ok=True)
            (root / name).write_text(text)
        shutil.copytree(HERE / self.meta["target"] / "probes", root / EXAMPLES)

    def verdict(self, patch: str) -> tuple[RepoVerdict, Path]:
        if self.last and self.last[0] == patch and self.last[1]:
            return self.last[2], self.logs
        return RepoVerdict(applied=0, build=0, F=0, R=0, Rplus=0, tests="", logs=""), self.logs


class WriteReport(TemplateAssignment):
    @property
    def system(self) -> str:
        return SYSTEM.replace("{way}", FIXED if (self.task_dir / "fix.diff").exists() else OPEN)

    def prompt(self) -> str:
        programs = ", ".join(f"`{regex}` of `{package}`" for package, regex in self.meta["tests"])
        files = " and ".join(f"`{name}`" for name in self.meta["files"])
        fix = self.task_dir / "fix.diff"
        way = (f"This is the maintainer's change:\n\n```diff\n{fix.read_text().strip()}\n```\n\nThe places are in {files}."
               if fix.exists() else f"Look at {files} and at what they call. These problems are taken, so find another "
                                    f"one: {'; '.join(self.meta['taken'])}.")
        note = f" {self.meta['note']}" if "note" in self.meta else ""
        return (f"{way}{note} Only the test programs whose ctest name matches {programs} are built and run, so put your test "
                f"cases there. The loop links to what `{EXAMPLES}/src/{self.meta['probe']}.cpp` links to.")

    def states(self, patch: str, log: Path) -> tuple[tuple[RepoVerdict, Path], tuple[RepoVerdict, Path]]:
        """The verdicts on the start state and on the reference."""
        task = log / "task"
        shutil.rmtree(task, ignore_errors=True)
        task.mkdir(parents=True)
        write_task(self.task_dir, self.name, patch, task)
        with ThreadPoolExecutor(2) as pool:
            start = pool.submit(score, task, "", log / "start", self.slots)
            reference = pool.submit(score, task, (task / "reference.diff").read_text(), log / "reference", self.slots)
            return (start.result(), log / "start"), (reference.result(), log / "reference")

    def check(self, patch: str) -> str:
        if wrong := wrong_parts(*parts(patch)):
            return f"error: {wrong}"
        self.checks += 1
        (start, start_log), (reference, reference_log) = self.states(patch, self.logs / f"check_{self.checks}")
        self.last = patch, start.F == 1 and not start.solved and reference.solved, reference
        problem = feedback(start, start_log)
        if start.solved:
            problem += " So this state shows no problem yet."
        names = ("With your change (the state the engineers get)", "Today's code (the solution)") if (
            self.task_dir / "fix.diff").exists() else ("Today's code (the state the engineers get)",
                                                       "With your change (the solution)")
        return f"{names[0]}: {problem}\n\n{names[1]}: {feedback(reference, reference_log)}"


def check_sessions(args: argparse.Namespace) -> None:
    slots = threading.Semaphore(args.jobs)

    def one(path: Path) -> None:
        session = Session.model_validate_json(path.read_text())
        unit, name = args.units / path.parent.name, f"{path.parent.name}.report{session.seed}"
        logs = (path.parent / f"verify_{session.seed}").resolve()
        shutil.rmtree(logs, ignore_errors=True)
        task = logs / "task"
        task.mkdir(parents=True)
        v = Verification(parts=wrong_parts(*parts(session.patch)), passes=0, passes_without=False, caught=0, planted=0,
                         missed=[])
        start = None
        if not v.parts:
            write_task(unit, name, session.patch, task)
            meta = json.loads((task / "task.json").read_text())
            reference = (task / "reference.diff").read_text()
            with ThreadPoolExecutor(8) as pool:
                start = score(task, "", logs / "start", slots)
                v.passes = sum(pool.map(lambda k: score(task, reference, logs / f"reference_{k}", slots).solved,
                                        range(REPEATS)))
                if start.F == 1 and not start.solved and v.passes == REPEATS:
                    old = read_files(meta["image"], meta["repo"], meta["files"])
                    base = patched(old, (task / "base.diff").read_text()) if "base_patch" in meta else old
                    mistakes = planted(meta, reference, name, base, AROUND)
                    notice(v, task, mistakes, logs, slots, pool)
        (path.parent / f"verification_{session.seed}.json").write_text(v.model_dump_json(indent=1))
        if v.kept:
            if start.R == 1:
                (task / "task.json").write_text(json.dumps(meta | {"kind": "harden"}, indent=2) + "\n")
            shutil.copytree(task, args.tasks / name, dirs_exist_ok=True)
        state = f"start state F={start.F} R={start.R} R+={start.Rplus}" if start else v.parts
        print(f"{name}: {'kept' if v.kept else 'dropped'}, {state}, the reference passes {v.passes} of {REPEATS}, the "
              f"tests notice {v.caught} of {v.planted} planted mistakes", flush=True)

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
    run_sessions(args, endpoint(w, args), {f.name: partial(WriteReport, f) for f in folders})


if __name__ == "__main__":
    main()
