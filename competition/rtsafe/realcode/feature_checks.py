"""Feature tasks (feature_writer.py): what their parts have to look like, how they become a task, and the check that keeps
or drops one, without any model.

    python3 -m competition.rtsafe.realcode.feature_checks --units <dir> --sessions <dir> --tasks <dir> [--jobs 6]

It reads the sessions of feature_writer.py and keeps a feature if

- the author's code passes its tests and is clean in the probe, three times in a row,
- the library without the feature does not,
- the tests catch most of the mistakes that fixed rules plant in the new code (bug_tasks.py's, and a missing statement),

and writes it to --tasks as a task: issue.md, reference.diff, tests.diff and probes/. A session that has a
verification is skipped. Two things are measured afterwards with other models. Whether the text says enough to solve
it: somebody who sees only the text and the files has to pass the hidden tests. Whether the real-time rule matters:
without its sentence in the text, answers that pass the tests should allocate or lock.
"""

import argparse
import json
import random
import re
import shutil
import tempfile
import threading
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.eval.repo_tasks import apply_patch, file_patch, read_files
from competition.rtsafe.realcode.bug_tasks import REALTIME_RULE, RULES, changes
from competition.rtsafe.realcode.task_score import score

HERE = Path(__file__).resolve().parent
REPEATS = 3
MAX_MUTANTS = 12
MIN_CAUGHT, MIN_PLANTED = 0.7, 3
# A limit that moves from < to <= changes nothing where both sides of it agree, so it says little about the tests.
MISTAKES = tuple(r for r in RULES if r != "boundary")
# Nor does the default value of a data member, such as "std::size_t count_ = 0;" or "double limit {0.9};": the set-up
# mostly overwrites it.
MEMBER_DEFAULT = re.compile(r"\s*(?!return\b|const\b|constexpr\b)\w[\w:<>,*& ]*\s(\w+_\s*[={][^;]*|\w+\s*\{[-+\w.]*\});")
# A number between angle brackets is mostly a size, and one more element than needed changes nothing.
IN_BRACKETS = re.compile(r"<[^<>;]*\Z")
# A line that only changes something: an assignment, a step or a call. reserve() changes no result.
STATEMENT = re.compile(r"\s+(?!return\b|throw\b|using\b|static_assert\b)(?:(?:\+\+|--)\w+|[\w.:\[\]>-]+(?: [-+*/|&]?= .*|\+\+|--|\([^{]*\)));\s*$")
# A build file goes with the tests: nobody can add files in a task, so a change to it only builds or links a test.
TEST_FILE = re.compile(r"(^|/)(tests?/|CMakeLists\.txt$)")
BLOCK = re.compile(r"(?m)^(?=diff --git )")
CHANGED_FILE = re.compile(r"diff --git a/(\S+)")
# What a task's text must not talk about: write_task adds one sentence about it to every task.
GIVEAWAY = re.compile(r"(?i)\b(allocat\w*|heap|malloc|real-?time|mutex\w*|locks?|lock-?free|locking|wait-?free)\b")
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)")
ISSUE, PROBE = "realtime/issue.md", "realtime/feature_probe.cpp"
TODO = "TODO"
TEMPLATES = {
    ISSUE: f"{TODO}: the text of the task.\n",
    PROBE: f"""// Runs the new feature in guarded real-time cycles.   feature_probe <name> <cycles>
#include <cstdlib>
#include <functional>

#include "rtswe_eval/probe_report.hpp"
// {TODO}: include what the feature needs.

int main(int argc, char ** argv)
{{
  if (argc != 3) {{return 2;}}
  const int cycles = std::atoi(argv[2]);
  // {TODO}: create the objects here and size their buffers. Allocating is fine here.

  const std::function<void(int)> before = [&](int k) {{
    // {TODO}: give cycle k its inputs, outside the guard. Let them vary, so that every branch of the feature runs.
  }};
  const auto cycle = [&](int k) {{
    // {TODO}: call the feature as a control loop or an audio callback would. Return false if the result is not finite.
    return true;
  }};

  rtswe_eval::install_hooks();
  for (int k = 0; k < 3; ++k) {{
    before(k);
    if (!cycle(k)) {{return 1;}}
  }}
  rtswe_eval::print(rtswe_eval::run_cycles(argv[1], "new feature", cycles, cycle, before));
  return 0;
}}
""",
}


class Verification(BaseModel):
    parts: str  # what is wrong with the four parts, empty if nothing
    passes: int  # of REPEATS runs of the author's code
    passes_without: bool  # the tests pass without the feature
    caught: int
    planted: int  # mistakes in the new code that still build
    missed: list[str]  # the planted mistakes that the tests do not notice, as patches of the author's code
    harmless: int = 0  # of them, how many change nothing a user could see. Whoever reads them enters the number

    @property
    def works(self) -> bool:
        return not self.parts and self.passes == REPEATS and not self.passes_without and self.planted >= MIN_PLANTED

    @property
    def kept(self) -> bool:
        return self.works and self.caught / (self.planted - self.harmless) >= MIN_CAUGHT

    @property
    def weak(self) -> bool:
        """Only the tests are not good enough."""
        return self.works and not self.kept


def split(patch: str) -> tuple[str, str, dict[str, str]]:
    """(the library's changes, the tests' changes, the author's versions of the templates)."""
    library, tests, own = [], [], []
    for block in BLOCK.split(patch):
        if m := CHANGED_FILE.match(block):
            (own if m[1] in TEMPLATES else tests if TEST_FILE.search(m[1]) else library).append(block)
    return "".join(library), "".join(tests), patched(TEMPLATES, "".join(own))


def patched(files: dict[str, str], patch: str) -> dict[str, str]:
    if not patch:
        return files
    with tempfile.NamedTemporaryFile("w", suffix=".diff") as f:
        f.write(patch)
        f.flush()
        return apply_patch(files, Path(f.name))


def wrong_parts(library: str, tests: str, own: dict[str, str], files: list[str]) -> str:
    """What the author still has to do before the parts can be checked. files: the ones the feature has to change."""
    todo = [name for name, text in own.items() if TODO in text]
    if todo:
        return f"{' and '.join(todo)} still {'hold' if len(todo) > 1 else 'holds'} a {TODO}"
    if said := sorted({m[0].lower() for m in GIVEAWAY.finditer(own[ISSUE])}):
        return f"{ISSUE} must not mention {', '.join(said)}: every text gets the same sentence about that at its end"
    if not library:
        return "the library has no new feature yet"
    if len(files) > 1 and (same := [name for name in files if name not in CHANGED_FILE.findall(library)]):
        return f"the feature does not change {' and '.join(same)} yet"
    if not tests:
        return "there are no test cases for the feature yet"
    if any(line.startswith("-") and not line.startswith("---") for line in tests.splitlines()):
        return "the change to the test files removes lines, it may only add some"
    return ""


def write_task(unit: Path, name: str, patch: str, out: Path) -> None:
    """The task folder of a feature: what evaluate.sh scores, with the author's library change as the reference."""
    library, tests, own = split(patch)
    meta = json.loads((unit / "task.json").read_text())
    probes, program = out / "probes", meta.pop("probe")
    meta.pop("taken")
    shutil.copytree(HERE / meta["target"] / "probes", probes, dirs_exist_ok=True)
    (probes / "src" / f"{program}.cpp").unlink()
    (probes / "src" / "feature_probe.cpp").write_text(own[PROBE])
    cmake = (probes / "CMakeLists.txt").read_text()
    (probes / "CMakeLists.txt").write_text(re.sub(rf"\b{program}\b", "feature_probe", cmake))
    (out / "reference.diff").write_text(library)
    (out / "tests.diff").write_text(tests)
    (out / "issue.md").write_text(f"{own[ISSUE].strip()}\n\nThe new code runs in every cycle of a real-time loop. "
                                  f"{REALTIME_RULE}\n")
    files = list(dict.fromkeys([*meta["files"], *CHANGED_FILE.findall(library)]))
    (out / "task.json").write_text(json.dumps(meta | {
        "id": name, "kind": "feature", "track": 1, "origin": "written", "issue": "issue.md", "files": files,
        "probes": [["feature_probe", "feature", "200"]]}, indent=2))


def planted(meta: dict, library: str, seed: str, start: dict[str, str] | None = None, around: int = 0) -> list[str]:
    """Copies of the library's change, each with one mistake in a line the change added, or without one statement. start
    holds the files in the state the change applies to, if that is not the image's. around also takes that many lines
    before and after each changed place: a fix of existing code often adds two lines, and a rewrite can break the rest."""
    paths = CHANGED_FILE.findall(library)
    old = start or read_files(meta["image"], meta["repo"], paths)
    new = patched(old, library)
    rng, out = random.Random(seed), []
    for block in filter(None, BLOCK.split(library)):
        path = CHANGED_FILE.match(block)[1]
        starts = [0]
        for line in new[path].splitlines(keepends=True):
            starts.append(starts[-1] + len(line))
        added, at = [], 0
        for line in block.splitlines():
            if m := HUNK.match(line):
                at = int(m[1])
            elif line.startswith("+") and not line.startswith("+++"):
                if not MEMBER_DEFAULT.match(line[1:]):
                    added.append(at)
                at += 1
            elif line.startswith(" "):
                at += 1
            elif line.startswith("-") and not line.startswith("---") and around:
                added.append(at)
        if around:
            added = sorted({n for a in added for n in range(max(1, a - around), min(len(starts) - 1, a + around) + 1)})
        edits = [(a, b, text) for first, last in runs(added)
                 for _, a, b, text in changes(new[path], starts[first - 1], starts[last], rng, MAX_MUTANTS, MISTAKES)]
        lines = [(starts[n - 1], starts[n]) for n in added]
        edits += [(a, b, "") for a, b in lines if STATEMENT.match(new[path][a:b]) and "reserve(" not in new[path][a:b]]
        for a, b, text in edits:
            if text and IN_BRACKETS.search(new[path], starts[bisect_right(starts, a) - 1], a) and re.match(r"[\w, ]*>", new[path][b:]):
                continue
            mutated = new | {path: new[path][:a] + text + new[path][b:]}
            out.append("".join(file_patch(p, old[p], mutated[p]) for p in paths))
    return rng.sample(out, min(MAX_MUTANTS, len(out)))


def runs(numbers: list[int]) -> list[tuple[int, int]]:
    """The first and last number of each unbroken run."""
    out: list[tuple[int, int]] = []
    for n in numbers:
        out[-1:] = [(out[-1][0], n)] if out and out[-1][1] == n - 1 else [*out[-1:], (n, n)]
    return out


def notice(v: Verification, task: Path, mistakes: list[str], logs: Path, slots: threading.Semaphore,
           pool: ThreadPoolExecutor) -> None:
    """Score each planted mistake and note in v which ones neither the tests nor the results in the loop give away."""
    seen = list(pool.map(lambda k: score(task, mistakes[k], logs / f"mistake_{k}", slots), range(len(mistakes))))
    v.planted = sum(r.build for r in seen)
    v.missed = [m for m, r in zip(mistakes, seen, strict=True) if r.build and r.F == 1]
    v.caught = v.planted - len(v.missed)


def sessions_to_check(sessions: Path, match: str) -> list[Path]:
    """The sessions of the units whose name match finds and that have no verification yet."""
    return [p for p in sorted(sessions.glob("*/session_*.json")) if re.search(match, p.parent.name)
            and not p.with_name(p.name.replace("session", "verification")).exists()]


def verify(args: argparse.Namespace) -> None:
    slots = threading.Semaphore(args.jobs)

    def one(path: Path) -> None:
        session = json.loads(path.read_text())
        seed, patch = session["seed"], session["patch"]
        unit, name = args.units / path.parent.name, f"{path.parent.name}.feature{seed}"
        unit_files = json.loads((unit / "task.json").read_text())["files"]
        logs = (path.parent / f"verify_{seed}").resolve()
        shutil.rmtree(logs, ignore_errors=True)
        task = logs / "task"
        task.mkdir(parents=True)
        library, tests, own = split(patch)
        v = Verification(parts=wrong_parts(library, tests, own, unit_files), passes=0, passes_without=False, caught=0, planted=0,
                         missed=[])
        if not v.parts:
            write_task(unit, name, patch, task)
            with ThreadPoolExecutor(8) as pool:
                v.passes = sum(pool.map(lambda k: score(task, library, logs / f"author_{k}", slots).solved,
                                        range(REPEATS)))
                v.passes_without = score(task, "", logs / "without", slots).F == 1
                if v.passes == REPEATS and not v.passes_without:
                    mistakes = planted(json.loads((task / "task.json").read_text()), library, name)
                    notice(v, task, mistakes, logs, slots, pool)
        (path.parent / f"verification_{seed}.json").write_text(v.model_dump_json(indent=1))
        if v.kept:
            shutil.copytree(task, args.tasks / name, dirs_exist_ok=True)
        print(f"{name}: {'kept' if v.kept else 'dropped'}{', ' + v.parts if v.parts else ''}, the author's code passes "
              f"{v.passes} of {REPEATS}, the tests notice {v.caught} of {v.planted} planted mistakes", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(one, sessions_to_check(args.sessions, args.match)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--units", type=Path, required=True)
    parser.add_argument("--sessions", type=Path, required=True, help="the output folder of feature_writer.py")
    parser.add_argument("--tasks", type=Path, required=True, help="the tasks/ folder that gets the kept features")
    parser.add_argument("--match", default="", help="only units whose name this regex finds")
    parser.add_argument("--jobs", type=int, default=6, help="builds at once")
    verify(parser.parse_args())


if __name__ == "__main__":
    main()
