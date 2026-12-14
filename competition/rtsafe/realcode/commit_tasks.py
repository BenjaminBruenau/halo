"""Tasks from single changes in the history of a real library. The start state is the library right before the change, the
reference is the maintainers' change and the hidden tests are the ones that came with it, so people wrote everything that
decides whether an answer is right. maintainer_features.py takes a feature out of today's code with an agent. Here git does
it, so a change can be large and old code around it stays as it was.

A strong model writes only the text of the task and the real-time loop that calls the new code, in single answers. Nothing
it writes is believed: the maintainers' code has to pass the tests and to run the loop without an allocation or a lock in
every repeat, the library before the change has to fail them, and every new name the tests use has to stand in the text.
What is wrong goes back to the model, ATTEMPTS times at most. Take a model that is not compared on the tasks.

From the repository root, on the host with git, Docker and the openai package:
    python -m competition.rtsafe.realcode.commit_tasks cut --clone <git clone> --plan <plan.json> --units <dir>
    python -m competition.rtsafe.realcode.commit_tasks write --units <dir> --out <dir> --tasks <dir>/tasks --model <model> ...

plan.json holds library (the folders an answer may change), leave (paths to leave as they are in the image, such as
manuals), task (the fields every task.json gets: image, target, repo, package, rebuild, tests, probe) and changes (name of
the task: {"commit": ...} with fields of its own for task.json). Optional:
    pinned      the commit in the image. Without it every change has an image of its own, with the change's commit as tag
                and the library as it was right before the change.
    test_files  a regex for the tests, if the library keeps them beside its code
    prepared    a regex for files that the start state already has from the change, such as build files and messages
    note        in task or in a change: sentences for the author of the text
    like_test   in a change: the test program whose flags and libraries the loop gets (see the target's probes)
    new_programs  in a change: test programs that come with it but are built from older test files
"""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from competition.rtsafe.eval.endpoint import Endpoint, add_endpoint_options, endpoint
from competition.rtsafe.realcode.feature_checks import GIVEAWAY, REPEATS, Verification, notice, planted
from competition.rtsafe.realcode.maintainer_features import CODE, REQUEST
from competition.rtsafe.realcode.report_writer import write_probe
from competition.rtsafe.realcode.task_score import feedback, score, without_probes

HERE = Path(__file__).resolve().parent
ATTEMPTS = 4
MAX_TOKENS = 49152
PLACEHOLDER = "\n"  # an answer cannot add files, so the files the change adds are there and empty
NAME = re.compile(r"\b[A-Za-z_]\w{2,}\b")
PARTS = re.compile(r"(?s)=== issue\.md ===\n(.*?)\n=== feature_probe\.cpp ===\n(.*?)\n=== end ===")
SYSTEM = """You prepare programming tasks for engineers from changes that the maintainers of a real C++ library made. The
repository is {repo}. The user shows one change, with its tests. An engineer gets the library as it was right before the
change and your text, and writes the change again. The maintainers' own tests judge what the engineer writes. Files that the
change adds are already there and empty, files cannot be added otherwise.

Write two parts.
1. issue.md: the text the engineers get, as a maintainer would ask for the change. What it does and why a user wants it.
Then everything the tests need that a reader cannot find in the code before the change: the file and the exact signature of
every new or changed function, class, member, constructor and constant that the tests use, parameters with their type,
order and default, names and defaults of new configuration fields, return values, exceptions with their type, and the result
in every special case that the tests check. An engineer who reads only this text and the old code must be able to pass the
tests. Say what the change does, never how it is written. Do not mention the tests, this exercise, the loop or the commit.
Do not mention real time, memory, allocation, locks or output either, apart from names in the code: every text gets the
same sentence about them at its end. Markdown with headings, no diff.
2. feature_probe.cpp: a program with the loop that runs the new code in every cycle, as a user of the library would, with
input that changes from cycle to cycle. Follow the example program closely: the same headers for the report, hooks,
warm-up and run_cycles, and the arguments <name> <cycles>. Its cycles have to reach every branch of the new code that a
normal cycle can take, with sizes larger than in the tests. What a user calls at set-up, such as loading and resizing,
stays outside the guarded cycle. Each cycle also checks its results and returns false if one is wrong: work out the
expected values from the rules in your text before the guarded cycles, with code of your own and never with the new code
itself. Where exact values would mean to write the whole library again, check a rule that a wrong answer breaks. The
guarded cycle itself must not allocate, lock or print.

Answer in exactly this form, without fences around the parts:

=== issue.md ===
<the text>
=== feature_probe.cpp ===
<the program>
=== end ==="""


def git(clone: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(clone), *args], check=True, capture_output=True, text=True).stdout


def without_new_tests(cmake: str, folder: Path, status: dict[str, str], tests: list[str], programs: list[str]) -> str:
    """A CMakeLists.txt of the change without the tests which the change adds: without the whole call that names one, or
    without its line if the call also names test files that were there before. `programs` are new test programs that are
    built from older test files, their calls go as well."""
    def shorter(call: re.Match[str], called: str) -> str:
        rest = re.sub(rf"(?m)^.*\b{re.escape(called)}\b.*\n", "", call[0])
        return rest if rest.rstrip().endswith(")") and re.search(r"\.(cpp|c)\b", rest) else ""

    for path in (Path(p) for p in tests if status[p] == "A"):
        called = path.parent.name if path.name == "CMakeLists.txt" else path.name
        if path.is_relative_to(folder):
            cmake = re.sub(rf"(?m)^[ \t]*\w+\([^()]*\b{re.escape(called)}\b[^()]*\)\n?",
                           lambda call, called=called: shorter(call, called), cmake)
    for program in programs:
        cmake = re.sub(rf"(?m)^[ \t]*\w+\(\s*{re.escape(program)}\b[^()]*\)\n?", "", cmake)
    return cmake


def cut(args: argparse.Namespace) -> None:
    """Writes one unit for each change: base.diff from the image's commit to the state before the change, reference.diff
    with the maintainers' change of the library, and tests.diff with the rest of it."""
    plan = json.loads(args.plan.read_text())
    is_test, is_prepared = (re.compile(plan.get(key, r"(?!)")).search for key in ("test_files", "prepared"))
    leave = [f":(exclude){p}" for p in plan["leave"]]
    for name, change in plan["changes"].items():
        commit = change["commit"]
        options = ["diff", "--no-renames", "--no-color"]
        status = dict(reversed(line.split("\t")) for line in git(args.clone, *options, "--name-status", f"{commit}~1", commit,
                                                                 "--", ".", *leave).splitlines())
        tests = [p for p in status if is_test(p) or not p.startswith(tuple(f"{folder}/" for folder in plan["library"]))]
        prepared = [p for p in status if is_prepared(p) and not is_test(p)]
        files = [p for p in status if p not in tests and p not in prepared]
        tests = [p for p in tests if p not in prepared]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            git(args.clone, "worktree", "add", "--quiet", "--detach", str(work), f"{commit}~1")
            for path in prepared:
                git(work, *(["rm", "--quiet", path] if status[path] == "D" else ["checkout", "--quiet", commit, "--", path]))
                if path.endswith("CMakeLists.txt"):
                    (work / path).write_text(without_new_tests((work / path).read_text(), Path(path).parent, status, tests,
                                                                   change.get("new_programs", [])))
            for path in files:
                if status[path] == "A":
                    (work / path).parent.mkdir(parents=True, exist_ok=True)
                    (work / path).write_text(PLACEHOLDER)
            git(work, "add", "-A")
            start = git(work, "write-tree").strip()
            git(args.clone, "worktree", "remove", "--force", str(work))
        unit = args.units / name
        unit.mkdir(parents=True, exist_ok=True)
        reference = git(args.clone, *options, start, commit, "--", *files)
        pinned = plan.get("pinned", f"{commit}~1")
        (unit / "base.diff").write_text(git(args.clone, *options, "--binary", pinned, start, "--", ".", *leave))
        (unit / "reference.diff").write_text(reference)
        (unit / "tests.diff").write_text(git(args.clone, *options, "--binary", start, commit, "--", ".", *leave,
                                             *(f":(exclude){p}" for p in files)))
        (unit / "before.json").write_text(json.dumps({p: git(args.clone, "show", f"{start}:{p}") for p in files}))
        (unit / "after.json").write_text(json.dumps({p: git(args.clone, "show", f"{commit}:{p}") for p in files
                                                     if status[p] != "D"}))
        old = git(args.clone, "grep", "-hIoE", "-e", "[A-Za-z_][A-Za-z0-9_]{2,}", start, "--", *plan["library"])
        (unit / "old_names.json").write_text(json.dumps(sorted(set(old.split()))))
        date = git(args.clone, "log", "-1", "--format=%cs", commit).strip()
        meta = plan["task"] | change | {"files": files, "changed_on": date}
        if "pinned" not in plan:
            meta["image"] += f":{commit}"
        (unit / "task.json").write_text(json.dumps(meta, indent=2))
        added = sum(line.startswith("+") for line in reference.splitlines()) - len(files)
        print(f"{name}: {commit} of {date}, {len(files)} library files, {added} new lines")


def missing_names(unit: Path, issue: str) -> list[str]:
    """Names of the change that its tests use, that the old library does not have and that the text does not give."""
    def added(diff: str) -> set[str]:
        lines = [line[1:] for line in (unit / diff).read_text().splitlines() if line.startswith("+")]
        return set(NAME.findall("\n".join(re.sub(r"//.*", "", line) for line in lines)))
    known = set(json.loads((unit / "old_names.json").read_text())) | set(NAME.findall(issue))
    return sorted((added("tests.diff") & added("reference.diff")) - known)


def write_task(unit: Path, name: str, issue: str, probe: str, out: Path) -> None:
    out.mkdir(parents=True)
    meta = json.loads((unit / "task.json").read_text())
    write_probe(meta["target"], meta.pop("probe"), probe, out / "probes")
    for key in ("note", "new_programs"):
        meta.pop(key, None)
    if "like_test" in meta:
        (out / "probes" / "like_test.txt").write_text(meta.pop("like_test") + "\n")
    for part in ("base.diff", "reference.diff", "tests.diff"):
        shutil.copy(unit / part, out / part)
    (out / "issue.md").write_text(f"{issue.strip()}\n\n{REQUEST}\n")
    meta |= {"id": name, "kind": "feature", "track": 1, "origin": "maintainers' commits", "issue": "issue.md",
             "probes": [["feature_probe", "feature", "200"]]}
    if (unit / "base.diff").read_text():
        meta["base_patch"] = "base.diff"
    (out / "task.json").write_text(json.dumps(meta, indent=2) + "\n")


def prompt(unit: Path) -> str:
    meta, after = json.loads((unit / "task.json").read_text()), json.loads((unit / "after.json").read_text())
    example = (HERE / meta["target"] / "probes" / "src" / f"{meta['probe']}.cpp").read_text()
    headers = "\n\n".join(f"{p} after the change\n```cpp\n{text}```" for p, text in after.items() if p.endswith((".h", ".hpp")))
    note = f"\n\n{meta['note']}" if "note" in meta else ""
    return (f"The change to the library:\n\n```diff\n{(unit / 'reference.diff').read_text()}```\n\nIts tests:\n\n```diff\n"
            f"{(unit / 'tests.diff').read_text()}```\n\n{headers}\n\nThe example program of a loop, for the library after the "
            f"change unless its interface changed:\n```cpp\n{example}```{note}\n\nissue.md is searched for these words first, outside "
            "of code: real time, allocate, allocation, heap, malloc, lock, locking, mutex, lock-free, wait-free. A text with one "
            "of them is thrown away, also when the maintainers' comments use them. The sentence about the loop is added later.")


def wrong(unit: Path, parts: re.Match | None) -> str:
    """What can be seen in an answer without a build."""
    if parts is None:
        return "The answer does not have the two parts in the form that was asked for."
    if said := sorted({m[0].lower() for m in GIVEAWAY.finditer(CODE.sub("", parts[1]))}):
        return f"issue.md must not mention {', '.join(said)}."
    if names := missing_names(unit, parts[1]):
        return ("The tests use these names of the change, and neither the old library nor issue.md has them. Say in issue.md "
                f"what they are: {', '.join(names)}")
    return ""


def write(args: argparse.Namespace, model: Endpoint) -> None:
    slots = threading.Semaphore(args.jobs)

    def one(unit: Path) -> None:
        name, out = f"{unit.name}.commit0", (args.out / unit.name).resolve()
        if (out / "verification.json").exists():
            return
        repo = json.loads((unit / "task.json").read_text())["repo"]
        messages = [{"role": "system", "content": SYSTEM.format(repo=repo)}, {"role": "user", "content": prompt(unit)}]
        for attempt in range(ATTEMPTS):
            logs = out / f"attempt_{attempt}"
            shutil.rmtree(logs, ignore_errors=True)
            logs.mkdir(parents=True)
            reply = model.ask(messages, attempt, f"commits/{unit.name}", MAX_TOKENS).reply
            (logs / "reply.md").write_text(reply)
            parts = PARTS.search(reply)
            said = wrong(unit, parts)
            if not said:
                task = logs / "task"
                write_task(unit, name, parts[1], parts[2], task)
                reference = (task / "reference.diff").read_text()
                verdict = score(task, reference, logs / "reference", slots)
                said = "" if verdict.solved else ("The maintainers' code does not pass with your loop, and the mistake is in "
                                                  f"the loop:\n\n{feedback(verdict, logs / 'reference')}")
            print(f"{name} attempt {attempt}: {said[:300] or 'works'}", flush=True)
            if not said:
                break
            messages += [{"role": "assistant", "content": parts[0] if parts else reply[-4000:]},
                         {"role": "user", "content": f"{said}\n\nWrite both parts again, complete and in the same form."}]
        else:
            return
        with ThreadPoolExecutor(8) as pool:
            start = pool.submit(score, without_probes(task, logs / "visible", "tests.diff"), "", logs / "start", slots)
            hidden = pool.submit(score, without_probes(task, logs / "hidden"), "", logs / "start_hidden", slots)
            passes = 1 + sum(pool.map(lambda k: score(task, reference, logs / f"reference_{k}", slots).solved,
                                      range(1, REPEATS)))
            v = Verification(parts="" if start.result().F else "the library before the change fails its own tests",
                             passes=passes, passes_without=hidden.result().F == 1, caught=0, planted=0, missed=[])
            if not v.parts and passes == REPEATS and not v.passes_without:
                meta, before = json.loads((task / "task.json").read_text()), json.loads((unit / "before.json").read_text())
                notice(v, task, planted(meta, reference, name, before), logs, slots, pool)
        (out / "verification.json").write_text(v.model_dump_json(indent=1))
        if v.kept:
            shutil.copytree(task, args.tasks / name, dirs_exist_ok=True)
        print(f"{name}: {'kept' if v.kept else 'dropped'}{', ' + v.parts if v.parts else ''}, the maintainers' code passes "
              f"{v.passes} of {REPEATS}{', their tests pass without it' * v.passes_without}, their tests notice {v.caught} of "
              f"{v.planted} planted mistakes", flush=True)

    units = [p.parent for p in sorted(args.units.glob("*/task.json")) if re.search(args.match, p.parent.name)]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, units))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cut")
    c.add_argument("--clone", type=Path, required=True)
    c.add_argument("--plan", type=Path, required=True)
    w = sub.add_parser("write")
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--tasks", type=Path, required=True, help="the tasks/ folder that gets the tasks that pass")
    w.add_argument("--match", default="", help="only units whose name this regex finds")
    w.add_argument("--workers", type=int, default=4)
    w.add_argument("--jobs", type=int, default=4, help="builds at once")
    add_endpoint_options(w)
    for p in (c, w):
        p.add_argument("--units", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "cut":
        cut(args)
    else:
        write(args, endpoint(w, args))


if __name__ == "__main__":
    main()
