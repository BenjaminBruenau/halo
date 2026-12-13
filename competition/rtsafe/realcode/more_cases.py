"""More test cases for checked tasks whose tests miss too many planted mistakes. Maintainers test what they worried about,
and a task needs tests that notice when an answer breaks something else. A strong model sees the right code, the test
files and the mistakes that nothing noticed, and adds cases. The existing cases stay as they are.

The cases are measured, not believed: the right code has to pass them three times, and every mistake that was missed is
scored again. Cases that fail on the right code go back to the model with what failed, when ask runs again, up to
ROUNDS times. A task is kept by the same rule as before, and its task.json says what was added and how many mistakes the
tests noticed without the added cases.

From the repository root, on the host with the openai package, then with Docker:
    python -m competition.rtsafe.realcode.more_cases ask --checked <dir> --out <dir> --model <model> ...
    python -m competition.rtsafe.realcode.more_cases check --checked <dir> --answers <dir> --tasks <dir>/tasks [--jobs 6]

--checked is the output folder of a checking tool (report_writer.py, maintainer_features.py, hidden_causes.py): it holds
<unit>/verification_<seed>.json and the task beside it. The test files are the ones that the task changes, or test_files
in its task.json.
"""

import argparse
import json
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

from competition.rtsafe.eval.endpoint import Endpoint, add_endpoint_options, endpoint
from competition.rtsafe.eval.repo_files_eval import EDIT_FORM, apply_edits, parse_edits
from competition.rtsafe.eval.repo_tasks import file_patch, read_files
from competition.rtsafe.realcode.feature_checks import CHANGED_FILE, REPEATS, TEST_FILE, Verification, patched
from competition.rtsafe.realcode.task_score import broken, score

MAX_TOKENS, ROUNDS = 49152, 3
CASE = re.compile(r"""(?m)^\+(?:TEST(?:_F|_P)?\((\w+, \w+)\)|bool (\w+)\(\)|TEST_CASE\("([^"]+)")""")
SYSTEM = f"""You improve the tests of a C++ library. The repository is {{repo}}. You get code that is right, its test files and
a list of mistakes. Each mistake is shown as a change of the right code, and none of the tests notices it. Add test cases
so that the tests notice them.

- The code as you see it is right. Your cases pass on it every time, also on a slow and busy machine: no checks of how long
something takes, and waiting for another thread or a message always ends when it arrives, with a limit of several seconds.
- Check what a user of the library can see: results, states, messages, errors. Never check how the code does it, and nothing
about memory, locks or speed.
- Every listed mistake that a user could see gets noticed by at least one case. Leave out a mistake that changes nothing a
user could see, such as an assertion or a value that is overwritten before anybody reads it, and name it with the reason.
- Only add. Do not change or remove an existing case, do not add files, and call only what the library offers already.
- Follow the style of the test files. Where they list their cases in main, add yours there too.

Reply with one or two sentences per mistake, then the edits to the test files. {EDIT_FORM}

The SEARCH lines must match the file exactly, including indentation, and occur in it only once."""
AGAIN = """Your cases do not pass on the code as it is, which is right:

{feedback}

Correct your cases and reply with all edits again, against the test files as I gave them to you."""


class Cases(BaseModel):
    unit: str
    seed: int
    model: str
    reply: str
    tests: str  # the change from the tests of the image's code to the tests with the added cases
    names: list[str]
    errors: list[str]
    feedback: str = ""  # what failed on the right code
    rounds: int = 1


class Checked(NamedTuple):
    verification: Path
    task: Path

    @property
    def unit(self) -> str:
        return self.verification.parent.name

    @property
    def seed(self) -> int:
        return int(self.verification.stem.rpartition("_")[2])

    def result(self) -> Verification:
        return Verification.model_validate_json(self.verification.read_text())


def weak_tasks(folder: Path, match: str) -> list[Checked]:
    """The checked tasks of a folder whose only fault is that their tests miss too many mistakes."""
    found = []
    for path in sorted(folder.glob("*/verification_*.json")):
        tasks = [t for t in path.parent.glob(f"*_{path.stem.rpartition('_')[2]}/task") if (t / "task.json").exists()]
        if re.search(match, path.parent.name) and tasks:
            checked = Checked(path, tasks[0])
            if checked.result().weak:
                found.append(checked)
    return found


class Code(NamedTuple):
    today: dict[str, str]  # the image's files
    start: dict[str, str]  # with the task's base patch
    right: dict[str, str]
    tests: dict[str, str]  # the test files as the task has them


def read_code(task: Path, meta: dict) -> Code:
    base = (task / "base.diff").read_text() if "base_patch" in meta else ""
    reference = (task / "reference.diff").read_text()
    tests = (task / "tests.diff").read_text() if (task / "tests.diff").exists() else ""
    changed = [*CHANGED_FILE.findall(base + reference + tests), *meta.get("test_files", [])]
    today = read_files(meta["image"], meta["repo"], sorted(set(changed)))
    start = patched(today, base)
    end = patched(patched(start, reference), tests)
    sources = [p for p in today if not TEST_FILE.search(p)]
    return Code(today, start, {p: end[p] for p in sources},
                {p: end[p] for p in today if TEST_FILE.search(p) and p.endswith((".cpp", ".cc", ".hpp"))})


def ask(args: argparse.Namespace, model: Endpoint) -> None:
    def one(checked: Checked) -> None:
        out = args.out / checked.unit / f"cases_{checked.seed}.json"
        before = Cases.model_validate_json(out.read_text()) if out.exists() else None
        if before and (not (before.feedback or before.errors) or before.rounds == ROUNDS):
            return
        meta = json.loads((checked.task / "task.json").read_text())
        code = read_code(checked.task, meta)
        if not code.tests:
            raise ValueError(f"{checked.unit} changes no test file, so its task.json has to name some in test_files")
        mistakes = []
        for patch in checked.result().missed:
            wrong = patched(code.start, patch)
            mistakes.append("".join(file_patch(p, code.right[p], wrong[p]) for p in code.right if code.right[p] != wrong[p]))
        files = "\n\n".join(f"{path}\n```cpp\n{text.rstrip()}\n```" for path, text in (code.right | code.tests).items())
        listed = "\n\n".join(f"Mistake {k}:\n```diff\n{m.strip()}\n```" for k, m in enumerate(mistakes))
        programs = ", ".join(f"`{regex}` of `{package}`" for package, regex in meta["tests"])
        messages = [{"role": "system", "content": SYSTEM.format(repo=meta["repo"])},
                    {"role": "user", "content": f"Only the test programs whose ctest name matches {programs} are run.\n\n"
                                                f"Files:\n\n{files}\n\n{listed}"}]
        if before:
            failed = before.feedback or "The edits do not apply: " + "; ".join(before.errors)
            messages += [{"role": "assistant", "content": before.reply},
                         {"role": "user", "content": AGAIN.format(feedback=failed)}]
        reply = model.ask(messages, checked.seed, f"cases/{checked.unit}", MAX_TOKENS).reply
        new, errors, skipped = apply_edits(code.tests, parse_edits(reply))
        errors += [f"{path} is not a test file" for path in skipped]
        added = "".join(file_patch(p, code.tests[p], new[p]) for p in new if new[p] != code.tests[p])
        if any(line.startswith("-") and not line.startswith("---") and line[1:].strip() for line in added.splitlines()):
            errors.append("the change removes lines of the tests")
        cases = Cases(unit=checked.unit, seed=checked.seed, model=args.model, reply=reply, errors=errors,
                      tests="" if errors else "".join(file_patch(p, code.start[p], new[p]) for p in new if code.start[p] != new[p]),
                      names=["".join(name) for name in CASE.findall(added)], rounds=before.rounds + 1 if before else 1)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(cases.model_dump_json(indent=1))
        print(f"{checked.unit} seed {checked.seed}: {len(cases.names)} cases for {len(mistakes)} mistakes"
              + (f", failed: {'; '.join(errors)}" if errors else ""), flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, weak_tasks(args.checked, args.match)))


def check(args: argparse.Namespace) -> None:
    slots = threading.Semaphore(args.jobs)

    def one(checked: Checked) -> None:
        path = args.answers / checked.unit / f"cases_{checked.seed}.json"
        if not path.exists() or (done := path.with_name(f"result_{checked.seed}.json")).exists():
            return
        cases = Cases.model_validate_json(path.read_text())
        if cases.errors or cases.feedback:
            return
        before = checked.result()
        logs = path.with_name(f"check_{checked.seed}").resolve()
        shutil.rmtree(logs, ignore_errors=True)
        task = logs / "task"
        shutil.copytree(checked.task, task)
        others = [b for b in re.split(r"(?m)^(?=diff --git )", (task / "tests.diff").read_text()) if b and CHANGED_FILE.match(
            b)[1] not in CHANGED_FILE.findall(cases.tests)] if (task / "tests.diff").exists() else []
        (task / "tests.diff").write_text("".join(others) + cases.tests)
        reference = (task / "reference.diff").read_text()
        with ThreadPoolExecutor(8) as pool:
            runs = list(pool.map(lambda k: score(task, reference, logs / f"reference_{k}", slots), range(REPEATS)))
            passes = sum(v.solved for v in runs)
            after = before.model_copy(update={"passes": passes})
            if passes < REPEATS:
                k = next(k for k, v in enumerate(runs) if not v.solved)
                cases.feedback = broken(runs[k], logs / f"reference_{k}") or "The loop is not clean any more."
                path.write_text(cases.model_dump_json(indent=1))
            else:
                seen = list(pool.map(lambda k: score(task, before.missed[k], logs / f"mistake_{k}", slots),
                                     range(len(before.missed))))
                after.missed = [m for m, v in zip(before.missed, seen, strict=True) if v.F == 1]
                after.caught = after.planted - len(after.missed)
                done.write_text(after.model_dump_json(indent=1))
        if after.kept:
            meta = json.loads((task / "task.json").read_text())
            (task / "task.json").write_text(json.dumps(meta | {"added_cases": cases.names, "cases_by": cases.model, "noticed": {
                "planted": before.planted, "by_the_tests": before.caught, "with_added_cases": after.caught}}, indent=2) + "\n")
            shutil.copytree(task, args.tasks / json.loads((task / "task.json").read_text())["id"], dirs_exist_ok=True)
        print(f"{checked.unit} seed {checked.seed}: {'kept' if after.kept else 'dropped'}, the right code passes {passes} of "
              f"{REPEATS} with {len(cases.names)} more cases, {before.caught} of {before.planted} mistakes noticed before, "
              f"{after.caught} now", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(one, weak_tasks(args.checked, args.match)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("ask")
    a.add_argument("--out", type=Path, required=True)
    add_endpoint_options(a)
    a.add_argument("--workers", type=int, default=3)
    c = sub.add_parser("check")
    c.add_argument("--answers", type=Path, required=True, help="the output folder of ask")
    c.add_argument("--tasks", type=Path, required=True, help="the tasks/ folder that gets the tasks that pass")
    c.add_argument("--jobs", type=int, default=6, help="builds at once")
    for p in (a, c):
        p.add_argument("--checked", type=Path, required=True)
        p.add_argument("--match", default="", help="only units whose name this regex finds")
    args = parser.parse_args()
    if args.command == "check":
        check(args)
    else:
        ask(args, endpoint(a, args))


if __name__ == "__main__":
    main()
