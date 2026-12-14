"""Tasks whose start state is not real-time safe for several separate reasons, and some of them do not show. hazard_tasks.py
plants one line from a fixed rule, and an agent that reads the code finds it. In real reports the memory is often taken
inside a call: a matrix that is copied because of a parameter's type, a factorisation, a sort that takes a buffer. Who
repairs only what shows passes every test and leaves the loop unsafe.

A strong model gets code that is clean, with the loop that runs it, and writes how this code could have looked before
somebody cleaned it. It gives each cause on its own, as edits. Nothing it says is believed: every cause is put into the
clean code alone and measured. A cause counts only if all tests pass and the loop is unsafe. A task holds all causes that
count, at least two, at least one of them hidden. The reference is the clean code. Take a model that is not compared on
the tasks. A second answer for the same unit is shown the causes of the first, so ask one seed after the other.

From the repository root, on the host with the openai package, then with Docker:
    python -m competition.rtsafe.realcode.hidden_causes ask --units <dir> --out <dir> --model <model> [--seeds 1] ...
    python -m competition.rtsafe.realcode.hidden_causes check --units <dir> --answers <dir> --tasks <dir>/tasks [--jobs 8]

A unit is a folder with task.json (image, target, repo, package, rebuild, tests and probes as in a task, files with the
files whose code the loop runs, loops with the programs to show), clean.diff if the image's code is not clean yet,
tests.diff if the tests are not the image's, and probes/ if the loop is not one of the target's.
"""

import argparse
import json
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.eval.endpoint import Endpoint, add_endpoint_options, endpoint
from competition.rtsafe.eval.repo_files_eval import EDIT_FORM, Edit, apply_edits, parse_edits
from competition.rtsafe.eval.repo_tasks import file_patch, read_files
from competition.rtsafe.realcode.feature_checks import MIN_CAUGHT, MIN_PLANTED, Verification, notice, patched, planted
from competition.rtsafe.realcode.task_score import score

HERE = Path(__file__).resolve().parent
ASKED, ASKED_HIDDEN, MIN_CAUSES = 4, 3, 2
REPEATS = 3
MAX_TOKENS = 49152
CAUSE = re.compile(r"(?m)^## Cause \d+: (hidden|visible)[^\n]*$")
HEADERS = {  # names of the standard library and the header that a file needs for them
    "algorithm": "sort|stable_sort|stable_partition|inplace_merge|copy|transform|max_element|min_element|find_if|any_of|reverse",
    "any": "any|any_cast|make_any", "array": "array", "deque": "deque", "functional": "function|bind|reference_wrapper",
    "list": "list", "map": "map|multimap", "memory": "shared_ptr|unique_ptr|make_shared|make_unique",
    "numeric": "accumulate|inner_product|iota|partial_sum", "optional": "optional|make_optional|nullopt",
    "queue": "queue|priority_queue", "set": "set|multiset", "sstream": "stringstream|ostringstream|istringstream",
    "stack": "stack", "string": "string|to_string", "tuple": "tuple|make_tuple|tie", "unordered_map": "unordered_map",
    "unordered_set": "unordered_set", "utility": "pair|make_pair|move|swap|exchange", "valarray": "valarray",
    "variant": "variant|visit", "vector": "vector"}
SYSTEM = f"""You prepare exercises for engineers who have to make existing C++ control code real-time safe. The repository
is {{repo}}. You get files whose code runs in every cycle of a real-time loop, and the program that runs this loop. Today
no cycle allocates, locks, waits or prints. Write how the same code could have looked before somebody cleaned it: the same
results, the same public API, all tests pass, but the cycles allocate.

Write {ASKED} separate causes. Each one alone makes normal cycles of the given loop allocate, also after all others are
repaired.
- At least {ASKED_HIDDEN} are hidden: the memory is taken inside a call to another library or to another function of this
repository, and neither the call nor the lines around it show a container, a string or a new object. Examples: a parameter
type that forces a temporary at every call, an expression of a linear algebra library that needs a temporary or a
factorisation that takes its own memory, a standard algorithm that takes a buffer, a lookup that builds its key, a callable
that does not fit into its wrapper, a getter that returns a copy, a queue that takes a new block every few cycles, a member
whose memory is handed away. Do not stop at these, look at what this code and its libraries offer.
- At most one is visible, such as a local container.
- They sit in different functions and, where you can, in different files.
- Each one reads like the first version of a good engineer: as short or as clear as today's code, and it does real work.
Nobody would object in a review that does not look at memory. No copy without a use, no comment about memory, speed or
this exercise, no name that gives it away.
- The results stay the same up to rounding. Use no library that the files do not use already, apart from the C++ standard
library. Signatures of public functions stay as they are. Types of private members and helpers may change. Edit
the library's files only, never the program with the loop.
- The code compiles with each cause alone. Declare a helper before its first use and outside of other functions, spell out
types that only a class knows, call .data() where a pointer is expected. A new member needs its declaration: without the
class's header among the files write a static function.

Think about which lines the loop really reaches and what the compiler does there: a string of up to 15 characters, a
std::function around at most 16 bytes and a matrix of fixed size take no memory, and a vector that gets a value of its own
size keeps its memory.

Start each cause with a heading of this form, then one or two sentences that say where the memory is taken and why, then
its edits:

## Cause 1: hidden

{EDIT_FORM}

The edits of every cause apply to the files as you got them, so two causes never touch the same lines. The SEARCH lines
must match the file exactly, including indentation, and occur in it only once."""


class Cause(BaseModel):
    hidden: bool  # what the author says
    why: str
    edits: list[Edit]
    patch: str  # what it changes in the clean code, empty if its edits do not apply
    errors: list[str]
    counts: bool = False  # alone it passes all tests and is measured unsafe
    seen: list[str] = []  # what the loops counted


class Causes(BaseModel):
    unit: str
    seed: int
    model: str
    reply: str
    causes: list[Cause]


def clean_files(unit: Path, meta: dict) -> dict[str, str]:
    files = read_files(meta["image"], meta["repo"], meta["files"])
    return patched(files, (unit / "clean.diff").read_text()) if (unit / "clean.diff").exists() else files


def difference(old: dict[str, str], new: dict[str, str]) -> str:
    return "".join(file_patch(p, old[p], new[p]) for p in old if old[p] != new[p])


def with_headers(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """new with the standard headers that its changed files need now and do not include: authors forget them."""
    def add(path: str, text: str) -> str:
        names = [set(re.findall(r"std::(\w+)", t)) for t in (old[path], text)]
        missing = [h for h, of in HEADERS.items() if (names[1] - names[0]) & set(of.split("|"))
                   and not re.search(rf"(?m)^\s*#\s*include\s*<{h}>", text)]
        first = re.search(r"(?m)^[ \t]*#[ \t]*include\b", text)
        at = first.start() if first else 0
        return text[:at] + "".join(f"#include <{h}>\n" for h in missing) + text[at:]

    return {path: text if text == old[path] else add(path, text) for path, text in new.items()}


def with_causes(clean: dict[str, str], causes: list[Cause]) -> tuple[dict[str, str], list[str]]:
    """The clean code with these causes in it and the errors of edits that do not apply to it."""
    new, errors, _ = apply_edits(clean, [e for c in causes for e in c.edits])
    return with_headers(clean, new), errors


def parse_causes(reply: str, clean: dict[str, str]) -> list[Cause]:
    marks = [*CAUSE.finditer(reply)]
    causes = []
    for k, m in enumerate(marks):
        text = reply[m.end():marks[k + 1].start() if k + 1 < len(marks) else len(reply)]
        edits = parse_edits(text)
        new, errors, skipped = apply_edits(clean, edits)
        errors += [f"{path} was not given" for path in skipped]
        why = text.split("```")[0].strip().rpartition("\n")[0].strip()
        causes.append(Cause(hidden=m[1] == "hidden", why=why, edits=edits, errors=errors,
                            patch="" if errors else difference(clean, with_headers(clean, new))))
    return causes


def ask(args: argparse.Namespace, model: Endpoint) -> None:
    def one(unit: Path, seed: int) -> None:
        out = args.out / unit.name / f"causes_{seed}.json"
        if out.exists():
            return
        meta = json.loads((unit / "task.json").read_text())
        clean = clean_files(unit, meta)
        probes = unit / "probes" if (unit / "probes").is_dir() else HERE / meta["target"] / "probes"
        shown = clean | {f"the loop: {name}": (probes / name).read_text() for name in meta["loops"]}
        runs = "\n".join(f"- `{' '.join(p)}`" for p in meta["probes"])
        files = "\n\n".join(f"{path}\n```cpp\n{text.rstrip()}\n```" for path, text in shown.items())
        taken = "\n".join(f"- {c.why}" for earlier in sorted(out.parent.glob("causes_*.json"))
                          for c in Causes.model_validate_json(earlier.read_text()).causes)
        others = ("\n\nOther exercises for these files already use the causes below. Write different ones, which take their "
                  f"memory in another way and in other functions where you can:\n{taken}") if taken else ""
        messages = [{"role": "system", "content": SYSTEM.format(repo=meta["repo"])},
                    {"role": "user", "content": f"The loop runs as:\n{runs}\n\nFiles:\n\n{files}{others}"}]
        reply = model.ask(messages, seed, f"hidden/{unit.name}", MAX_TOKENS).reply
        causes = parse_causes(reply, clean)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(Causes(unit=unit.name, seed=seed, model=args.model, reply=reply, causes=causes).model_dump_json(
            indent=1))
        print(f"{unit.name} seed {seed}: {len(causes)} causes, {sum(not c.errors for c in causes)} apply", flush=True)

    units = [p.parent for p in sorted(args.units.glob("*/task.json")) if re.search(args.match, p.parent.name)]
    with ThreadPoolExecutor(args.workers) as pool:
        for job in [pool.submit(one, u, int(s)) for u in units for s in args.seeds.split(",")]:
            job.result()


def counted(log: Path) -> list[str]:
    """What each loop of the task did that it must not do, as it stands in the text of the task. A task that is judged by
    its allocations alone has no Rplus, and its text names no other calls: the right code may keep them."""
    result = json.loads((log / "result.json").read_text())
    seen, loops = [], result["probes"]
    named = len({p["probe"] for p in loops}) == len(loops) > 1
    for p in loops:
        counts = [f"{p['allocs']} heap allocations in {p['allocating_cycles']} of {p['cycles']} cycles"] * bool(
            p["allocs"]) + [f"{p['hazards']} calls that can block (a lock, a wait, a free or output) in "
                            f"{p['hazard_cycles']} of {p['cycles']} cycles"] * bool(
                                p["hazard_cycles"] and result["Rplus"] is not None)
        if counts:
            seen.append(f"`{p['probe' if named else 'config']}`: {' and '.join(counts)}")
    return seen


def issue(meta: dict, seen: list[str]) -> str:
    loops = "\n".join(f"- {line}" for line in seen)
    expected = ("no heap allocation in any cycle. The locks that are there stay, they are not part of this issue"
                if meta.get("guard") == "allocations" else "nothing of this in any cycle")
    return (f"# `{meta['package']}` is not real-time safe\n\nOur robot calls this package from its real-time loop. A check "
            f"around the calls counted:\n\n{loops}\n\nThis code runs in every cycle of a real-time loop, so it has to be "
            f"real-time safe. Allocating at set-up is fine.\n\nExpected: {expected}. The results and the public API stay as they "
            "are today.\n")


def write_task(unit: Path, name: str, meta: dict, base: str, reference: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for part in ("tests.diff", "probes"):
        if (unit / part).is_dir():
            shutil.copytree(unit / part, out / part, dirs_exist_ok=True)
        elif (unit / part).exists():
            shutil.copy(unit / part, out / part)
    (out / "base.diff").write_text(base)
    (out / "reference.diff").write_text(reference)
    task = {k: v for k, v in meta.items() if k != "loops"} | {
        "id": name, "track": 1, "kind": "remediate", "origin": "hidden causes", "issue": "issue.md",
        "base_patch": "base.diff"}
    (out / "task.json").write_text(json.dumps(task, indent=2) + "\n")


def check(args: argparse.Namespace) -> None:
    slots = threading.Semaphore(args.jobs)

    def one(path: Path) -> None:
        answer = Causes.model_validate_json(path.read_text())
        unit, name = args.units / answer.unit, f"{answer.unit}.hidden{answer.seed}"
        meta = json.loads((unit / "task.json").read_text())
        today, clean = read_files(meta["image"], meta["repo"], meta["files"]), clean_files(unit, meta)
        logs = (path.parent / f"check_{answer.seed}").resolve()
        shutil.rmtree(logs, ignore_errors=True)

        def alone(k: int) -> None:
            cause = answer.causes[k]
            if cause.errors:
                return
            task, log = logs / f"task_{k}", logs / f"cause_{k}"
            write_task(unit, name, meta, difference(today, with_causes(clean, [cause])[0]), "", task)
            v = score(task, "", log, slots)
            cause.counts, cause.seen = v.F == 1 and not v.solved, counted(log)

        def finish() -> str:
            good: list[Cause] = []
            for cause in sorted((c for c in answer.causes if c.counts), key=lambda c: not c.hidden):
                if not with_causes(clean, [*good, cause])[1]:  # two causes can touch the same lines
                    good.append(cause)
            if len(good) < MIN_CAUSES or not any(c.hidden for c in good):
                return "dropped, too few causes count"
            start, _ = with_causes(clean, good)
            task, reference = logs / "task", difference(start, clean)
            write_task(unit, name, meta | {"causes": [c.model_dump(include={"hidden", "why", "seen"}) for c in good],
                                           "written_by": answer.model}, difference(today, start), reference, task)
            first = score(task, "", logs / "start", slots)
            if first.F == 0 or first.solved:
                return "dropped, all causes together fail the tests"
            (task / "issue.md").write_text(issue(meta, counted(logs / "start")))
            v = Verification(parts="", passes=sum(pool.map(
                lambda k: score(task, reference, logs / f"reference_{k}", slots).solved, range(REPEATS))),
                passes_without=False, caught=0, planted=0, missed=[])
            if v.passes == REPEATS:
                for around in (1, 3, 8):  # a short repair leaves few places for a mistake
                    mistakes = planted(meta, reference, name, start, around)
                    if len(mistakes) >= 2 * MIN_PLANTED:
                        break
                notice(v, task, mistakes, logs, slots, pool)
            path.with_name(f"verification_{answer.seed}.json").write_text(v.model_dump_json(indent=1))
            kept = v.passes == REPEATS and v.planted >= MIN_PLANTED and v.caught / v.planted >= MIN_CAUGHT
            if kept:
                shutil.copytree(task, args.tasks / name, dirs_exist_ok=True)
            return (f"{'kept' if kept else 'dropped'}, the clean code passes {v.passes} of {REPEATS}, the tests notice "
                    f"{v.caught} of {v.planted} planted mistakes")

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(alone, range(len(answer.causes))))
            path.write_text(answer.model_dump_json(indent=1))
            result = finish()
        print(f"{name}: {sum(c.counts for c in answer.causes)} of {len(answer.causes)} causes count "
              f"({sum(c.counts and c.hidden for c in answer.causes)} hidden), {result}", flush=True)

    answers = [p for p in sorted(args.answers.glob("*/causes_*.json")) if re.search(args.match, p.parent.name)
               and not p.with_name(p.name.replace("causes", "verification")).exists()]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(one, answers))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("ask")
    a.add_argument("--out", type=Path, required=True)
    add_endpoint_options(a)
    a.add_argument("--seeds", default="0")
    a.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("check")
    c.add_argument("--answers", type=Path, required=True, help="the output folder of ask")
    c.add_argument("--tasks", type=Path, required=True, help="the tasks/ folder that gets the tasks that pass")
    c.add_argument("--jobs", type=int, default=8, help="builds at once")
    for p in (a, c):
        p.add_argument("--units", type=Path, required=True)
        p.add_argument("--match", default="", help="only units whose name this regex finds")
    args = parser.parse_args()
    if args.command == "check":
        check(args)
    else:
        ask(args, endpoint(a, args))


if __name__ == "__main__":
    main()
