"""Questions about the code of real libraries: which lines take heap memory in a cycle of the loop? The answers come from
hidden_causes.py, which put every cause into clean code alone and measured it, and the code without causes is clean.

A question holds the start of a review: the program with the loop and the parts of the files that an agent would open,
with line numbers. Some hold one cause, some several and some none, so the model also learns when to stop looking.
Where a library hides what its names mean, such as a type of its own for a vector of any size or a log macro that is off,
targets/<library>/definitions.txt lists those lines (<file>:<first>-<last>), and the question shows them too.

    python -m competition.rtsafe.realcode.cause_reviews --units <dir> --answers <dir> --questions <questions.jsonl> \\
        [--leave-out <file with unit names>]

graded_answers.py asks them and keeps the right answers.
"""

import argparse
import difflib
import json
import random
import re
from pathlib import Path

from competition.rtsafe.eval.repo_tasks import read_files
from competition.rtsafe.realcode.graded_answers import Question
from competition.rtsafe.realcode.hidden_causes import HERE, Cause, Causes, clean_files, with_causes

AROUND = 60  # lines that are shown before and after a place
MAX_LINES = 900  # of all files together
SLACK = 1  # a line so close to a changed one names the same place
TRIVIAL = re.compile(r"\s*(#include.*|[{}();,\s]*|public:|private:|protected:|//.*)\s*")
QUESTION = """This program runs a loop that has to be real-time safe: no cycle may take heap memory. What happens before
the loop does not count.

{loops}

The code below from `{repo}` runs in these cycles. It starts in the loops named {names}.

{files}
{definitions}
Which lines of this code take heap memory in a cycle, themselves or inside a call that they make to another library? Go
through the code step by step and say for every suspicious line what decides it. End with a line `Answer:` and below it
one line per place in the form `path:line`, or with `Answer: none`."""


def changed_lines(old: str, new: str) -> list[int]:
    """The numbers of the lines in new that old does not have, without includes, braces and comments."""
    lines = new.splitlines()
    blocks = difflib.SequenceMatcher(None, old.splitlines(), lines, autojunk=False).get_opcodes()
    return [n + 1 for tag, _, _, a, b in blocks if tag != "equal" for n in range(a, b) if not TRIVIAL.fullmatch(lines[n])]


def excerpts(files: dict[str, str], places: dict[str, list[int]]) -> str:
    shown = []
    for path, text in files.items():
        lines = text.splitlines()
        keep = sorted({n for p in places.get(path, []) for n in range(max(1, p - AROUND), min(len(lines), p + AROUND) + 1)})
        for k, n in enumerate(keep):
            if k == 0 or n != keep[k - 1] + 1:
                last = next(keep[j] for j in range(k, len(keep)) if j + 1 == len(keep) or keep[j + 1] != keep[j] + 1)
                shown.append(f"{path}, lines {n} to {last} of {len(lines)}")
            shown.append(f"{n}\t{lines[n - 1]}")
    return "\n".join(shown)


def definitions(meta: dict) -> str:
    """The part of a question that says what the library's own names mean, empty if the library needs none."""
    listed = HERE / meta["target"] / "definitions.txt"
    if not listed.exists():
        return ""
    parts = [re.fullmatch(r"(.+):(\d+)-(\d+)", line).groups() for line in listed.read_text().split()]
    files = read_files(meta["image"], meta["repo"], sorted({path for path, _, _ in parts}))
    shown = [f"{path}, lines {first} to {last}\n" + "\n".join(
        f"{n}\t{files[path].splitlines()[n - 1]}" for n in range(int(first), int(last) + 1)) for path, first, last in parts]
    return "\nThe code uses these definitions, and the library is built with its default options:\n\n" + "\n\n".join(shown) + "\n"


def questions_for(unit: Path, answer: Causes, source: str, rng: random.Random) -> list[Question]:
    meta = json.loads((unit / "task.json").read_text())
    clean = clean_files(unit, meta)
    good = [c for c in answer.causes if c.counts]
    probes = unit / "probes" if (unit / "probes").is_dir() else HERE / meta["target"] / "probes"
    loops = "\n\n".join(f"```cpp\n{(probes / name).read_text().strip()}\n```" for name in meta["loops"])
    names = ", ".join(f"`{p[1]}`" for p in meta["probes"])
    own_names = definitions(meta)
    groups: list[list[Cause]] = [[c] for c in good]
    groups += [rng.sample(good, n) for n in range(2, len(good) + 1)] + ([[]] if good else [])
    out = []
    for k, group in enumerate(groups):
        start, errors = with_causes(clean, group) if group else (clean, [])
        if errors:
            continue
        # Where each cause sits in the code that holds all of them: what its own edits add, looked up by its text.
        truth, places = [], {}
        for c in group:
            alone, _ = with_causes(clean, [c])
            added = {(p, alone[p].splitlines()[n - 1]) for p in clean for n in changed_lines(clean[p], alone[p])}
            lines = [(p, n) for p in clean for n in changed_lines(clean[p], start[p])
                     if (p, start[p].splitlines()[n - 1]) in added]
            truth.append(sorted({f"{p}:{n + d}" for p, n in lines for d in range(-SLACK, SLACK + 1)}))
            for p, n in lines:
                places.setdefault(p, []).append(n)
        if any(not ways for ways in truth):
            continue
        # Clean places too: where the other causes of this answer would sit.
        for c in good:
            alone, _ = with_causes(clean, [c])
            for p in clean:
                old, new = clean[p].splitlines(), alone[p].splitlines()
                blocks = difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
                near = [a + 1 for tag, a, _, _, _ in blocks if tag != "equal" and a < len(old)
                        and not TRIVIAL.fullmatch(old[a])]
                current = start[p].splitlines()
                places.setdefault(p, []).extend(current.index(old[n - 1]) + 1 for n in near if old[n - 1] in current)
        files = excerpts(start, places)
        if files.count("\n") > MAX_LINES:
            continue
        out.append(Question(
            id=f"{unit.name}.{source}.{answer.seed}.{k}", kind="lines", truth=truth, about=[c.why for c in group],
            prompt=QUESTION.format(loops=loops, repo=meta["repo"], names=names, files=files, definitions=own_names)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--units", type=Path, required=True, nargs="+")
    parser.add_argument("--answers", type=Path, required=True, nargs="+", help="the output folder of hidden_causes.py")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--leave-out", type=Path, help="a file with the names of units that stay out, one per line")
    parser.add_argument("--match", default="", help="only units whose name this regex finds")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    left_out = set(args.leave_out.read_text().split()) if args.leave_out else set()
    units = {u.parent.name: u.parent for folder in args.units for u in folder.glob("*/task.json")}
    out, rng = [], random.Random(args.seed)
    for path in sorted(p for folder in args.answers for p in folder.glob("*/causes_*.json")):
        name = path.parent.name
        if name in units and name not in left_out and re.search(args.match, name):
            out += questions_for(units[name], Causes.model_validate_json(path.read_text()), path.parent.parent.name, rng)
    args.questions.write_text("".join(q.model_dump_json() + "\n" for q in out))
    print(f"{len(out)} questions, {sum(not q.truth for q in out)} without a cause, "
          f"{sum(len(q.prompt) for q in out) // max(1, len(out))} characters on average")


if __name__ == "__main__":
    main()
