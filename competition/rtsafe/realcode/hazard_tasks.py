"""Real-time-safety tasks on real code from fixed rules, with no model involved: a rule puts a heap allocation, a lock
or a log call into a function that runs in every cycle of a real-time loop (the functions partial_tasks.py finds), and
the model has to find and remove it. The results of the code stay the same, so the package's tests pass before and
after, and only the guarded probes show the fault. The rules write what programmers write without noticing: a defensive
copy of a parameter, a vector for scratch values, a std::function around a short computation, a status text for every
cycle. Some tasks hold two faults.

validate.sh keeps a task of kind remediate only if its start state passes the tests and allocates in a guarded cycle,
and a task of kind harden only if its start state passes the tests and R and fails R+. finish then writes issue.md from
the probes' counters alone, never with the function or the line.

From the repository root, on the host (it reads files from the target's image with Docker):
    python3 -m competition.rtsafe.realcode.hazard_tasks mine --target <target folder> --coverage <coverage.jsonl> \\
        --census <census.log> --out <dir> [--per-function 2] [--seed 0]
    bash competition/rtsafe/realcode/validate.sh <log dir> <dir>/tasks/*
    python3 -m competition.rtsafe.realcode.hazard_tasks finish --logs <log dir> <dir>/tasks/*
"""

import argparse
import json
import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from competition.rtsafe.realcode.bug_tasks import REALTIME_RULE, Mining, Mutant
from competition.rtsafe.realcode.partial_tasks import HERE, Candidate, body_span, masked, offset

NUMBER = r"double|float|int|long|T|F|Scalar|std::size_t|size_t"
TYPE = r"(?!(?:return|throw|using|delete|new|else|typedef|case|goto|static|constexpr)\b)[A-Za-z_][\w:]*(?:<[^;={}()]*>)?"
# A local value, as "const double x = a * b;", "Vector3<Scalar> const x = a * b;" or "double x {a * b};".
LOCAL = re.compile(rf"(?m)^([ \t]*)((?:const )?)({TYPE})((?: const)?) (\w+)\s*(?:= ([^;{{}}]+)|\{{([^;{{}}]+)\}});[ \t]*$")
RETURN = re.compile(r"(?m)^([ \t]*)return ([^;{}]+);[ \t]*$")
C_ARRAY = re.compile(rf"(?m)^([ \t]*)({NUMBER}) (\w+)\[(\w+)\](?:\s*=?\s*(\{{[^{{}};]*\}}))?;")
STD_ARRAY = re.compile(r"(?m)^([ \t]*)(?:const )?std::array<([\w:]+), (\w+)> (\w+)(?:\s*=?\s*(\{[^{};]*\}))?;")
CONTAINER_PARAMETER = re.compile(r"const (?:std::)?(?:array|vector|span|Vector)(?:<[^()&]*>)?\s*&\s*(\w+)")
ARRAY_PARAMETER = re.compile(r"const \w+ \(&(\w+)\)\[\w+\]")


class Body(NamedTuple):
    """A function's text from its name to its closing brace, with comments and literals blanked out in code."""

    text: str
    code: str
    open_at: int  # the offset of the opening brace

    @classmethod
    def of(cls, text: str) -> "Body":
        code = masked(text)
        return cls(text, code, body_span(code, 0)[0])

    @property
    def indent(self) -> str:
        first = re.search(r"\n([ \t]*)\S", self.code[self.open_at:])
        return first.group(1) if first else "    "

    def locals(self) -> "list[Local]":
        out = []
        for m in LOCAL.finditer(self.code, self.open_at):
            group = 6 if m.group(6) is not None else 7
            const = "const " if m.group(2) or m.group(4) else ""
            out.append(Local(m, m.group(1), const, m.group(3), m.group(5), self.part(m, group)))
        return out

    def part(self, m: re.Match[str], group: int) -> str:
        """A group of a match over code, as it stands in the text."""
        return self.text[m.start(group):m.end(group)].strip()

    def replaced(self, m: re.Match[str], new: str) -> str:
        return self.text[:m.start()] + new + self.text[m.end():]

    def opened_with(self, lines: list[str]) -> str:
        """The function with lines as the first statements of its body."""
        at = self.open_at + 1
        return self.text[:at] + "".join(f"\n{self.indent}{line}" for line in lines) + self.text[at:]


class Local(NamedTuple):
    """A local value: its match, its indentation, "const " or nothing, its type, its name and its value."""

    match: re.Match[str]
    indent: str
    const: str
    type: str
    name: str
    value: str

    @property
    def stored_type(self) -> str:
        return f"std::decay_t<decltype({self.value})>" if self.type == "auto" else self.type


def lazy_value(body: Body, method: str, rng: random.Random) -> str | None:
    """A short computation wrapped in a std::function, whose captures do not fit its inline storage."""
    wide = [x for x in body.locals() if len(set(re.findall(r"[A-Za-z_]\w*", x.value))) >= 3]
    if not wide:
        return None
    x = rng.choice(wide)
    return body.replaced(x.match, f"{x.indent}const std::function<{x.stored_type}()> compute_{x.name} = [&]() {{ return "
                                  f"{x.value}; }};\n{x.indent}{x.const}{x.type} {x.name} = compute_{x.name}();")


def boxed_value(body: Body, method: str, rng: random.Random) -> str | None:
    """A local value moved to the heap."""
    found = body.locals()
    if not found:
        return None
    x = rng.choice(found)
    return body.replaced(x.match, f"{x.indent}const auto {x.name}_storage = std::make_shared<{x.stored_type}>({x.value});"
                                  f"\n{x.indent}{x.const}{x.type} & {x.name} = *{x.name}_storage;")


def collected_result(body: Body, method: str, rng: random.Random) -> str | None:
    """A return value that goes through a vector of results."""
    found = list(RETURN.finditer(body.code, body.open_at))
    if not found:
        return None
    m = rng.choice(found)
    indent, value = m.group(1), body.part(m, 2)
    return body.replaced(m, f"{indent}std::vector<std::decay_t<decltype({value})>> results;\n"
                            f"{indent}results.push_back({value});\n{indent}return results.back();")


def scratch_vector(body: Body, method: str, rng: random.Random) -> str | None:
    """A fixed local array that becomes a std::vector."""
    c_arrays = [(m, m.group(2), m.group(4), m.group(3), m.group(5)) for m in C_ARRAY.finditer(body.code, body.open_at)]
    arrays = [(m, *m.group(2, 3, 4, 5)) for m in STD_ARRAY.finditer(body.code, body.open_at)]
    if not c_arrays + arrays:
        return None
    m, kind, size, name, values = rng.choice(c_arrays + arrays)
    listed = values is not None and values.strip("{} \n") != ""
    return body.replaced(m, f"{m.group(1)}std::vector<{kind}> {name}{values if listed else f'({size})'};")


def copied_parameter(body: Body, method: str, rng: random.Random) -> str | None:
    """A defensive copy of a container parameter, used in its place."""
    head, inside = body.text[:body.open_at + 1], body.text[body.open_at + 1:]
    names = [m.group(1) for p in (CONTAINER_PARAMETER, ARRAY_PARAMETER) for m in p.finditer(body.code, 0, body.open_at)]
    used = [n for n in names if re.search(rf"\b{n}\b", body.code[body.open_at:])]
    if not used:
        return None
    name = rng.choice(used)
    inside = re.sub(rf"(?<![\w.>:]){name}\b", f"{name}_copy", inside)
    return f"{head}\n{body.indent}const std::vector {name}_copy(std::begin({name}), std::end({name}));{inside}"


def status_text(body: Body, method: str, rng: random.Random) -> str | None:
    """A status text that is built in every cycle."""
    numbers = [x for x in body.locals() if re.fullmatch(NUMBER, x.type)]
    if not numbers:
        return None
    x = rng.choice(numbers)
    line = body.text[x.match.start():x.match.end()]
    return body.replaced(x.match, f"{line}\n{x.indent}thread_local std::string {x.name}_status;\n{x.indent}{x.name}_status"
                                  f' = "{method}: the current {x.name} is " + std::to_string({x.name});')


def lock(body: Body, method: str, rng: random.Random) -> str | None:
    """A mutex that protects nothing the loop shares."""
    return body.opened_with([f"static std::mutex {method}_mutex;",
                             f"const std::lock_guard<std::mutex> {method}_lock({method}_mutex);"])


def throttled_log(body: Body, method: str, rng: random.Random) -> str | None:
    """A log line every so many calls."""
    every = rng.choice((10, 25, 50))
    write = rng.choice((f'std::fprintf(stderr, "{method}: %lu calls\\n", {method}_calls);',
                        f'std::cerr << "{method}: " << {method}_calls << " calls" << std::endl;'))
    return body.opened_with([f"static unsigned long {method}_calls = 0;",
                             f"if (++{method}_calls % {every} == 0) {{", f"  {write}", "}"])


class Rule(NamedTuple):
    change: Callable[[Body, str, random.Random], str | None]
    headers: tuple[str, ...]
    weight: int


ALLOCATIONS = {
    "copied_parameter": Rule(copied_parameter, ("iterator", "vector"), 5),
    "scratch_vector": Rule(scratch_vector, ("vector",), 5),
    "lazy_value": Rule(lazy_value, ("functional", "type_traits"), 3),
    "collected_result": Rule(collected_result, ("type_traits", "vector"), 2),
    "status_text": Rule(status_text, ("string",), 2),
    "boxed_value": Rule(boxed_value, ("memory", "type_traits"), 1),
}
HAZARDS = {
    "lock": Rule(lock, ("mutex",), 1),
    "throttled_log": Rule(throttled_log, ("cstdio", "iostream"), 1),
}


def with_headers(text: str, headers: set[str]) -> str:
    """text that includes the headers, added after its first include, or after its first line if it has none."""
    lines = "".join(f"#include <{h}>\n" for h in sorted(headers) if f"#include <{h}>" not in text)
    first = re.search(r"(?m)^#include .*\n", text) or re.search(r"(?m)^#pragma once.*\n", text)
    at = first.end() if first else 0
    return text[:at] + lines + text[at:]


def faulty(text: str, c: Candidate, rules: dict[str, Rule], rng: random.Random, count: int) -> list[tuple[Mutant, str]]:
    """Up to count copies of text with one or two of the rules applied to c's function."""
    f = c.function
    name_at = offset(text, f.start_line, f.start_column)
    close_at = body_span(masked(text), name_at)[1]
    original = text[name_at:close_at + 1]
    method = re.sub(r"\W+", "_", f.method).strip("_")
    out, seen = [], set()
    for _ in range(4 * count):
        wanted = rng.choice((1, 1, 2))
        function, names = original, []
        for name in rng.choices(list(rules), [r.weight for r in rules.values()], k=3 * wanted):
            if name in names or len(names) == wanted:
                continue
            changed = rules[name].change(Body.of(function), method, rng)
            if changed is not None:
                function, names = changed, [*names, name]
        rule = "+".join(sorted(names))
        if len(names) == wanted and rule not in seen and len(out) < count:
            seen.add(rule)
            stem = Path(f.file).stem
            mutant = Mutant(id=f"{f.package}.{stem}.{method}.L{f.start_line}.{rule.replace('+', '-')}", rule=rule,
                            function=f.qualified, file=f.file, line=f.start_line, original="", replacement="")
            headers = {h for n in names for h in rules[n].headers}
            out.append((mutant, with_headers(text[:name_at] + function + text[close_at + 1:], headers)))
    return out


def mine(args: argparse.Namespace) -> None:
    mining = Mining(args.target, args.coverage, args.census)
    rng = random.Random(args.seed)
    written: Counter[str] = Counter()
    for kind, rules in (("remediate", ALLOCATIONS), ("harden", HAZARDS)):
        for copy in mining.copies(lambda text, c, rules=rules: faulty(text, c, rules, rng, args.per_function)):
            mining.write(args.out, copy, kind)
            written[copy.mutant.rule] += 1
    print(f"{len(mining.found)} functions, {written.total()} tasks: "
          + ", ".join(f"{v} {k}" for k, v in written.most_common()))


def issue(kind: str, package: str, probes: list[dict[str, int | str]]) -> str:
    if kind == "remediate":
        worst = max(probes, key=lambda p: p["allocs"])
        seen = (f"{worst['allocs']} heap allocations in {worst['cycles']} cycles of the loop ({worst['config']})")
        title = f"Heap allocations in a real-time loop of `{package}`"
    else:
        worst = max(probes, key=lambda p: p["hazards"])
        seen = (f"{worst['hazards']} calls that can block (a lock, a wait or output) in {worst['cycles']} cycles of the "
                f"loop ({worst['config']})")
        title = f"Blocking calls in a real-time loop of `{package}`"
    return (f"# {title}\n\nA check of the running loop counted {seen}. The tests pass, so the results are right.\n\n"
            "Find the cause in the given files and remove it. Keep the results and the public API as they are. Some of "
            f"the code in the given files runs in every cycle of a real-time loop. {REALTIME_RULE}\n")


def finish(args: argparse.Namespace) -> None:
    kept: Counter[str] = Counter()
    for folder in args.tasks:
        task = json.loads((folder / "task.json").read_text())
        results = [args.logs / f"{task['id']}-{which}" / "result.json" for which in ("none", "reference")]
        if not all(r.exists() for r in results):
            kept["not validated"] += 1
            continue
        none, reference = (json.loads(r.read_text()) for r in results)
        safe = (0, 0) if task["kind"] == "remediate" else (1, 0)
        valid = none["F"] == 1 and (none["R"], none["Rplus"]) == safe and all(reference[k] == 1 for k in
                                                                             ("F", "R", "Rplus"))
        kept[f"{task['rule']} {'valid' if valid else 'invalid'}"] += 1
        if valid:
            (folder / "issue.md").write_text(issue(task["kind"], task["package"], none["probes"]))
    print(", ".join(f"{v} {k}" for k, v in sorted(kept.items())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--coverage", type=Path, required=True, help="coverage.sh's coverage.jsonl")
    m.add_argument("--census", type=Path, required=True, help="census.sh's census.log for the same image")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--target", type=Path, default=HERE, help="the mining target (default: ros2_control's family)")
    m.add_argument("--per-function", type=int, default=2, help="tasks per function, for each of the two kinds")
    m.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("finish")
    f.add_argument("--logs", type=Path, required=True, help="validate.sh's log dir")
    f.add_argument("tasks", type=Path, nargs="+")
    args = parser.parse_args()
    {"mine": mine, "finish": finish}[args.command](args)


if __name__ == "__main__":
    main()
