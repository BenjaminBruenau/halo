"""Partial implement tasks on real code: the body of one function that runs in every cycle of a real-time loop
becomes a TODO, and the model writes it again from the rest of the repository's files. The original body is the
reference. A candidate comes from coverage.sh's runs: a function of a mined repository that a census probe calls in
each of its guarded cycles, where that probe exits cleanly and passes R and R+ on the original code (census.sh), and
that at least one passing upstream test runs.

The scorer rebuilds only the function's package. A function in a header is compiled into every package that includes
it, and the dynamic linker may run any of those copies, so a header function qualifies only when no other package of
the workspace depends on its package. Each task is a folder in RT-SWE-Bench's format, with base.diff (empties the body:
the start state the model sees) and reference.diff (puts the body back). validate.sh keeps a task only if its start
state builds and fails a test and the reference passes F, R and R+.

From the repository root, on the host (it reads files from the target's image with Docker):
    python3 -m competition.rtsafe.realcode.partial_tasks --target <target folder> --coverage <coverage.jsonl> \
        --census <census.log> --out <dir>
A target folder is described in census.sh. Writes <dir>/tasks/<id>/ and <dir>/candidates.jsonl (every function
considered, with the reason it was left out).
"""

import argparse
import functools
import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from competition.rtsafe.eval.repo_tasks import file_patch, read_files

HERE = Path(__file__).parent
# RT-SWE-Bench's real tasks live there, so it is never mined.
HELD_OUT_REPOS = ("ros2_controllers",)
VENDORED = re.compile(r"(^|/)(modules|third_party|thirdparty|vendor|external|extern)/")  # other projects' code
SOURCE_SUFFIXES = (".cpp", ".cc", ".cxx")
LITERAL_OR_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.S)
SPECIFIERS = {"inline", "static", "virtual", "constexpr", "explicit", "extern"}
ANONYMOUS = "(anonymous namespace)"


def opening_bracket(text: str, end: int, opening: str, closing: str) -> int:
    """The offset of the bracket that opens the group whose closing bracket is at end."""
    depth = 0
    for i in range(end, -1, -1):
        depth += {closing: 1, opening: -1}.get(text[i], 0)
        if depth == 0:
            return i
    raise ValueError(f"unbalanced {opening}{closing} in {text}")


def qualified_name(demangled: str) -> str:
    """A demangled function name without its return type, template arguments, parameters and anonymous
    namespaces: 'std::optional<double> ns::C::get<double>(int) const' gives 'ns::C::get'."""
    s = demangled.replace(ANONYMOUS + "::", "").rstrip()
    s = re.sub(r"(\s+(const|volatile|noexcept)|\s*&{1,2})+$", "", s)
    s = s[:opening_bracket(s, len(s) - 1, "(", ")")]
    if s.endswith(">"):
        s = s[:opening_bracket(s, len(s) - 1, "<", ">")]
    depth, start = 0, 0
    for i, c in enumerate(s):
        depth += {"<": 1, ">": -1, "(": 1, ")": -1}.get(c, 0)
        if c == " " and depth == 0:
            start = i + 1
    return s[start:]


class Function(BaseModel):
    """One function of coverage_report.py's output: lines and columns count from 1, the column is the name's."""

    repo: str
    package: str
    package_dir: str
    file: str
    name: str  # demangled, with namespace, class and parameter types
    start_line: int
    start_column: int
    end_line: int
    end_column: int
    count: int

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.repo, self.file, self.start_line)

    @property
    def qualified(self) -> str:
        return qualified_name(self.name)

    @property
    def method(self) -> str:
        return self.qualified.rsplit("::", 1)[-1]


class Run(BaseModel):
    kind: Literal["test", "probe"]
    name: str
    status: int
    functions: list[Function]


class ProbeReport(BaseModel):
    """The fields of a census probe's [rtswe-json] line that decide whether the probe is clean."""

    cycles: int
    allocating_cycles: int
    failed_cycles: int
    hazard_cycles: int

    @property
    def clean(self) -> bool:
        return self.allocating_cycles == 0 and self.failed_cycles == 0 and self.hazard_cycles == 0


class Candidate(BaseModel):
    function: Function
    probes: list[str]
    tests: list[str]  # <package>/<ctest name>
    id: str = ""
    verdict: str = ""  # "task", or why the function was left out
    body_lines: int = 0


def census_reports(log: Path) -> dict[str, ProbeReport]:
    """The report of each probe in census.sh's census.log, which heads each probe's output with '=== <name>'."""
    reports = {}
    for section in log.read_text().split("=== ")[1:]:
        name, _, body = section.partition("\n")
        m = re.search(r"^\[rtswe-json\] (.*)$", body, re.M)
        if m:
            reports[name.strip()] = ProbeReport.model_validate_json(m.group(1))
    return reports


def probe_commands(target: Path) -> dict[str, list[str]]:
    """Each census probe's binary and arguments, from the target's census_probes.txt."""
    lines = (target / "census_probes.txt").read_text().splitlines()
    return {name: rest for name, *rest in (line.split() for line in lines)}


def candidates(runs: list[Run], reports: dict[str, ProbeReport]) -> list[Candidate]:
    """Functions that a clean probe calls in each guarded cycle and that a passing test runs."""
    found: dict[tuple[str, str, int], Candidate] = {}
    tests: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for run in runs:
        if run.kind == "test" and run.status == 0:
            for f in run.functions:
                tests[f.key].add(run.name)
        report = reports.get(run.name)
        if run.kind == "probe" and run.status == 0 and report and report.clean:
            for f in run.functions:
                if f.count >= report.cycles:
                    found.setdefault(f.key, Candidate(function=f, probes=[], tests=[])).probes.append(run.name)
    for key, c in found.items():
        c.tests = sorted(tests[key])
    return sorted(found.values(), key=lambda c: c.function.key)


def masked(text: str) -> str:
    """text with comments and string and character literals blanked out (newlines kept), so their braces don't count."""
    return LITERAL_OR_COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def offset(text: str, line: int, column: int) -> int:
    return sum(len(x) for x in text.splitlines(keepends=True)[:line - 1]) + column - 1


def body_span(code: str, name_at: int) -> tuple[int, int]:
    """Offsets of the opening and the closing brace of the body of the function whose name starts at name_at."""
    depth = 0
    for i in range(name_at, len(code)):
        if code[i] == "(":
            depth += 1
        elif code[i] == ")":
            depth -= 1
        elif depth == 0 and code[i] in "{;":
            break
    if code[i] != "{":
        raise ValueError("no body after the name")
    level = 0
    for j in range(i, len(code)):
        level += {"{": 1, "}": -1}.get(code[j], 0)
        if level == 0:
            return i, j
    raise ValueError("the body never closes")


def returns_void(code: str, name_at: int) -> bool:
    """Whether the declaration before the name, back to the previous ';', '{' or '}', is just 'void', or an enable_if
    that gives void."""
    start = max(code.rfind(c, 0, name_at) for c in ";{}") + 1
    decl = "\n".join(x for x in code[start:name_at].splitlines() if not x.lstrip().startswith("#"))
    if re.search(r"enable_if(_t)?<.*,\s*void\s*>(::type)?\s*$", decl, re.S):
        return True
    words = [w for w in re.findall(r"\w+", re.sub(r"\[\[.*?\]\]", " ", decl)) if w not in SPECIFIERS]
    return words == ["void"]


def emptied(text: str, f: Function) -> tuple[str, int]:
    """text with f's body replaced by a TODO (and 'return {};' unless f returns void), and the body's code lines."""
    code = masked(text)
    name_at = offset(text, f.start_line, f.start_column)
    # From gcov's position, the scope (with template arguments) leads to the method's name and its parameter list.
    if not re.compile(r"[\w:~<>,\s]*?" + re.escape(f.method) + r"\s*\(").match(code, name_at):
        raise ValueError(f"the name at line {f.start_line} is not {f.method}")
    open_at, close_at = body_span(code, name_at)
    if code.count("\n", 0, close_at) + 1 != f.end_line:
        raise ValueError(f"the body ends at line {code.count(chr(10), 0, close_at) + 1}, gcov says {f.end_line}")
    body = [x for x in code[open_at + 1:close_at].splitlines() if x.strip()]
    inner = min(len(x) - len(x.lstrip()) for x in body) * " " if body else "  "
    line_start = text.rfind("\n", 0, close_at) + 1
    close_indent = text[line_start:close_at] if not text[line_start:close_at].strip() else ""
    todo = "{\n" + inner + "// TODO: implement.\n" + ("" if returns_void(code, name_at) else inner + "return {};\n")
    return text[:open_at] + todo + close_indent + "}" + text[close_at + 1:], len(body)


@functools.cache
def header_texts(image: str, repo: str, package_dir: str) -> dict[str, str]:
    """The package's headers (paths relative to the repository root) with comments and literals blanked out."""
    out = subprocess.run(["docker", "run", "--rm", "--network", "none", "-w", f"/ws/src/{repo}", image, "find",
                          package_dir, "-name", "*.hpp", "-o", "-name", "*.h"],
                         capture_output=True, text=True, check=True).stdout
    paths = sorted(os.path.normpath(path) for path in out.split())
    return {h: masked(text) for h, text in read_files(image, repo, paths).items()}


@functools.cache
def has_dependents(image: str, package: str) -> bool:
    """Whether another package of the image's workspace depends on package."""
    command = ["colcon", "list", "--packages-above", package, "--names-only"]
    out = subprocess.run(["docker", "run", "--rm", "--network", "none", "-w", "/ws", image, *command],
                         capture_output=True, text=True, check=True).stdout
    return set(out.split()) != {package}


def declaring_header(image: str, f: Function) -> list[str]:
    """The package header that declares f's class (or f itself, for a free function), as a list of at most one
    path, so the model sees the members the body uses. A function in a header needs none."""
    if not f.file.endswith(SOURCE_SUFFIXES):
        return []
    scope = f.qualified.split("::")
    declares = re.compile(rf"\b(class|struct)\s+{re.escape(scope[-2])}\b[^;{{]*\{{" if len(scope) > 1 else
                          rf"\b{re.escape(f.method)}\s*\(")
    return [h for h, text in header_texts(image, f.repo, f.package_dir).items() if declares.search(text)][:1]


def issue(function: str, line: int, file: str) -> str:
    return (f"# `{function}` is not implemented\n\n"
            f"The body of `{function}` (line {line} of `{file}`) is a TODO. Implement it so that the package's tests "
            f"pass.\n\n"
            f"`{function}` runs in every cycle of a real-time loop. On its normal path it must not allocate or free "
            f"heap memory, lock a mutex, wait, sleep or do I/O, logging included.\n")


def screen(c: Candidate, image: str) -> str:
    """Why the candidate cannot be a task, judged from its name and place alone, or '' if it may be one."""
    f = c.function
    parts = f.qualified.split("::")
    if f.repo in HELD_OUT_REPOS:
        return "held-out repository"
    if VENDORED.search(f.file):
        return "vendored code of another project"
    if not c.tests:
        return "no passing test runs it"
    if not f.file.endswith(SOURCE_SUFFIXES) and has_dependents(image, f.package):
        return "in a header of a package that others depend on"
    if "{lambda" in f.name:
        return "lambda"
    if re.search(r"(^|::)operator\s+[A-Za-z_]", f.name):
        return "conversion operator"
    # The class may carry template arguments (SE2<double, 0>::SE2).
    if parts[-1].startswith("~") or (len(parts) > 1 and parts[-1] == re.sub(r"<.*>$", "", parts[-2])):
        return "constructor or destructor"
    return ""


def write_task(out: Path, c: Candidate, original: str, start: str, target: Path, image: str,
               commands: dict[str, list[str]]) -> None:
    f = c.function
    by_package: dict[str, list[str]] = defaultdict(list)
    for t in c.tests:
        package, name = t.split("/", 1)
        by_package[package].append(re.escape(name))
    task = {"id": c.id, "track": 1, "kind": "partial",
            "source": f"coverage: {f.repo}, {f.qualified} (line {f.start_line})", "image": image,
            "target": str(target.relative_to(HERE)), "repo": f.repo,
            "package": f.package, "issue": "issue.md", "base_patch": "base.diff",
            "files": [f.file, *declaring_header(image, f)], "rebuild": [f.package],
            "tests": [[p, f"^({'|'.join(names)})$"] for p, names in sorted(by_package.items())],
            "probes": [commands[p] for p in c.probes], "function": f.qualified, "line": f.start_line,
            "body_lines": c.body_lines}
    folder = out / "tasks" / c.id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "task.json").write_text(json.dumps(task, indent=2) + "\n")
    (folder / "issue.md").write_text(issue(f.qualified, f.start_line, f.file))
    (folder / "base.diff").write_text(file_patch(f.file, original, start))
    (folder / "reference.diff").write_text(file_patch(f.file, start, original))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coverage", type=Path, required=True, help="coverage.sh's coverage.jsonl")
    parser.add_argument("--census", type=Path, required=True, help="census.sh's census.log for the same image")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", type=Path, default=HERE, help="the mining target (default: ros2_control's family)")
    parser.add_argument("--min-lines", type=int, default=3, help="fewest code lines in the body")
    parser.add_argument("--max-lines", type=int, default=100, help="most code lines in the body")
    args = parser.parse_args()
    runs = [Run.model_validate_json(line) for line in args.coverage.read_text().splitlines()]
    target = args.target.resolve()
    image = (target / "image.txt").read_text().strip()
    commands = probe_commands(target)
    found = candidates(runs, census_reports(args.census))
    ids = defaultdict(list)
    for c in found:
        f = c.function
        stem = Path(f.file).stem
        method = re.sub(r"\W+", "_", f.method).strip("_")  # operator() gives "operator"
        ids[".".join([f.package] + ([stem] if stem != f.package else []) + [method])].append(c)
    for name, group in ids.items():
        for c in group:
            c.id = name if len(group) == 1 else f"{name}.L{c.function.start_line}"
    sources: dict[tuple[str, str], str] = {}
    for c in found:
        c.verdict = screen(c, image)
        if c.verdict:
            continue
        f = c.function
        if (f.repo, f.file) not in sources:
            sources[(f.repo, f.file)] = read_files(image, f.repo, [f.file])[f.file]
        original = sources[(f.repo, f.file)]
        try:
            start, c.body_lines = emptied(original, f)
        except ValueError as e:  # the source does not match gcov's ranges: report it and go on
            c.verdict = f"parse: {e}"
            continue
        if not args.min_lines <= c.body_lines <= args.max_lines:
            c.verdict = "size"
            continue
        c.verdict = "task"
        write_task(args.out, c, original, start, target, image, commands)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "candidates.jsonl").write_text("".join(c.model_dump_json() + "\n" for c in found))
    verdicts = defaultdict(int)
    for c in found:
        verdicts[c.verdict] += 1
    print(f"{len(found)} functions run in every cycle of a clean probe: " +
          ", ".join(f"{v} {n}" for n, v in sorted(verdicts.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
