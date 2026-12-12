"""What a developer sees on a task's start state, as the input of issue_writer.py: the compiler errors when the start
state does not build, else the failed tests' checks, each with the test code around it. Nothing comes from the
reference, the task's metadata or the library's code outside the error lines.

On the host (Docker reads the test code from the task's image), after validate.sh:
    python3 -m competition.rtsafe.realcode.issue_evidence --logs <validate.sh's log dir> <task dir>...
Writes <task dir>/evidence.md for every task whose start state fails F, and skips a task that has one.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

from competition.rtsafe.realcode.test_failures import cut_paths, failed_check_blocks, failed_tests

MAX_ERRORS = 4
CONTEXT_LINES = 15
COMPILER_ERROR = re.compile(r"^(/ws/\S+?):(\d+):(\d+): error: (.*)$")
CHECK_LOCATION = re.compile(r"^(/ws/\S+?):(\d+):?")


def shown_path(path: str) -> str:
    """A path in the image as a developer of the repository writes it: from the repository root, or from include/."""
    for prefix in (r"^/ws/src/[^/]+/", r"^/ws/install/[^/]+/include/"):
        if re.match(prefix, path):
            return re.sub(prefix, "", path)
    return path


def is_test_file(path: str) -> bool:
    return bool(re.search(r"(^|/)tests?/|_tests?\.(cpp|hpp|h)$|test_[^/]*$", path))


def test_code(image: str, path: str, line: int) -> str:
    """The numbered lines of a test file around line, read from the task's image."""
    first = max(1, line - CONTEXT_LINES)
    text = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", image, "sed", "-n", f"{first},{line + CONTEXT_LINES}p", path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    numbered = "".join(f"{first + i}\t{t}\n" for i, t in enumerate(text.splitlines()))
    return f"{shown_path(path)}, around line {line}:\n```cpp\n{numbered}```"


def build_evidence(image: str, log: Path) -> str:
    lines = (log / "build.log").read_text(errors="replace").splitlines()
    errors: list[str] = []
    contexts: dict[tuple[str, int], str] = {}
    seen: set[str] = set()
    for i, line in enumerate(lines):
        m = COMPILER_ERROR.match(line)
        if not m or m.group(4) in seen:
            continue
        seen.add(m.group(4))
        path, number = m.group(1), int(m.group(2))
        errors.append("\n".join([f"{shown_path(path)}:{number}: error: {m.group(4)}", *lines[i + 1 : i + 3]]))
        if is_test_file(path) and (path, number) not in contexts:
            contexts[(path, number)] = test_code(image, path, number)
        if len(errors) == MAX_ERRORS:
            break
    return (
        "The build fails. The compiler's errors:\n\n```\n"
        + "\n\n".join(errors)
        + "\n```\n"
        + "".join(f"\nTest code that the errors point at, {c}\n" for c in contexts.values())
    )


def test_definition(image: str, repo: str, name: str) -> str:
    """The code of a failed GoogleTest case from its TEST line on, found by its case name in the image."""
    case = re.escape(name.split(".")[-1])
    found = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            image,
            "grep",
            "-rnE",
            "--include=*.cpp",
            "--include=*.hpp",
            "--include=*.h",
            rf"^\s*(TYPED_)?TEST(_F|_P)?\(\s*\w+,\s*{case}\s*\)",
            f"/ws/src/{repo}",
            "/ws/install",
        ],
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if not found:
        return ""
    path, line = found[0].split(":")[:2]
    return test_code(image, path, int(line) + CONTEXT_LINES)


def test_evidence(image: str, repo: str, log: Path) -> str:
    checks: list[str] = []
    contexts: dict[tuple[str, int], str] = {}
    for block in failed_check_blocks(log):
        checks.append("\n".join(cut_paths(line) for line in block))
        m = CHECK_LOCATION.match(block[0])
        if m and (m.group(1), int(m.group(2))) not in contexts:
            contexts[(m.group(1), int(m.group(2)))] = test_code(image, m.group(1), int(m.group(2)))
    if not contexts:  # a failure without a location, such as a thrown exception: show the failed tests' code
        for name in failed_tests(log)[:2]:
            definition = test_definition(image, repo, name)
            if definition:
                contexts[(name, 0)] = definition
    names = ", ".join(failed_tests(log)) or "some tests"
    return (
        f"The build works and these tests fail: {names}.\n\nTheir failed checks:\n\n```\n"
        + "\n\n".join(checks)
        + "\n```\n"
        + "".join(f"\nTest code around a failed check, {c}\n" for c in contexts.values())
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", type=Path, required=True, help="validate.sh's log dir")
    parser.add_argument("tasks", type=Path, nargs="+")
    args = parser.parse_args()
    written = 0
    for folder in args.tasks:
        result = args.logs / f"{folder.name}-none" / "result.json"
        if (folder / "evidence.md").exists() or not result.exists():
            continue
        verdict = json.loads(result.read_text())
        if verdict["F"] == 1:
            continue
        task = json.loads((folder / "task.json").read_text())
        log = result.parent
        text = (
            build_evidence(task["image"], log)
            if verdict["build"] == 0
            else test_evidence(task["image"], task["repo"], log)
        )
        (folder / "evidence.md").write_text(text)
        written += 1
    print(f"{written} evidence files written")  # noqa: T201


if __name__ == "__main__":
    main()
