"""The failed tests of a real-code scorer run and the output of their failed checks, for the issue text of a task
whose start state fails tests. score_task.sh keeps each package's whole ctest output in the run's test.log."""

import re
from pathlib import Path

MAX_NAMES = 10
MAX_BLOCKS = 3
BLOCK_LINES = 12
# The first line of a failed check in GoogleTest (a thrown exception included), doctest and Catch2, and a failed assert.
FAILED_CHECK = re.compile(r"^(\S+:\d+:? (Failure$|ERROR: |FAILED:|.*[Aa]ssert)|unknown file: Failure$)")


def test_output(log: Path) -> str:
    text = (log / "test.log").read_text(errors="replace") if (log / "test.log").exists() else ""
    return re.sub(r"(?m)^\d+: ?", "", text)  # ctest's test-number prefix on every line of a test's output


def failed_tests(log: Path) -> list[str]:
    """GoogleTest's failed test cases, or ctest's failed tests where no test case is named."""
    text = test_output(log)
    cases = sorted(set(re.findall(r"^\[  FAILED  \] ([\w./]+)(?:, where .*)? \(\d+ ms\)", text, re.M)))
    return cases or sorted(set(re.findall(r"^\s+\d+ - (\S+) \(", text, re.M)))


def failed_check_blocks(log: Path) -> list[list[str]]:
    """The lines of each distinct failed check, up to MAX_BLOCKS, with paths as the image has them."""
    lines = test_output(log).splitlines()
    blocks: list[list[str]] = []
    for i, line in enumerate(lines):
        if not FAILED_CHECK.match(line):
            continue
        block = [line]
        for following in lines[i + 1 : i + BLOCK_LINES]:
            if not following.strip() or FAILED_CHECK.match(following):
                break
            block.append(following)
        if block not in blocks:
            blocks.append(block)
        if len(blocks) == MAX_BLOCKS:
            break
    return blocks


def cut_paths(line: str) -> str:
    """A line with every path in the image cut to its file name."""
    return re.sub(r"/ws/\S*/", "", line)


def failed_checks(log: Path) -> str:
    """The first lines of each distinct failed check, with paths in the image cut to the file name."""
    return "\n\n".join("\n".join(cut_paths(line) for line in block) for block in failed_check_blocks(log))


def what_fails(log: Path) -> str:
    """One paragraph naming the failed tests, then their failed checks in a code block."""
    names = failed_tests(log)
    shown = ", ".join(f"`{n}`" for n in names[:MAX_NAMES]) or "some of the package's tests"
    more = f" and {len(names) - MAX_NAMES} more" if len(names) > MAX_NAMES else ""
    verb, its = ("fails", "Its") if len(names) == 1 else ("fail", "Their")
    checks = failed_checks(log)
    return f"On the current code {shown}{more} {verb}." + (
        f" {its} output:\n\n```\n{checks}\n```\n" if checks else "\n"
    )
