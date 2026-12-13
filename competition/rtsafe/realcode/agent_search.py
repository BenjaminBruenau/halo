"""Print every line under a file or folder that a regular expression finds, as the agent's search tool shows it.

    python agent_search.py <repository> <file or folder in it> <expression>

This is a program of its own because the expression comes from a model: some expressions keep Python busy for hours on one
line, which cannot be interrupted and would hold up every other session. The caller ends this program after a time limit.
"""

import re
import sys
from pathlib import Path


def main() -> None:
    root, start, regex = Path(sys.argv[1]), Path(sys.argv[2]), re.compile(sys.argv[3])
    sys.stdout.reconfigure(encoding="utf-8")
    files = [start] if start.is_file() else sorted(p for p in start.rglob("*") if p.is_file())
    for file in files:
        name = file.relative_to(root)
        if ".git" in name.parts or file.is_symlink():
            continue
        for n, line in enumerate(file.read_text(errors="replace").splitlines(), start=1):
            if regex.search(line):
                print(f"{name}:{n}: {line.strip()[:200]}")


if __name__ == "__main__":
    main()
