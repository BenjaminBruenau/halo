"""A patch without its changes to test files, as in SWE-bench: a patch must not pass by changing the tests.
scorable_patch.py <patch> <patch to score> <list of dropped files>"""

import re
import sys
from pathlib import Path

TEST_FILE = re.compile(r"(^|/)tests?/")


def main() -> None:
    patch, scored, dropped = map(Path, sys.argv[1:4])
    keep, drop = [], []
    for block in re.split(r"(?m)^(?=diff --git )", patch.read_text(errors="replace")):
        m = re.match(r"diff --git a/(\S+)", block)
        if m and TEST_FILE.search(m.group(1)):
            drop.append(m.group(1))
        else:
            keep.append(block)
    scored.write_text("".join(keep))
    dropped.write_text("\n".join(drop))


if __name__ == "__main__":
    main()
