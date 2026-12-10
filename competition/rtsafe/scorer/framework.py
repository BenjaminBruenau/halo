"""The rtfw framework headers (include/rtfw/) that framework-level kernels include: their folder, and their text for
the prompts of the task generator and the eval."""

import re
from pathlib import Path

FRAMEWORK_DIR = Path(__file__).with_name("include") / "rtfw"
FRAMEWORK_INCLUDE = re.compile(r'#include\s*"rtfw/')


def framework_headers() -> str:
    """Every rtfw header as a fenced block under its include path."""
    return "\n\n".join(f"`rtfw/{p.name}`:\n```cpp\n{p.read_text().rstrip()}\n```"
                       for p in sorted(FRAMEWORK_DIR.glob("*.hpp")))


def uses_framework(source: str) -> bool:
    return FRAMEWORK_INCLUDE.search(source) is not None
