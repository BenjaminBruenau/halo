"""Coverage of the real-time path: the share of lines in the kernel.hpp functions that the guarded calls can reach
(static_hazards.py) that the test runs completely (gcov, coverage_kernel.sh). A line counts as run only when every
basic block on it ran, so `if (rare) { x(); }` on one line counts as missed while rare stays false. The task
generator requires a high share for a reference, so that each task's test drives the rare branches too."""

import os
import subprocess
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.scorer.verdict import SANDBOX, static_check

COVERAGE_KERNEL = Path(__file__).with_name("coverage_kernel.sh")


class GcovLine(BaseModel):
    line_number: int
    count: int
    unexecuted_block: bool


class GcovFile(BaseModel):
    file: str
    lines: list[GcovLine]


class GcovReport(BaseModel):
    files: list[GcovFile]


class LineCoverage(BaseModel):
    functions: list[str]  # the real-time functions of kernel.hpp
    lines: int  # their executable lines
    missed: list[int]  # those not run completely

    @property
    def fraction(self) -> float:
        """0 when the real-time path has no line, so a test that reaches no kernel function never passes."""
        return 0.0 if self.lines == 0 else 1.0 - len(self.missed) / self.lines


def _kernel_lines(kernel_dir: Path, candidate: Path, malloc_guard: Path) -> dict[int, bool] | None:
    """{line: ran completely} for kernel.hpp, or None when the instrumented build or test run failed. A template line
    appears once per instantiation and counts as run when one of them ran completely."""
    result = subprocess.run([*SANDBOX, "bash", str(COVERAGE_KERNEL), str(kernel_dir), str(candidate)],
                            capture_output=True, text=True, check=True,
                            env={**os.environ, "MALLOC_GUARD": str(malloc_guard)})
    if not result.stdout.strip():
        return None
    report = GcovReport.model_validate_json(result.stdout)
    kernel = next(f for f in report.files if Path(f.file).name == "kernel.hpp")
    ran: dict[int, bool] = {}
    for line in kernel.lines:
        complete = line.count > 0 and not line.unexecuted_block
        ran[line.line_number] = ran.get(line.line_number, False) or complete
    return ran


def rt_line_coverage(kernel_dir: Path, candidate: Path, malloc_guard: Path) -> LineCoverage | None:
    """The coverage of candidate's real-time functions by kernel_dir/test.cpp, or None when the instrumented build or
    run failed. candidate must lie outside /tmp, which the sandbox replaces."""
    ran = _kernel_lines(kernel_dir, candidate, malloc_guard)
    if ran is None:
        return None
    spans = static_check(kernel_dir, candidate, malloc_guard).functions
    rt_lines = sorted(n for n in ran if any(s.first_line <= n <= s.last_line for s in spans))
    return LineCoverage(functions=[s.name for s in spans], lines=len(rt_lines),
                        missed=[n for n in rt_lines if not ran[n]])
