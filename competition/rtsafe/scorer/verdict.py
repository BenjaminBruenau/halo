"""The verifier's verdict on one candidate kernel.hpp (F, R and R+): score_kernel.sh and the static check
(static_hazards.py) run in a bwrap sandbox, as a typed record."""

import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel

SCORE_KERNEL = Path(__file__).with_name("score_kernel.sh")
REPO_ROOT = Path(__file__).parents[3]
STATIC_CHECK_SECONDS = 300
# Read-only root, a private /tmp for the build, no network and no capabilities: every candidate is model-written code.
# Run as root, bwrap would pass all of root's capabilities on (mount, remount), hence --cap-drop ALL. /proc comes
# read-only with the root bind, because a container that masks parts of /proc refuses a fresh proc mount.
SANDBOX = ("bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--tmpfs", "/tmp", "--setenv", "TMPDIR", "/tmp",
           "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--")


class AllocSite(BaseModel):
    site: str
    allocs: int


class AllocStats(BaseModel):
    cycles: int
    allocating_cycles: int
    allocs: int
    bytes: int
    sites: list[AllocSite]


class HazardSite(BaseModel):
    site: str  # "<wrapped call> in <site>", e.g. "pthread_mutex_lock in Pid::process (kernel.hpp:41)"
    calls: int


class HazardStats(BaseModel):
    hazard_cycles: int
    hazards: int
    sites: list[HazardSite]


class Verdict(BaseModel):
    """The verdict shape RT-SWE-Bench's generator stores per gate."""

    build: int
    F: int
    R: int
    alloc: AllocStats | None
    mismatch: str
    build_error: str


class RuntimeVerdict(Verdict):
    """One line of score_kernel.sh: the stored shape plus the hazard calls librtplus saw in the guarded calls and the
    growth-call marks that ran in them. hazards and marks are None when the test did not run to its end."""

    hazards: HazardStats | None
    marks: list[int] | None
    run_error: str  # exit status and last output lines when the test built but printed no result


class StaticFinding(BaseModel):
    what: str      # e.g. "std::mutex::lock", "new", "std::vector::push_back", or "unparsed: <error>"
    function: str  # the kernel function it is in
    line: int      # in kernel.hpp
    start: int     # byte offsets of the call in kernel.hpp
    end: int


class FunctionSpan(BaseModel):
    name: str
    first_line: int  # in kernel.hpp
    last_line: int


class StaticReport(BaseModel):
    """static_hazards.py's result. Hazards always fail R+. A growth call fails it only if it never ran under the
    guard, because then malloc-guard never judged it. functions: the kernel.hpp functions the guarded calls reach."""

    hazards: list[StaticFinding]
    growth_calls: list[StaticFinding]
    functions: list[FunctionSpan]


class ScoredVerdict(Verdict):
    """Rplus: R, no hazard call in any guarded call (runtime), no blocking or explicit heap call on any path the
    guarded calls can reach (static), and every growth call on those paths ran in a guarded call at least once.
    growth_not_run is None when R+ failed before that check."""

    hazards: HazardStats | None
    static_hazards: list[StaticFinding]
    growth_not_run: list[StaticFinding] | None
    Rplus: int
    run_error: str = ""


def score_runtime(kernel_dir: Path, candidate: Path | None, malloc_guard: Path,
                  source: bytes | None) -> RuntimeVerdict:
    """score_kernel.sh in the sandbox, on the candidate file or, when candidate is None, on source via stdin."""
    result = subprocess.run(
        [*SANDBOX, "bash", str(SCORE_KERNEL), str(kernel_dir), "-" if candidate is None else str(candidate)],
        input=source, capture_output=True, check=True, env={**os.environ, "MALLOC_GUARD": str(malloc_guard)},
    )
    # The test prints values computed by model-written code, which can be any bytes. Only the last line, the
    # verdict JSON that score_kernel.sh writes, is parsed.
    return RuntimeVerdict.model_validate_json(result.stdout.decode(errors="replace").strip().splitlines()[-1])


def static_check(kernel_dir: Path, candidate: Path, malloc_guard: Path) -> StaticReport:
    """static_hazards.py in the sandbox."""
    command = [*SANDBOX, sys.executable, "-m", "competition.rtsafe.scorer.static_hazards", str(kernel_dir),
               str(candidate), str(malloc_guard)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, cwd=REPO_ROOT,
                                timeout=STATIC_CHECK_SECONDS)
    except subprocess.TimeoutExpired:  # model-written code can make the parse run long: fail closed
        timed_out = StaticFinding(what="static check timed out", function="", line=0, start=0, end=0)
        return StaticReport(hazards=[timed_out], growth_calls=[], functions=[])
    return StaticReport.model_validate_json(result.stdout)


def _marked(source: bytes, growth_calls: list[StaticFinding]) -> bytes:
    """source with growth call i wrapped as (rtplus_mark(i), call). The comma keeps the call's value and type. Nested
    calls can share a start offset, so wrappers open outermost first."""
    closes: dict[int, int] = defaultdict(int)
    opens: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for site, call in enumerate(growth_calls):
        closes[call.end] += 1
        opens[call.start].append((call.end - call.start, site))
    parts, last = [b'#include "rtplus/hazards.h"\n'], 0
    for offset in sorted(closes.keys() | opens.keys()):
        parts += [source[last:offset], b")" * closes[offset]]
        parts += [f"(rtplus_mark({site}), ".encode() for _, site in sorted(opens[offset], reverse=True)]
        last = offset
    parts.append(source[last:])
    return b"".join(parts)


def _growth_not_run(kernel_dir: Path, candidate: Path, malloc_guard: Path,
                    growth_calls: list[StaticFinding]) -> list[StaticFinding]:
    if not growth_calls:
        return []
    marked = score_runtime(kernel_dir, None, malloc_guard, _marked(candidate.read_bytes(), growth_calls))
    ran = set(marked.marks or []) if marked.build == 1 else set()  # a marked build that fails proves nothing
    return [call for site, call in enumerate(growth_calls) if site not in ran]


def score_kernel(kernel_dir: Path, candidate: Path, malloc_guard: Path) -> ScoredVerdict:
    """Compile candidate as kernel.hpp into kernel_dir/test.cpp inside the sandbox, run it and return the verdict.
    candidate must lie outside /tmp, which the sandbox replaces."""
    runtime = score_runtime(kernel_dir, candidate, malloc_guard, None)
    static = (static_check(kernel_dir, candidate, malloc_guard) if runtime.build == 1
              else StaticReport(hazards=[], growth_calls=[], functions=[]))
    passed_so_far = (runtime.R == 1 and runtime.hazards is not None and runtime.hazards.hazard_cycles == 0
                     and not static.hazards)
    not_run = _growth_not_run(kernel_dir, candidate, malloc_guard, static.growth_calls) if passed_so_far else None
    return ScoredVerdict(**runtime.model_dump(exclude={"marks"}), static_hazards=static.hazards,
                         growth_not_run=not_run, Rplus=int(passed_so_far and not not_run))
