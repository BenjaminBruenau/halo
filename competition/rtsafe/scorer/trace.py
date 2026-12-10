"""The trace oracle of generated tasks. A test passes each computed result to rtk::trace (include/rtk/check.hpp)
instead of computing its expected value itself. The generator records the values the reference computes and stores
them beside test.cpp as expected_trace.hpp. Every later build of the test (second reference, stub, mutants, variants,
a model's answer) must then reproduce them in order, within a relative tolerance of 1e-6."""

import math
import os
import subprocess
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.scorer.verdict import SANDBOX

TRACE_KERNEL = Path(__file__).with_name("trace_kernel.sh")
EXPECTED_TRACE = "expected_trace.hpp"
TRACE_LINE = "[rtk-trace] "


class TracedValue(BaseModel):
    label: str  # as the test printed it, undecodable bytes kept as surrogates
    value: float


def record_trace(kernel_dir: Path, candidate: Path, malloc_guard: Path) -> list[TracedValue] | None:
    """The values kernel_dir/test.cpp traces with candidate, in order, or None when the build or the run failed.
    candidate must lie outside /tmp, which the sandbox replaces."""
    result = subprocess.run([*SANDBOX, "bash", str(TRACE_KERNEL), str(kernel_dir), str(candidate)],
                            capture_output=True, check=True, env={**os.environ, "MALLOC_GUARD": str(malloc_guard)})
    lines = result.stdout.decode("utf-8", "surrogateescape").splitlines()
    if not any(line.startswith("[rtswe] functional_ok=") for line in lines):
        return None
    values = []
    for line in lines:
        if line.startswith(TRACE_LINE):
            number, _, label = line.removeprefix(TRACE_LINE).partition(" ")
            values.append(TracedValue(label=label, value=float.fromhex(number)))
    return values


def _cpp_string(label: str) -> str:
    """A C++ string literal with the label's exact bytes: printable ASCII as is, everything else as octal escapes."""
    chars = [chr(b) if 0x20 <= b < 0x7F and chr(b) not in '"\\?' else f"\\{b:03o}"
             for b in label.encode("utf-8", "surrogateescape")]
    return '"' + "".join(chars) + '"'


def _cpp_double(value: float) -> str:
    """A C++ literal that reads back to exactly value."""
    if math.isnan(value):
        return "std::numeric_limits<double>::quiet_NaN()"
    if math.isinf(value):
        return ("-" if value < 0 else "") + "std::numeric_limits<double>::infinity()"
    return value.hex()


def write_expected_trace(kernel_dir: Path, values: list[TracedValue]) -> None:
    """kernel_dir/expected_trace.hpp, which every later build of kernel_dir/test.cpp must reproduce."""
    rows = "".join(f"  {{{_cpp_string(v.label)}, {_cpp_double(v.value)}}},\n" for v in values)
    (kernel_dir / EXPECTED_TRACE).write_text(
        "// The values test.cpp passes to rtk::trace, recorded from reference.hpp by the task generator.\n"
        "#pragma once\n\nnamespace rtk::expected_trace\n{\n\n"
        f"inline constexpr std::size_t count = {len(values)};\n"
        f"inline constexpr TraceValue values[] = {{\n{rows}  {{nullptr, 0.0}},\n}};\n\n"
        "}  // namespace rtk::expected_trace\n")
