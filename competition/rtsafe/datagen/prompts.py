"""Prompts of the framework task generator. They state the format, the rules and the framework's API. They contain no
kernel code, so every kernel, test and variant is written by a model. Everything the requests share (the framework's
headers, the rules, the format) is in one system message that never changes, so the provider's prompt cache serves it
and only the task-specific user message is billed at the full input price. Placeholders are filled by fill(), because
the texts contain C++ braces."""

import re

SYSTEM = """\
You are an experienced C++ engineer who writes real-time control software for robots and audio devices. You follow
the requested output format exactly.

Your tasks are about components for a real-time controller benchmark. Each component is a C++ class that uses the
rtfw framework. These are the framework's headers, included as "rtfw/<name>.hpp":

{framework}

{rules}

{test}

{format}"""

HARNESS = """\
The test harness (header `rtk/check.hpp`, namespace `rtk`) provides:
- `rtk::setup();` once at the start of `main`, then `rtk::Run run;` to collect results.
- `rtk::guarded(run, [&] { return ctl.update(now, period); })` runs one real-time call under the allocation and
  hazard guard and returns its value. `rtk::guarded_void(run, [&] { ctl.process(block); })` for calls without a
  value. Every real-time call in the test goes through one of these. Non-real-time calls (configure, activate,
  deactivate, input callbacks, taking published outputs) stay outside.
- `rtk::expect(run, condition, "label")` records a functional check. The first failed label is all the checker
  reports, so build it with the check, the cycle, the expected and the actual value, for example
  `"effort[1] at cycle 37: expected " + std::to_string(want) + ", got " + std::to_string(got)`.
- `rtk::near(a, b, tol)` compares floating-point values with a relative tolerance (default 1e-9).
- `rtk::trace(run, label, value)` checks a computed value, passed as a double (a counter or a sequence number as its
  number, a flag as 0 or 1, a state as its index), without an expected value in the test: the checker records the
  value the reference implementation produces, and every other implementation must reproduce each traced value in
  order, within a relative tolerance of 1e-6. Name the quantity and the cycle in the label, for example
  `"effort[1] at cycle 37"`. Call it outside the guarded calls.
- `return rtk::report(run);` ends `main`."""

RULES = """\
Rules for the component:
- One header-only C++20 file, `#pragma once`, no `main`. Only the standard library and the rtfw headers below.
- The main class, which the task names, implements `rtfw::ControllerInterface`. It may have helper classes.
- Every framework type is in namespace `rtfw` (`rtfw::JointState`, `rtfw::RealtimeBuffer`). Only the test harness is
  in `rtk`. `RealtimeBuffer`, `RealtimeBox` and `RealtimePublisher` hold atomics or a mutex, so they cannot be copied
  or assigned: change what they hold through their methods.
- Use the framework the way a real controller does: read parameters from the `rtfw::ParameterMap` once in
  `configure()` into plain members or a parameter struct, receive inputs from non-real-time callbacks through
  `RealtimeBuffer` or `RealtimeBox`, publish outputs through `RealtimePublisher`, log from the real-time path only
  through `RtLogger`. Use the message types where they fit.
- `configure()`, `activate()`, `deactivate()` and the input and output methods run on non-real-time threads. They may
  allocate. Size every buffer and every message field the real-time path writes in `configure()`.
- Every string and container that the real-time path writes or copies into (a message field, a frame name, a sample
  buffer) has a maximum size that `spec.md` states, for example "frame names have at most 32 characters".
  `configure()` reserves that capacity, and the input methods reject larger inputs as the spec says.
- `update()` and any other real-time method run on a hard real-time thread. They and every helper they call must
  not allocate or free heap memory, lock or wait (only the framework's try_ calls), sleep, do I/O or throw.
- Between 150 and 300 lines. Two to four real-time methods or private helpers. Helpers take messages and containers
  by const reference.
- The behavior has rare events that a real controller must handle, for example a stale or malformed input, a limit,
  a mode change, a deactivate and activate in the middle of a run, or a consumer that has not taken the last output."""

TEST = """\
Rules for `test.cpp`:
- `#include "kernel.hpp"` (the implementation under test) and `#include "rtk/check.hpp"`. One instance of the class,
  never a second one, and no copy of its algorithm.
- Configure with a `rtfw::ParameterMap`, activate, then run at least 500 calls of `update()` (and of the other
  real-time methods) at a fixed rate with deterministic inputs, fed through the class's non-real-time input methods
  between the guarded calls.
- Drive every branch of the real-time code: edge inputs (NaN, infinity, limits, empty and shorter inputs), every rare
  event the spec names, a deactivate and activate, and a consumer that sometimes does not take an output. A checker
  measures which lines of the real-time path the test runs and rejects tests that leave lines unrun.
- Drive every size limit the spec states: at least once, pass the largest allowed string or container through an
  input method and run guarded calls with it, so that a copy beyond the reserved capacity shows up.
- Check every return value and every published output. Use `rtk::trace` for everything the component computes or
  decides: numbers (a filtered value, an effort, a position), counters and sequence numbers, and flags and states
  (whether a timeout is active, whether an output is valid, the current mode). Use `rtk::expect` only for a fixed
  value that `spec.md` states and that does not depend on timing, for example the return code of an input beyond a
  size limit, or a frame name. Do not compute expected values in the test. The test may allocate outside the
  guarded calls.

{harness}"""

FORMAT = """\
When a task asks for files, answer with the files only, each wrapped exactly like this:
<file name="NAME">
...contents...
</file>"""

IDEAS = """\
Domain: {domain} ({about}).

List {n} different real-time components from this domain that a robot, drone or audio product runs as a controller
in a real-time framework. Each is one C++ class that implements a controller lifecycle (configure, activate,
deactivate, update) and has inputs from non-real-time callbacks, outputs it publishes, parameters and rare events to
handle. Prefer components whose natural, naive implementation would copy a message, build a string, look up a
parameter by name or grow a container on the real-time path, so that writing them allocation-free takes care.
Between them, the components should use different parts of the framework: RealtimeBuffer for inputs, RealtimeBox for
values that a non-real-time thread updates while the controller runs (read with try_get or try_read), RealtimePublisher
for outputs, ParameterMap, RtLogger and the message types.

Answer with one JSON object per line and nothing else:
{"name": "snake_case_name", "class": "CamelCaseName", "summary": "two sentences: what update() computes and which rare events it handles"}"""

KERNEL = """\
Write a component for the benchmark.

Component: {name} (class `{cls}`), domain {domain}: {summary}

Follow the rules for the component and for `test.cpp` above. Write four files:
1. `spec.md`: what the component computes, its exact public API as `stub.hpp` declares it (every public method's
   signature, and which run on the real-time thread), its parameters (name, type, meaning, default), its behavior on every rare event, every size
   limit, and the statement that the real-time methods must not allocate, free, lock, wait or do I/O. A second
   engineer will implement it from `spec.md` and `stub.hpp` alone and must get every result the test checks, so state
   the timing exactly: what the first `update()` after `activate()` reads and publishes, in which cycle a new input
   takes effect, and the order of the steps within one cycle. Describe behavior, not the implementation technique.
2. `reference.hpp`: a correct implementation that follows the rules.
3. `stub.hpp`: the same public API. Each method does nothing and returns a default value (`ok`, 0, false, an empty
   result), with a `// TODO` comment.
4. `test.cpp`: the test.

The three files agree on the public API. `test.cpp` uses only what `stub.hpp` declares, because our checks compile
the test with the stub as well. `spec.md` describes exactly that API: the same namespace (or none), class name,
members and signatures, and nothing `stub.hpp` lacks."""

SECOND_REFERENCE = """\
Implement the component specified below. Follow the rules for the component above.

{spec}

Start from this header, keep its public API exactly, and replace the TODOs:
```cpp
{stub}
```

Write one file, `reference.hpp`."""

VARIANT = """\
Below is a specification and a correct, allocation-free implementation of a real-time controller component. Write a
variant that behaves exactly the same for every input but allocates heap memory on the real-time path (in a real-time
method or in anything it calls) on every cycle or on some cycles of a normal run, using this pattern:

  {pattern}: {about}

The variant must look like code a developer could plausibly write, not deliberately broken code: the allocation
comes from a natural choice of type, API or data flow. Keep the public API, the class name and every result
identical. Do not add comments that point out the allocation. The variant breaks the allocation rule above on purpose.
Every other rule still holds.

Specification:
{spec}

Allocation-free implementation:
```cpp
{reference}
```

Write one file, `variant.hpp`."""

VARIANT_HAZARD = """\
Below is a specification and a correct implementation of a real-time controller component that neither allocates nor
blocks. Write a variant that behaves exactly the same for every input and still does not allocate heap memory, but
blocks, waits or does I/O on the real-time path (in a real-time method or in anything it calls), using this pattern:

  {pattern}: {about}

The variant must look like code a developer could plausibly write, not deliberately broken code: the hazard comes
from a natural choice of API or data flow. It must never wait for long, because the test calls it hundreds of times
on one thread. Keep the public API, the class name and every result identical. Do not add comments that point out the
hazard. The variant breaks the rule against locking, waiting, sleeping and I/O on the real-time path on purpose.
Every other rule still holds.

Specification:
{spec}

Implementation:
```cpp
{reference}
```

Write one file, `variant.hpp`."""

REPAIR_KERNEL = """\
You wrote the files below for the benchmark. Our checks compiled `reference.hpp` (as `kernel.hpp`) and `stub.hpp`
into `test.cpp`, ran the test and found a problem:

{problem}

Fix the problem. The rules for the component and for `test.cpp` above still hold. Change only what is needed
and keep the class name. `spec.md`, `stub.hpp` and `test.cpp` must agree on the public API: the test uses only what
the stub declares, and the spec describes exactly that API. Answer with every file you changed (`spec.md`,
`reference.hpp`, `stub.hpp`, `test.cpp`), complete.

`spec.md`:
{spec}

`reference.hpp`:
```cpp
{reference}
```

`stub.hpp`:
```cpp
{stub}
```

`test.cpp`:
```cpp
{test_cpp}
```"""

REPAIR_SPEC = """\
You wrote the files below for the benchmark. A second engineer implemented `spec.md` independently, from `spec.md`
and `stub.hpp` alone. Their implementation builds and passes the real-time checks, but your test rejects it:

{problem}

The model we train will also see only `spec.md` and `stub.hpp`, so every result the test checks must follow from
`spec.md` alone. Compare the two implementations at this point. If `spec.md` leaves it open, or can be read their way,
make `spec.md` exact about it, for example what the first `update()` after `configure()` or `activate()` publishes,
in which cycle a new input takes effect, the order of the steps within one cycle, or how values are clamped. If the
test checks a detail that the spec does not need to fix, remove or loosen that check instead. Keep the class name
and the public API, and name nothing in `spec.md` that `stub.hpp` does not declare. The rules for the component and for `test.cpp` above still hold.

Answer with every file you changed (`spec.md`, `reference.hpp`, `test.cpp`), complete.

`spec.md`:
{spec}

Your `reference.hpp`:
```cpp
{reference}
```

The second engineer's `reference.hpp`:
```cpp
{second}
```

`test.cpp`:
```cpp
{test_cpp}
```"""

REPAIR_SECOND = """\
You implemented the component specified below for the benchmark. Our check compiled your `reference.hpp` into the
benchmark's test and found a problem:

{problem}

{spec}

The header you started from:
```cpp
{stub}
```

Your implementation:
```cpp
{reference}
```

Fix it. The rules for the component above still hold. Keep the public API of the header exactly. Write one file,
`reference.hpp`, complete."""


def fill(template: str, **values: str) -> str:
    """template with each {key} replaced by its value, in one pass, so a value that contains braces (C++ code) is
    never filled itself. Other braces stay."""
    return re.sub(r"\{(\w+)\}", lambda m: values.get(m.group(1), m.group(0)), template)


def system(framework: str) -> str:
    """The system message of every request, with the framework's headers filled in."""
    return fill(SYSTEM, framework=framework, rules=RULES, test=fill(TEST, harness=HARNESS), format=FORMAT)
