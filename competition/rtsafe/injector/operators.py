"""Allocation and hazard injections. Each allocation operator rewrites an allocation-free kernel so that one real-time
method allocates, in a way a reader has to look for: a copy behind a getter or a parameter type, a log message built
before its level check, a string-keyed map, a history buffer that grows only on early cycles. Each hazard operator
makes one real-time method lock, wait or do I/O without allocating, which R+ rejects and R does not: a mutex around
the method, a RealtimeBox call that waits for its mutex, a rare diagnostic print. The partial operator replaces the
body of one real-time method with a TODO, for implement tasks on an otherwise complete kernel, and may run several
times on one kernel. The verifier keeps only
results that show the intended fault, so an operator may propose an edit that turns out wrong."""

import random
import re
from collections.abc import Callable

from pydantic import BaseModel

from competition.rtsafe.injector.kernel_source import KernelSource, MemberRead, Method

READ_CALL = re.compile(rb"\s*\.\s*(size|empty|front|back)\s*\(\s*\)")
MEMBER = re.compile(rb"\s*\.\s*[A-Za-z_]\w*\b(?!\s*\()")
NEXT_MEMBER = re.compile(rb"\s*\.")
TRY_GET = re.compile(rb"\s*\.\s*try_get\s*\(\s*([A-Za-z_][\w.]*)\s*\)")
TRY_CALL = re.compile(rb"\s*\.\s*try_(get|set)\s*\(\s*([A-Za-z_][\w.]*)\s*\)")
WRITE_AFTER = re.compile(rb"\s*(=(?!=)|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>=|\+\+|--)")
SUBSCRIPTABLE = re.compile(r"^(const )?std::(vector|basic_string|deque)<")
THROTTLE = 64
HISTORY = 128


class Edit(BaseModel):
    start: int
    end: int
    text: bytes


class Injection(BaseModel):
    op: str
    method: str
    rare: bool
    edits: list[Edit]
    members: list[str]
    includes: list[str]
    site: str


class Draft(BaseModel):
    """What the injections of one variant have taken so far: member names, the starts of rewritten reads and the
    methods whose body became a TODO."""

    names: set[str]
    reads: set[int]
    emptied: set[str]


def _fresh(draft: Draft, candidates: list[str]) -> str:
    name = next(c for c in candidates if c not in draft.names)
    draft.names.add(name)
    return name


def _stem(field: str) -> str:
    return field.removeprefix("m_").removeprefix("_").removesuffix("_") or "values"


def _subscript_end(source: bytes, pos: int) -> int | None:
    """Offset just after the `[...]` that starts at pos (after spaces), or None."""
    i = pos
    while i < len(source) and source[i:i + 1].isspace():
        i += 1
    if source[i:i + 1] != b"[":
        return None
    depth = 0
    for j in range(i, len(source)):
        depth += {b"[": 1, b"]": -1}.get(source[j:j + 1], 0)
        if depth == 0:
            return j + 1
    return None


def _is_read(source: bytes, read: MemberRead, end: int) -> bool:
    before = source[:read.start].rstrip()
    address_of = before.endswith(b"&") and not before.endswith(b"&&")
    return not (address_of or before.endswith((b"++", b"--")) or WRITE_AFTER.match(source, end))


def _member_read_end(source: bytes, read: MemberRead) -> int | None:
    """The end of `field.member` or `field.member[i]` when the expression only reads it, else None."""
    member = MEMBER.match(source, read.end)
    if member is None:
        return None
    end = _subscript_end(source, member.end()) or member.end()
    if NEXT_MEMBER.match(source, end) and not READ_CALL.match(source, end):
        return None  # a call on the member that may change it
    return end if _is_read(source, read, end) else None


def _reads(ks: KernelSource, method: Method, draft: Draft, subscript_only: bool) -> list[tuple[MemberRead, int]]:
    """Reads of heap-owning fields in method that a copy can serve: (read, end of the read expression). Containers are
    read through [] or a const call, other classes (messages) through a member."""
    out = []
    for read in method.member_reads:
        field = ks.field(read.field)
        if read.start in draft.reads or not field.owns_heap:
            continue
        if not field.heap_container:
            end = None if subscript_only else _member_read_end(ks.source, read)
            if end is not None:
                out.append((read, end))
            continue
        sub_end = _subscript_end(ks.source, read.end) if SUBSCRIPTABLE.match(field.canonical) else None
        if sub_end is not None and _is_read(ks.source, read, sub_end):
            out.append((read, sub_end))
        elif not subscript_only and READ_CALL.match(ks.source, read.end) and _is_read(ks.source, read, read.end):
            out.append((read, read.end))
    return out




def _value(ks: KernelSource, method: Method) -> str | None:
    """A numeric value the method can see at its start: a parameter, else a numeric field."""
    params = [p.name for p in method.params if p.numeric and p.name]
    fields = [f.name for f in ks.fields if f.numeric]
    return (params or fields or [None])[0]


def _statement(ks: KernelSource, method: Method, lines: list[str], rng: random.Random) -> Edit:
    """Insert lines before a top-level statement of the method body, chosen at random, in that line's indentation."""
    if not method.statements:
        return Edit(start=method.body_start, end=method.body_start,
                    text=b"".join(b"\n        " + line.encode() for line in lines))
    at = rng.choice(method.statements)
    indent = ks.source[ks.source.rfind(b"\n", 0, at) + 1:at]
    indent = indent if indent.isspace() else b"        "
    return Edit(start=at, end=at, text=b"".join(line.encode() + b"\n" + indent for line in lines))


def _mutable(method: Method) -> str:
    """A const method may change the injected member only if it is mutable."""
    return "mutable " if method.const else ""


def _rt_methods(ks: KernelSource, static_ok: bool) -> list[Method]:
    return [m for m in ks.methods if m.name in ks.rt_methods and (static_ok or not m.static)]


def getter_copy(ks: KernelSource, rng: random.Random, draft: Draft) -> Injection | None:
    options = [(m, r, end) for m in _rt_methods(ks, static_ok=False) for r, end in _reads(ks, m, draft, False)]
    if not options:
        return None
    method, read, _ = rng.choice(options)
    field = ks.field(read.field)
    stem = _stem(field.name)
    name = _fresh(draft, [stem, f"{stem}_values", f"current_{stem}"])
    draft.reads.add(read.start)
    return Injection(op="getter_copy", method=method.name, rare=False,
                     edits=[Edit(start=read.start, end=read.end, text=f"{name}()".encode())],
                     members=[f"{field.type} {name}() const {{ return {field.name}; }}"], includes=[],
                     site=f"{method.name} reads {field.name} through {name}(), which returns a copy")


def element_copy(ks: KernelSource, rng: random.Random, draft: Draft) -> Injection | None:
    options = [(m, r, end) for m in _rt_methods(ks, static_ok=True) for r, end in _reads(ks, m, draft, True)]
    if not options:
        return None
    method, read, end = rng.choice(options)
    field = ks.field(read.field)
    name = _fresh(draft, ["element_at", "value_at", "item_at"])
    index = ks.source[ks.source.index(b"[", read.end) + 1:end - 1].decode()
    draft.reads.add(read.start)
    return Injection(op="element_copy", method=method.name, rare=False,
                     edits=[Edit(start=read.start, end=end, text=f"{name}({field.name}, {index})".encode())],
                     members=[f"static {field.type}::value_type {name}({field.type} values, std::size_t index) "
                              f"{{ return values[index]; }}"],
                     includes=[], site=f"{method.name} reads {field.name} through {name}(), which takes it by value")


def log_message(ks: KernelSource, rng: random.Random, draft: Draft, rare: bool) -> Injection | None:
    options = [m for m in _rt_methods(ks, static_ok=False) if _value(ks, m)]
    if not options:
        return None
    method = rng.choice(options)
    value = _value(ks, method)
    if "log_" in draft.names:
        return None
    draft.names.add("log_")
    text = f"{ks.class_name}::{method.name}: {value} = "
    call = f'log_.debug("{text}" + std::to_string({value}));'
    members = ["rtk::Logger log_;"]
    if rare:
        counter = _fresh(draft, ["log_calls_", "log_counter_"])
        lines = [f"if (++{counter} % {THROTTLE} == 0) {{", f"    {call}", "}"]
        members.append(f"{_mutable(method)}std::size_t {counter} = 0;")
    else:
        lines = [call]
    return Injection(op="log_message_rare" if rare else "log_message", method=method.name, rare=rare,
                     edits=[_statement(ks, method, lines, rng)], members=members,
                     includes=['"rtk/log.hpp"', "<string>"],
                     site=f"{method.name} builds a debug message string{' every ' + str(THROTTLE) + 'th call' if rare else ''}"
                          " before the logger checks its level")


def stats_map(ks: KernelSource, rng: random.Random, draft: Draft) -> Injection | None:
    options = [m for m in _rt_methods(ks, static_ok=False) if _value(ks, m)]
    if not options:
        return None
    method = rng.choice(options)
    value = _value(ks, method)
    name = _fresh(draft, ["stats_", "metrics_"])
    key = f"{ks.class_name}.{method.name}.{value}"
    key = key if len(key) > 15 else key + ".last_value"
    return Injection(op="stats_map", method=method.name, rare=False,
                     edits=[_statement(ks, method, [f'{name}["{key}"] = static_cast<double>({value});'], rng)],
                     members=[f"{_mutable(method)}std::map<std::string, double> {name};"],
                     includes=["<map>", "<string>"],
                     site=f"{method.name} stores {value} in {name} under a string key built each call")


def history_growth(ks: KernelSource, rng: random.Random, draft: Draft) -> Injection | None:
    options = [m for m in _rt_methods(ks, static_ok=False) if _value(ks, m)]
    if not options:
        return None
    method = rng.choice(options)
    value = _value(ks, method)
    name = _fresh(draft, ["recent_values_", "history_"])
    lines = [f"if ({name}.size() == {HISTORY}) {{", f"    {name}.erase({name}.begin());", "}",
             f"{name}.push_back(static_cast<double>({value}));"]
    return Injection(op="history_growth", method=method.name, rare=True, edits=[_statement(ks, method, lines, rng)],
                     members=[f"{_mutable(method)}std::vector<double> {name};"], includes=["<vector>"],
                     site=f"{method.name} appends to {name}, which grows on early cycles until it holds {HISTORY}")


def drop_reference(ks: KernelSource, rng: random.Random, draft: Draft) -> Injection | None:
    """Remove the `&` of a const reference to a container: a one-character copy. Parameters only of helpers, because
    the methods the test calls keep their public signature."""
    options = [(m, b) for m in _rt_methods(ks, static_ok=True) for b in m.ref_bindings
               if b.amp not in draft.reads and not (b.parameter and m.name in ks.entry_methods)]
    if not options:
        return None
    method, binding = rng.choice(options)
    draft.reads.add(binding.amp)
    what = "parameter" if binding.parameter else "variable"
    return Injection(op="drop_reference", method=method.name, rare=False,
                     edits=[Edit(start=binding.amp, end=binding.amp + 1, text=b"")], members=[], includes=[],
                     site=f"{method.name}: the {what} {binding.name} holds a copy of a {binding.type}, not a reference")


def box_read_by_value(ks: KernelSource, rng: random.Random, draft: Draft) -> Injection | None:
    """Turn `box.try_get(out)` on a RealtimeBox into `(out = box.get(), true)`: a read that waits for the lock and
    returns a copy."""
    options = []
    for method in _rt_methods(ks, static_ok=False):
        for read in method.member_reads:
            call = TRY_GET.match(ks.source, read.end)
            if (call is not None and read.start not in draft.reads
                    and ks.field(read.field).canonical.startswith("rtfw::RealtimeBox<")):
                options.append((method, read, call))
    if not options:
        return None
    method, read, call = rng.choice(options)
    draft.reads.add(read.start)
    box = ks.source[read.start:read.end].decode()
    out = call.group(1).decode()
    return Injection(op="box_read_by_value", method=method.name, rare=False,
                     edits=[Edit(start=read.start, end=call.end(), text=f"({out} = {box}.get(), true)".encode())],
                     members=[], includes=[],
                     site=f"{method.name} reads {read.field} with get(), which waits for its lock and returns a copy")


def mutex_guard(ks: KernelSource, rng: random.Random, draft: Draft) -> Injection | None:
    """Lock a new std::mutex for the whole body of a real-time method, as code that guards its state against an input
    callback would. An uncontended lock still enters the lock path and may wait."""
    options = [m for m in _rt_methods(ks, static_ok=False) if m.statements]
    if not options:
        return None
    method = rng.choice(options)
    mutex = _fresh(draft, ["state_mutex_", "mutex_", "update_mutex_"])
    guard = _fresh(draft, ["lock", "guard", "state_lock"])
    at = method.statements[0]
    indent = ks.source[ks.source.rfind(b"\n", 0, at) + 1:at]
    indent = indent if indent.isspace() else b"        "
    return Injection(op="mutex_guard", method=method.name, rare=False,
                     edits=[Edit(start=at, end=at, text=f"std::lock_guard<std::mutex> {guard}({mutex});\n".encode()
                                 + indent)],
                     members=[f"mutable std::mutex {mutex};"], includes=["<mutex>"],
                     site=f"{method.name} holds {mutex} for its whole body")


def box_blocking_call(ks: KernelSource, rng: random.Random, draft: Draft) -> Injection | None:
    """Turn `box.try_get(out)` or `box.try_set(value)` on a RealtimeBox into `(box.get(out), true)` or
    `(box.set(value), true)`: the same assignment without a copy, but one that waits for the box's mutex."""
    options = []
    for method in _rt_methods(ks, static_ok=False):
        for read in method.member_reads:
            call = TRY_CALL.match(ks.source, read.end)
            if (call is not None and read.start not in draft.reads
                    and ks.field(read.field).canonical.startswith("rtfw::RealtimeBox<")):
                options.append((method, read, call))
    if not options:
        return None
    method, read, call = rng.choice(options)
    draft.reads.add(read.start)
    box = ks.source[read.start:read.end].decode()
    verb, arg = call.group(1).decode(), call.group(2).decode()
    return Injection(op="box_blocking_call", method=method.name, rare=False,
                     edits=[Edit(start=read.start, end=call.end(), text=f"({box}.{verb}({arg}), true)".encode())],
                     members=[], includes=[],
                     site=f"{method.name} calls {read.field}.{verb}(), which waits for its mutex")


def debug_print_rare(ks: KernelSource, rng: random.Random, draft: Draft) -> Injection | None:
    """Print a diagnostic line to stderr every THROTTLE-th call, formatted by fprintf without a string object."""
    options = [m for m in _rt_methods(ks, static_ok=False) if _value(ks, m)]
    if not options:
        return None
    method = rng.choice(options)
    value = _value(ks, method)
    counter = _fresh(draft, ["print_calls_", "debug_calls_"])
    lines = [f"if (++{counter} % {THROTTLE} == 0) {{",
             f'    std::fprintf(stderr, "{ks.class_name}::{method.name}: {value} = %g\\n", static_cast<double>({value}));',
             "}"]
    return Injection(op="debug_print_rare", method=method.name, rare=True, edits=[_statement(ks, method, lines, rng)],
                     members=[f"{_mutable(method)}std::size_t {counter} = 0;"], includes=["<cstdio>"],
                     site=f"{method.name} prints {value} to stderr every {THROTTLE}th call")


def todo_body(ks: KernelSource, rng: random.Random, draft: Draft) -> Injection | None:
    """The body of one real-time method with at least two statements replaced by a TODO that returns a default
    value. Methods that return a reference are left alone, because no default value exists for them, and so are
    methods an earlier injection of the variant emptied."""
    methods = [m for m in _rt_methods(ks, static_ok=True)
               if len(m.statements) >= 2 and "&" not in m.result and m.name not in draft.emptied]
    if not methods:
        return None
    method = rng.choice(methods)
    draft.emptied.add(method.name)
    body = "\n    // TODO: implement.\n" + ("" if method.result == "void" else "    return {};\n")
    return Injection(op="todo_body", method=method.name, rare=False,
                     edits=[Edit(start=method.body_start, end=method.body_end, text=f"{body}  ".encode())],
                     members=[], includes=[], site=f"the body of {method.name} is a TODO")


Operator = Callable[[KernelSource, random.Random, Draft], Injection | None]
EVERY_CYCLE: dict[str, Operator] = {
    "getter_copy": getter_copy,
    "element_copy": element_copy,
    "log_message": lambda ks, rng, d: log_message(ks, rng, d, rare=False),
    "stats_map": stats_map,
}
# Injections whose copy feeds the results, so deleting the line is no fix.
SUBTLE: dict[str, Operator] = {
    "drop_reference": drop_reference,
    "getter_copy": getter_copy,
    "element_copy": element_copy,
    "box_read_by_value": box_read_by_value,
}
RARE_CYCLES: dict[str, Operator] = {
    "log_message_rare": lambda ks, rng, d: log_message(ks, rng, d, rare=True),
    "history_growth": history_growth,
}
# Injections that lock, wait or do I/O without allocating: R passes, R+ does not.
HAZARDS: dict[str, Operator] = {
    "mutex_guard": mutex_guard,
    "box_blocking_call": box_blocking_call,
    "debug_print_rare": debug_print_rare,
}
# Real-time methods left to implement, one per use of the operator: the test must fail.
PARTIAL: dict[str, Operator] = {"todo_body": todo_body}


def overlaps(injections: list[Injection]) -> bool:
    """Whether two replacements touch the same bytes, for example a read rewritten inside another one's subscript."""
    spans = sorted((e.start, e.end) for inj in injections for e in inj.edits if e.end > e.start)
    return any(a[1] > b[0] for a, b in zip(spans, spans[1:], strict=False))


def render(ks: KernelSource, injections: list[Injection]) -> bytes:
    """The kernel with every injection applied. New members go into a private section at the end of the class."""
    if overlaps(injections):
        raise ValueError("overlapping injection edits")
    edits = [e for inj in injections for e in inj.edits]
    members = list(dict.fromkeys(m for inj in injections for m in inj.members))
    includes = [i for i in dict.fromkeys(i for inj in injections for i in inj.includes)
                if f"#include {i}".encode() not in ks.source]
    if members:
        edits.append(Edit(start=ks.class_close, end=ks.class_close,
                          text=("\nprivate:\n" + "".join(f"    {m}\n" for m in members)).encode()))
    if includes:
        edits.append(Edit(start=ks.include_at, end=ks.include_at, text="".join(f"#include {i}\n" for i in includes).encode()))
    out = ks.source
    # Back to front, so earlier offsets stay valid. At one offset a replacement goes before an insertion.
    for e in sorted(edits, key=lambda e: (e.start, e.end > e.start), reverse=True):
        out = out[:e.start] + e.text + out[e.end:]
    return out
