"""The static half of R+: every function of a candidate kernel.hpp that the test's guarded real-time calls can reach,
on any branch, checked for blocking calls and explicit heap calls (hazards). The walk also enters the functions of the
rtfw framework headers that kernel.hpp calls, and reports their hazards at the kernel's call. It lists the container
growth calls of kernel.hpp on those paths (push_back, resize, map insertion and the like): they allocate only when
capacity runs out, so verdict.py requires each of them to run under the guard, where malloc-guard judges it. Built
with libclang (pip package libclang==18.1.1), like the injector.

Run on model-written code inside the sandbox (verdict.py), because a parse can be made to run long:
    python -m competition.rtsafe.scorer.static_hazards <kernel dir with test.cpp> <candidate.hpp> <malloc-guard prefix>
prints a StaticReport as JSON."""

import argparse
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

from clang import cindex

from competition.rtsafe.scorer.framework import FRAMEWORK_DIR
from competition.rtsafe.scorer.verdict import FunctionSpan, StaticFinding, StaticReport

SCORER_INCLUDE = Path(__file__).with_name("include")
# libclang's wheel ships no compiler headers such as stddef.h. GCC 13's, as in Halo's trainer image, stand in.
GCC_INCLUDE = "/usr/lib/gcc/x86_64-linux-gnu/13/include"
GUARD_CALLS = {"guarded", "guarded_void"}
FUNCTION_KINDS = {cindex.CursorKind.FUNCTION_DECL, cindex.CursorKind.CXX_METHOD, cindex.CursorKind.CONSTRUCTOR,
                  cindex.CursorKind.DESTRUCTOR, cindex.CursorKind.FUNCTION_TEMPLATE,
                  cindex.CursorKind.CONVERSION_FUNCTION}
# Qualified names with libstdc++'s internal namespaces left out (see _qualified).
BLOCKING = {
    *(f"std::{m}::{f}" for m in ("mutex", "recursive_mutex", "timed_mutex", "recursive_timed_mutex", "shared_mutex",
                                  "shared_timed_mutex", "unique_lock", "shared_lock")
      for f in ("lock", "lock_shared", "try_lock_for", "try_lock_until", "try_lock_shared_for",
                "try_lock_shared_until")),
    "std::lock_guard::lock_guard", "std::scoped_lock::scoped_lock", "std::lock",
    *(f"std::{cv}::{f}" for cv in ("condition_variable", "condition_variable_any")
      for f in ("wait", "wait_for", "wait_until")),
    "std::this_thread::sleep_for", "std::this_thread::sleep_until", "std::this_thread::yield",
    "std::thread::thread", "std::thread::join", "std::jthread::jthread", "std::jthread::join", "std::async",
    "std::basic_ofstream::basic_ofstream", "std::basic_ifstream::basic_ifstream", "std::basic_fstream::basic_fstream",
    "std::basic_ostream::flush",
}
HEAP = {"std::make_unique", "std::make_shared", "std::allocate_shared", "operator new", "operator new[]",
        "operator delete", "operator delete[]"}
# C functions, called as f or std::f.
C_FUNCTIONS = {
    "printf", "fprintf", "vprintf", "vfprintf", "puts", "fputs", "putchar", "fputc", "putc", "fwrite", "fflush",
    "fopen", "fclose", "fread", "perror", "read", "write", "open", "close", "sleep", "usleep", "nanosleep",
    "clock_nanosleep", "sched_yield", "syscall", "system", "pthread_mutex_lock", "pthread_cond_wait",
    "pthread_cond_timedwait", "pthread_rwlock_rdlock", "pthread_rwlock_wrlock", "pthread_spin_lock", "pthread_join",
    "pthread_create", "sem_wait", "sem_timedwait", "malloc", "calloc", "realloc", "reallocarray", "free",
    "aligned_alloc", "memalign", "valloc", "pvalloc", "posix_memalign", "mmap", "munmap", "strdup", "strndup",
}
STREAMS = {"std::cout", "std::cerr", "std::clog", "std::wcout", "std::wcerr", "std::wclog"}
# unique_lock and shared_lock constructors that do not wait.
NO_WAIT_TAGS = ("try_to_lock_t", "defer_lock_t", "adopt_lock_t")
GROWABLE = {f"std::{c}" for c in ("vector", "basic_string", "deque", "list", "forward_list", "map", "multimap", "set",
                                   "multiset", "unordered_map", "unordered_multimap", "unordered_set",
                                   "unordered_multiset")}
GROWTH_METHODS = {"push_back", "emplace_back", "push_front", "emplace_front", "insert", "emplace", "emplace_hint",
                  "insert_or_assign", "try_emplace", "resize", "reserve", "assign", "append", "operator+=",
                  "operator="}
INDEX_INSERTS = {"std::map", "std::unordered_map"}  # operator[] inserts a missing key


def _qualified(cursor: cindex.Cursor) -> str:
    """std::mutex::lock for the method, without libstdc++'s internal namespaces (std::__cxx11, std::_V2)."""
    parts = []
    c = cursor
    while c is not None and c.kind != cindex.CursorKind.TRANSLATION_UNIT:
        internal = c.kind == cindex.CursorKind.NAMESPACE and (c.spelling.startswith("_") or c.spelling == "")
        if c.spelling and not internal:
            parts.append(c.spelling)
        c = c.semantic_parent
    return "::".join(reversed(parts))


def _in_file(cursor: cindex.Cursor, path: Path) -> bool:
    return cursor.location.file is not None and cursor.location.file.name == str(path)


def _in_framework(cursor: cindex.Cursor) -> bool:
    return cursor.location.file is not None and Path(cursor.location.file.name).parent == FRAMEWORK_DIR


def _walked(cursor: cindex.Cursor, kernel: Path) -> bool:
    return _in_file(cursor, kernel) or _in_framework(cursor)


def _call_hazard(call: cindex.Cursor) -> str | None:
    ref = call.referenced
    if ref is None:
        return None
    name = _qualified(ref)
    if ref.kind == cindex.CursorKind.CONSTRUCTOR and name in ("std::unique_lock::unique_lock",
                                                              "std::shared_lock::shared_lock"):
        params = [p.type.spelling for p in ref.get_arguments()]
        waits = len(params) >= 1 and "&&" not in params[0] and not any(t in p for p in params[1:]
                                                                         for t in NO_WAIT_TAGS)
        return name if waits else None
    if name in BLOCKING or name in HEAP:
        return name
    bare = name.removeprefix("std::")
    if ref.kind == cindex.CursorKind.FUNCTION_DECL and bare in C_FUNCTIONS and "::" not in bare:
        return bare
    return None


def _new_hazard(expr: cindex.Cursor) -> str | None:
    """A new-expression allocates unless it is a placement new into storage the code already owns."""
    tokens = [t.spelling for t in expr.get_tokens()]
    after_new = tokens[tokens.index("new") + 1:] if "new" in tokens else []
    placement = after_new[:1] == ["("] and "nothrow" not in after_new[:4]
    return None if placement else "new"


def _growth(call: cindex.Cursor) -> str | None:
    ref = call.referenced
    if ref is None or ref.kind not in (cindex.CursorKind.CXX_METHOD, cindex.CursorKind.FUNCTION_TEMPLATE):
        return None
    container = _qualified(ref.semantic_parent)
    if container in GROWABLE and (ref.spelling in GROWTH_METHODS
                                  or (ref.spelling == "operator[]" and container in INDEX_INSERTS)):
        return f"{container}::{ref.spelling}"
    return None


def _findings_in(body: cindex.Cursor) -> Iterator[tuple[bool, str, cindex.Cursor]]:
    """(is a hazard, what, cursor). Not a hazard means a growth call."""
    for c in body.walk_preorder():
        what = None
        if c.kind == cindex.CursorKind.CALL_EXPR:
            if (growth := _growth(c)) is not None:
                yield False, growth, c
                continue
            what = _call_hazard(c)
        elif c.kind == cindex.CursorKind.CXX_NEW_EXPR:
            what = _new_hazard(c)
        elif c.kind == cindex.CursorKind.CXX_DELETE_EXPR:
            what = "delete"
        elif (c.kind == cindex.CursorKind.DECL_REF_EXPR and c.referenced is not None
              and _qualified(c.referenced) in STREAMS):
            what = _qualified(c.referenced)
        if what is not None:
            yield True, what, c


def _definitions_in(tu: cindex.TranslationUnit, kernel: Path) -> list[cindex.Cursor]:
    return [c for c in tu.cursor.walk_preorder() if c.kind in FUNCTION_KINDS and c.is_definition()
            and _walked(c, kernel)]


def _callees(body: cindex.Cursor, kernel: Path,
             definitions: list[cindex.Cursor]) -> Iterator[tuple[cindex.Cursor, cindex.Cursor]]:
    """(function, call) for the functions of kernel.hpp and the framework that body calls. A virtual call may reach
    every override of that name."""
    for c in body.walk_preorder():
        if c.kind != cindex.CursorKind.CALL_EXPR or c.referenced is None:
            continue
        ref = c.referenced
        target = ref.get_definition()
        if target is not None and _walked(target, kernel):
            yield target, c
        if ref.kind == cindex.CursorKind.CXX_METHOD and ref.is_virtual_method():
            yield from ((d, c) for d in definitions if d.spelling == ref.spelling)


def _finding(what: str, function: cindex.Cursor, c: cindex.Cursor) -> StaticFinding:
    return StaticFinding(what=what, function=_qualified(function), line=c.location.line, start=c.extent.start.offset,
                         end=c.extent.end.offset)


def _key(cursor: cindex.Cursor) -> tuple[str, int, int]:
    return cursor.location.file.name, cursor.extent.start.offset, cursor.extent.end.offset


def static_report(kernel_dir: Path, candidate: Path, malloc_guard: Path) -> StaticReport:
    with tempfile.TemporaryDirectory() as tmp:
        kernel = Path(tmp) / "kernel.hpp"
        shutil.copyfile(candidate, kernel)
        test_cpp = kernel_dir / "test.cpp"
        args = ["-x", "c++", "-std=c++20", "-isystem", GCC_INCLUDE, f"-I{tmp}", f"-I{SCORER_INCLUDE}",
                f"-I{malloc_guard / 'include'}"]
        tu = cindex.Index.create().parse(str(test_cpp), args=args)
        errors = [d for d in tu.diagnostics if d.severity >= cindex.Diagnostic.Error]
        if errors:
            # Fail closed: code that g++ builds but libclang cannot read would otherwise skip this check.
            unparsed = StaticFinding(what=f"unparsed: {errors[0].spelling}", function="",
                                     line=errors[0].location.line, start=0, end=0)
            return StaticReport(hazards=[unparsed], growth_calls=[], functions=[])
        definitions = _definitions_in(tu, kernel)
        # (function, entry): entry is None in kernel.hpp, else the kernel function and its call into the framework.
        frontier: list[tuple[cindex.Cursor, tuple[cindex.Cursor, cindex.Cursor] | None]] = [
            (fn, None) for g in tu.cursor.walk_preorder()
            if g.kind == cindex.CursorKind.CALL_EXPR and g.spelling in GUARD_CALLS and _in_file(g, test_cpp)
            for fn, _ in _callees(g, kernel, definitions) if _in_file(fn, kernel)]
        seen: set[tuple[tuple[str, int, int], tuple[str, int, int] | None]] = set()
        hazards: dict[tuple[int, int, str], StaticFinding] = {}
        growth: dict[tuple[int, int, str], StaticFinding] = {}
        functions: dict[tuple[str, int, int], FunctionSpan] = {}
        while frontier:
            fn, entry = frontier.pop()
            key = (_key(fn), None if entry is None else _key(entry[1]))
            if key in seen:
                continue
            seen.add(key)
            if entry is None:
                functions[_key(fn)] = FunctionSpan(name=_qualified(fn), first_line=fn.extent.start.line,
                                                   last_line=fn.extent.end.line)
            for is_hazard, what, c in _findings_in(fn):
                if entry is None and _in_file(c, kernel):
                    (hazards if is_hazard else growth)[(c.extent.start.offset, c.extent.end.offset, what)] = \
                        _finding(what, fn, c)
                elif entry is not None and is_hazard and _in_framework(c):
                    # Growth calls in the framework cannot be marked. Its real-time calls have none.
                    caller, call = entry
                    found = f"{what} via {_qualified(fn)}"
                    hazards[(call.extent.start.offset, call.extent.end.offset, found)] = _finding(found, caller, call)
            for callee, call in _callees(fn, kernel, definitions):
                inner = (entry or (fn, call)) if _in_framework(callee) else None
                frontier.append((callee, inner))
        return StaticReport(hazards=sorted(hazards.values(), key=lambda f: f.start),
                            growth_calls=sorted(growth.values(), key=lambda f: f.start),
                            functions=sorted(functions.values(), key=lambda f: f.first_line))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kernel_dir", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("malloc_guard", type=Path)
    args = parser.parse_args()
    print(static_report(args.kernel_dir, args.candidate, args.malloc_guard).model_dump_json())


if __name__ == "__main__":
    main()
