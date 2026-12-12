"""A kernel's C++ source as the injector sees it: its class, fields, methods, member reads with byte offsets, and which
methods run on the real-time path. Built with libclang (pip package libclang==18.1.1) from the kernel and its test."""

import re
import tempfile
from pathlib import Path

from clang import cindex
from pydantic import BaseModel

SCORER_INCLUDE = Path(__file__).parents[1] / "scorer" / "include"
# libclang's wheel ships no compiler headers such as stddef.h. GCC 13's, as in Halo's trainer image, stand in.
GCC_INCLUDE = "/usr/lib/gcc/x86_64-linux-gnu/13/include"
# Containers whose copy or growth allocates. std::array does not.
HEAP_CONTAINER = re.compile(r"^(const )?std::(vector|basic_string|deque|list|map|multimap|set|multiset|unordered_map"
                            r"|unordered_set)<")
NUMERIC_KINDS = {cindex.TypeKind.FLOAT, cindex.TypeKind.DOUBLE, cindex.TypeKind.INT, cindex.TypeKind.UINT,
                 cindex.TypeKind.LONG, cindex.TypeKind.ULONG, cindex.TypeKind.LONGLONG, cindex.TypeKind.ULONGLONG,
                 cindex.TypeKind.SHORT, cindex.TypeKind.USHORT}
GUARD_CALLS = {"guarded", "guarded_void"}
IDENTIFIER = re.compile(rb"\b[A-Za-z_]\w*\b")


class Field(BaseModel):
    name: str
    type: str
    canonical: str
    heap_container: bool
    owns_heap: bool  # a heap container, or a class such as an rtfw message that holds one: a copy allocates
    numeric: bool


class Param(BaseModel):
    name: str
    numeric: bool


class MemberRead(BaseModel):
    """One reference to a field inside a method body. start and end are byte offsets of the field expression
    (`m_x` or `this->m_x`)."""

    field: str
    start: int
    end: int


class RefBinding(BaseModel):
    """A const lvalue reference to a type that owns heap memory: a local variable, a range-for variable or a parameter.
    amp is the byte offset of its `&`. Without the `&` the binding copies the value."""

    name: str
    type: str
    amp: int
    parameter: bool


class Method(BaseModel):
    name: str
    const: bool
    static: bool
    result: str  # the return type as written, "void" when it returns nothing
    params: list[Param]
    body_start: int
    body_end: int  # the offset of the body's closing brace
    statements: list[int]
    ref_bindings: list[RefBinding]
    member_reads: list[MemberRead]
    calls: list[str]


class KernelSource(BaseModel):
    """Offsets are byte offsets into source, as libclang reports them."""

    source: bytes
    class_name: str
    class_close: int
    include_at: int
    fields: list[Field]
    methods: list[Method]
    rt_methods: list[str]
    entry_methods: list[str]

    def field(self, name: str) -> Field:
        return next(f for f in self.fields if f.name == name)

    def method(self, name: str) -> Method:
        return next(m for m in self.methods if m.name == name)

    @property
    def identifiers(self) -> set[str]:
        """Every identifier in the source, locals included, so a new member name shadows nothing."""
        return {m.decode() for m in IDENTIFIER.findall(self.source)}


def _args(*include_dirs: Path) -> list[str]:
    return ["-x", "c++", "-std=c++20", "-isystem", GCC_INCLUDE, *(f"-I{d}" for d in include_dirs)]


def _parse(path: Path, args: list[str]) -> cindex.TranslationUnit:
    tu = cindex.Index.create().parse(str(path), args=args)
    errors = [d.spelling for d in tu.diagnostics if d.severity >= cindex.Diagnostic.Error]
    if errors:
        raise ValueError(f"libclang cannot parse {path}: {errors[0]}")
    return tu


def _in_file(cursor: cindex.Cursor, path: Path) -> bool:
    return cursor.location.file is not None and cursor.location.file.name == str(path)


def _same_class(spelling: str, class_name: str) -> bool:
    """class_name itself, or an instantiation of it such as FixedRingBuffer<float>."""
    return spelling == class_name or spelling.startswith(class_name + "<")


def _numeric(t: cindex.Type) -> bool:
    return t.get_canonical().kind in NUMERIC_KINDS


def _owns_heap(t: cindex.Type, seen: frozenset[str] = frozenset()) -> bool:
    """A standard heap container or string, an array of one, or a class outside std with a field that owns heap
    memory, such as a message struct with a vector."""
    canonical = t.get_canonical()
    spelling = canonical.spelling.removeprefix("const ")
    if HEAP_CONTAINER.match(spelling):
        return True
    if canonical.kind == cindex.TypeKind.CONSTANTARRAY:
        return _owns_heap(canonical.element_type, seen)
    if canonical.kind != cindex.TypeKind.RECORD or spelling.startswith("std::") or spelling in seen:
        return False
    return any(_owns_heap(c.type, seen | {spelling}) for c in canonical.get_declaration().get_children()
               if c.kind == cindex.CursorKind.FIELD_DECL)


def _ref_binding(cursor: cindex.Cursor, parameter: bool) -> RefBinding | None:
    t = cursor.type
    if t.kind != cindex.TypeKind.LVALUEREFERENCE or not t.get_pointee().is_const_qualified():
        return None
    if not _owns_heap(t.get_pointee()):
        return None
    pointee = t.get_pointee().get_canonical().spelling.removeprefix("const ")
    amp = None
    for token in cursor.get_tokens():
        if token.spelling == cursor.spelling:
            break
        if token.spelling == "&":
            amp = token.extent.start.offset
    return None if amp is None else RefBinding(name=cursor.spelling, type=pointee, amp=amp, parameter=parameter)


def _method(cursor: cindex.Cursor, class_name: str) -> Method | None:
    body = next((c for c in cursor.get_children() if c.kind == cindex.CursorKind.COMPOUND_STMT), None)
    if body is None:
        return None
    reads, calls = [], []
    for c in body.walk_preorder():
        ref = c.referenced
        if (c.kind == cindex.CursorKind.MEMBER_REF_EXPR and ref is not None and ref.kind == cindex.CursorKind.FIELD_DECL
                and _same_class(ref.semantic_parent.spelling, class_name)):
            reads.append(MemberRead(field=ref.spelling, start=c.extent.start.offset, end=c.extent.end.offset))
        elif (c.kind == cindex.CursorKind.CALL_EXPR and ref is not None and ref.kind == cindex.CursorKind.CXX_METHOD
              and _same_class(ref.semantic_parent.spelling, class_name)):
            calls.append(ref.spelling)
    bindings = [b for c in body.walk_preorder() if c.kind == cindex.CursorKind.VAR_DECL
                and (b := _ref_binding(c, parameter=False))]
    bindings += [b for c in cursor.get_arguments() if (b := _ref_binding(c, parameter=True))]
    return Method(name=cursor.spelling, const=cursor.is_const_method(), static=cursor.is_static_method(),
                  result=cursor.result_type.spelling,
                  params=[Param(name=p.spelling, numeric=_numeric(p.type)) for p in cursor.get_arguments()],
                  body_start=body.extent.start.offset + 1, body_end=body.extent.end.offset - 1, member_reads=reads,
                  calls=calls,
                  statements=[c.extent.start.offset for c in body.get_children()], ref_bindings=bindings)


def _guarded_calls(test_cpp: Path, kernel: Path, class_name: str) -> set[str]:
    """Kernel methods the test calls inside rtk::guarded / rtk::guarded_void, the cycles malloc-guard watches."""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "kernel.hpp").write_text(kernel.read_text())
        tu = _parse(test_cpp, _args(Path(tmp), SCORER_INCLUDE, Path("/opt/malloc_guard/include")))
    names = set()
    for c in tu.cursor.walk_preorder():
        if c.kind == cindex.CursorKind.CALL_EXPR and c.spelling in GUARD_CALLS and _in_file(c, test_cpp):
            for inner in c.walk_preorder():
                ref = inner.referenced
                if (inner.kind == cindex.CursorKind.CALL_EXPR and ref is not None
                        and ref.kind == cindex.CursorKind.CXX_METHOD
                        and _same_class(ref.semantic_parent.spelling, class_name)):
                    names.add(ref.spelling)
    return names


def load_kernel_source(kernel: Path, test_cpp: Path, class_name: str) -> KernelSource:
    """Parse kernel (a header with one class class_name) and find its real-time methods: those the test calls under
    the guard, plus every method they call."""
    tu = _parse(kernel, _args(SCORER_INCLUDE))
    cls = next(c for c in tu.cursor.walk_preorder()
               if c.kind in (cindex.CursorKind.CLASS_DECL, cindex.CursorKind.STRUCT_DECL, cindex.CursorKind.CLASS_TEMPLATE)
               and c.spelling == class_name
               and c.is_definition() and _in_file(c, kernel))
    fields, methods = [], []
    for c in cls.get_children():
        if c.kind == cindex.CursorKind.FIELD_DECL:
            canonical = c.type.get_canonical().spelling
            fields.append(Field(name=c.spelling, type=c.type.spelling, canonical=canonical, numeric=_numeric(c.type),
                                heap_container=bool(HEAP_CONTAINER.match(canonical)) and "<bool" not in canonical,
                                owns_heap=_owns_heap(c.type)))
        elif c.kind == cindex.CursorKind.CXX_METHOD and (m := _method(c, class_name)) is not None:
            methods.append(m)
    source = kernel.read_bytes()
    pragma = source.find(b"#pragma once")
    entry = _guarded_calls(test_cpp, kernel, class_name)
    rt = set(entry)
    frontier = list(rt)
    while frontier:
        caller = frontier.pop()
        for callee in next((m.calls for m in methods if m.name == caller), []):
            if callee not in rt:
                rt.add(callee)
                frontier.append(callee)
    return KernelSource(source=source, class_name=class_name, class_close=cls.extent.end.offset - 1,
                        include_at=0 if pragma < 0 else source.index(b"\n", pragma) + 1, fields=fields, methods=methods,
                        rt_methods=sorted(m.name for m in methods if m.name in rt),
                        entry_methods=sorted(m.name for m in methods if m.name in entry))
