"""libclang as the scorer and the injector use it: Python bindings that know every cursor kind of the library."""

from clang import cindex

# libclang's wheel ships no compiler headers such as stddef.h. GCC 13's, as in Halo's trainer image, stand in.
GCC_INCLUDE = "/usr/lib/gcc/x86_64-linux-gnu/13/include"

# C++20 lets parentheses fill a plain struct, as in Point(x, y). The library reports that expression as kind 155
# (CXCursor_CXXParenListInitExpr in clang-c/Index.h). The bindings of the 18.1.1 wheel stop at 154 and raise on it.
cindex.CursorKind.CXX_PAREN_LIST_INIT_EXPR = cindex.CursorKind(155)
