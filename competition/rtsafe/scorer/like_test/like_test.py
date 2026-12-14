"""The compiler flags and the link items of one of a package's own test programs, as CMake lists (like_test.cmake). Some
packages install no libraries. A probe of theirs is built the way the package builds the test of the same code: the flags
hold the include paths of generated code, the link items the libraries in the order that works.
    like_test.py <the package's Ninja build folder> <test program>"""

import json
import os
import shlex
import subprocess
import sys

build, test = sys.argv[1:]
commands = [shlex.split(line) for line in subprocess.run(["ninja", "-t", "commands", test], cwd=build, check=True,
                                                         capture_output=True, text=True).stdout.splitlines()]
own = f"CMakeFiles/{test}.dir/"
# The test's program is linked by the last command that writes it. CMake may wrap it as ": && <command> && :".
link = next(c for c in reversed(commands) if "-o" in c and os.path.basename(c[c.index("-o") + 1]) == test)
link = link[link.index("-o") + 2:]
link = link[:link.index("&&")] if "&&" in link else link
objects = [arg for c in commands if "-o" in c and os.path.basename(c[c.index("-o") + 1]) == test
           for arg in c if arg.endswith(".o") and arg != c[c.index("-o") + 1]]
# The probe takes the place of the test's first own file. Files of other targets in the link line stay.
first = next(arg for arg in objects if own in arg)
main = next(c for c in commands if "-c" in c and c[c.index("-o") + 1] == first)


def absolute(arg: str) -> str:
    return arg if arg.startswith(("-", "/")) else os.path.join(build, arg)


flags = []
words = iter(main[next(i for i, arg in enumerate(main) if arg.startswith("-")):main.index("-c")])
for arg in words:
    if arg in ("-MT", "-MF", "-o"):
        next(words)
    elif arg == "-include":  # found over the include paths
        flags.append(f"SHELL:-include {next(words)}")
    elif arg in ("-isystem", "-idirafter"):
        flags.append(f"SHELL:{arg} {absolute(next(words))}")
    elif arg.startswith("-I") and not arg.startswith("-I/"):
        flags.append(f"-I{os.path.join(build, arg[2:])}")
    elif not arg.startswith(("-std=", "-Werror", "-M")):
        flags.append(arg)
quoted = [" ".join(json.dumps(arg) for arg in args)
          for args in (flags, [absolute(arg) for arg in [o for o in objects if o != first] + link])]
print(f"set(LIKE_TEST_FLAGS {quoted[0]})\nset(LIKE_TEST_LINK {quoted[1]})")
