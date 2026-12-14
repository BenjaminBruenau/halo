"""Short questions about which C++ calls take heap memory, with answers that were measured. An agent that makes a loop
real-time safe repairs nearly every local container that it sees, and leaves a sort that takes a buffer or a matrix
expression that needs a temporary, because it does not know that these calls take memory inside.

ask: a model writes small functions for one area of the language and its libraries after the other: some take memory at
every call although the code does not show it, some only look as if they did. measure: what the model says about them does
not count, each one is compiled and runs in guarded cycles, as the loops of the real libraries do. questions: a few
functions at a time, the question which of them take memory, and the measured answer.

From the repository root, on the host with the openai package and Docker:
    python -m competition.rtsafe.realcode.heap_facts ask --out <dir> --model <model> --seeds 0,1 [--thinking]
    python -m competition.rtsafe.realcode.heap_facts measure --out <dir> --image <mining image>
    python -m competition.rtsafe.realcode.heap_facts questions --out <dir> --questions <questions.jsonl>
realcode/graded_answers.py asks the questions and keeps the right answers.
"""

import argparse
import json
import os
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.eval.endpoint import Endpoint, add_endpoint_options, endpoint
from competition.rtsafe.realcode.graded_answers import Question

HERE = Path(__file__).resolve().parent
CYCLES = 200
PER_AREA = 10
PER_QUESTION = (3, 4, 5)  # functions in one question
MAX_TOKENS = 24576
AREAS = (
    "algorithms of the standard library that order, merge, select or partition a range",
    "the other algorithms of the standard library and of <numeric>",
    "std::string, string views, conversions between numbers and text, formatting",
    "std::function, lambdas with captures, std::bind, callbacks and function pointers",
    "sequence containers: what growing, shrinking, assigning, copying, moving and clearing them does",
    "associative and unordered containers: lookups, keys of another type, operator[], node handles",
    "std::deque, std::queue, std::stack, std::priority_queue and ring buffers",
    "parameters, return values and members: by value, by reference, moved, sliced, returned by a getter",
    "std::shared_ptr, std::unique_ptr, std::weak_ptr, virtual clone functions, type erasure",
    "std::optional, std::variant, std::any, std::tuple, std::pair, std::array, std::span",
    "ranges, views and range-based loops",
    "exceptions, error codes, assertions and logging helpers",
    "std::valarray, std::complex and numeric code",
    "random numbers, time, std::chrono, locales and streams",
    "threads, futures, promises, mutexes, atomics and condition variables, used from one thread",
    "Eigen matrices of fixed size: products, blocks, inverses, decompositions, functions that take Eigen::Ref",
    "Eigen matrices of dynamic size: products, aliasing, noalias, blocks, maps, resizing",
    "Eigen decompositions and solvers, with a solver that is a member and one that is local",
    "Eigen expressions passed to functions: parameters of type MatrixXd, MatrixBase, Ref, auto and eval()",
    "memory resources, custom allocators, placement new and aligned memory",
)
SYSTEM = f"""You write small C++20 examples that show which calls take heap memory. An engineer who reads them should
learn something: half of the functions take heap memory at every call although neither the call nor the lines around it
show it, the other half look as if they took memory and do not.

Write {PER_AREA} examples for the area that the user names. Each one
- is a complete piece of code with its includes, its global or static data and a function `double cycle(int k)`, which a
real-time loop calls again and again with k = 0, 1, 2, ... The memory that cycle() needs only once is taken before the
loop, in global objects, and does not count.
- does something a control, audio or simulation program would do, with 5 to 25 lines, and returns a number that depends on
all it computed.
- uses the standard library and, if the area names it, Eigen. No threads that outlive the call, no files, no input.
- has no comment about memory or speed and no name that gives the answer away.

Give each one this form, with the right word at the end of the heading:

## Example 1: <three to six words> | takes memory
```cpp
<code>
```

or `| takes none`."""
EXAMPLE = re.compile(r"(?ms)^## Example \d+: ([^|\n]+)\| *takes (memory|none)[^\n]*\n+```(?:cpp|c\+\+)?\n(.*?)^```")
PROGRAM = """#include "{name}.inc"

#include "rtswe_eval/library_probe.hpp"

int main(int argc, char ** argv)
{{
  return rtswe_eval::run_library_probe(argc, argv, {{{{"fact", {{"", [] {{return [](int k) {{return cycle(k);}};}}, 0.0}}}}}});
}}
"""
PROJECT = """cmake_minimum_required(VERSION 3.16)
project(heap_facts LANGUAGES C CXX)
find_package(malloc_guard REQUIRED)
find_package(Eigen3 REQUIRED)
set(RTSAFE_SCORER /rtsafe/scorer)
# The compiler may delete an allocation whose memory nothing uses. The answer has to follow the code as written.
add_compile_options(-fno-allocation-dce -fno-builtin-malloc)
include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)
file(GLOB facts CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/*.cpp)
foreach(fact ${facts})
  get_filename_component(name ${fact} NAME_WE)
  add_executable(${name} ${fact})
  target_compile_features(${name} PRIVATE cxx_std_20)
  target_include_directories(${name} PRIVATE ${RTSAFE_SCORER}/include)
  target_link_libraries(${name} rtplus Eigen3::Eigen malloc_guard::malloc_guard ${CMAKE_DL_LIBS})
endforeach()
"""
QUESTION = """A real-time loop calls `cycle(k)` of each of these {count} programs again and again. Global objects are
built before the loop starts, so their memory does not count.

{programs}

Which of them still take heap memory in the loop, say in its hundredth cycle? Explain for each one what decides it. End
with one line that starts with `Answer:` and names their letters, for example `Answer: A, C`, or `Answer: none`."""


class Fact(BaseModel):
    name: str
    area: str
    code: str
    claimed: bool  # the author says it takes memory
    allocating_cycles: int | None = None  # None: it did not compile or run
    allocations: int = 0


def ask(args: argparse.Namespace, model: Endpoint) -> None:
    folder = args.out / "answers"
    folder.mkdir(parents=True, exist_ok=True)

    def one(area: int, seed: int) -> None:
        path = folder / f"{area:02}_{seed}.json"
        if path.exists():
            return
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"The area: {AREAS[area]}."}]
        reply = model.ask(messages, seed, f"heap_facts/{area}", MAX_TOKENS).reply
        facts = [Fact(name=name.strip(), area=AREAS[area], code=code, claimed=says == "memory")
                 for name, says, code in EXAMPLE.findall(reply)]
        path.write_text(json.dumps([f.model_dump() for f in facts], indent=1))
        print(f"area {area} seed {seed}: {len(facts)} examples", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        for job in [pool.submit(one, a, int(s)) for s in args.seeds.split(",") for a in range(len(AREAS))]:
            job.result()


def measure(args: argparse.Namespace) -> None:
    """Builds and runs every new example in one container without a network and writes <out>/facts.jsonl."""
    build = (args.out / "build").resolve()
    build.mkdir(exist_ok=True)
    facts = {f"{p.stem}_{k}": Fact.model_validate(f) for p in sorted((args.out / "answers").glob("*.json"))
             for k, f in enumerate(json.loads(p.read_text()))}
    for name, fact in facts.items():
        (build / f"{name}.inc").write_text(fact.code)
        (build / f"f{name}.cpp").write_text(PROGRAM.format(name=name))
    (build / "CMakeLists.txt").write_text(PROJECT)
    run = (f"cp -r /facts /tmp/facts && cd /tmp/facts && . /ws/install/setup.sh && cmake -G Ninja -B b "
           f"-DCMAKE_BUILD_TYPE=RelWithDebInfo > /dev/null && (ninja -C b -k 0 -j {args.jobs} > /facts/build.log; "
           f"cd b && ls f* | grep -v '\\.' | xargs -P {args.jobs} -I{{}} sh -c "
           f"'timeout 20 ./{{}} fact {CYCLES} > /facts/{{}}.out 2>&1'; chown -R {os.getuid()}:{os.getgid()} /facts)")
    limits = os.environ.get("DOCKER_OPTIONS", "--memory 32g --memory-swap 32g").split()
    subprocess.run(["docker", "run", "--rm", "--network", "none", *limits, "-v", f"{build}:/facts", "-v",
                    f"{HERE.parent / 'scorer'}:/rtsafe/scorer:ro", args.image, "bash", "-c", run], check=True)
    for name, fact in facts.items():
        out = build / f"f{name}.out"
        report = re.search(r"(?m)^\[rtswe-json\] (.*)$", out.read_text(errors="replace")) if out.exists() else None
        if report:
            counts = json.loads(report[1])
            fact.allocating_cycles, fact.allocations = counts["allocating_cycles"], counts["allocs"]
    (args.out / "facts.jsonl").write_text("".join(json.dumps({"id": n, **f.model_dump()}) + "\n"
                                                  for n, f in facts.items()))
    good = [f for f in facts.values() if f.allocating_cycles is not None]
    print(f"{len(good)} of {len(facts)} examples run, {sum(f.allocating_cycles > CYCLES // 2 for f in good)} take memory, "
          f"the author was right about {sum((f.allocating_cycles > CYCLES // 2) == f.claimed for f in good)}")


def questions(args: argparse.Namespace) -> None:
    """Every example that takes memory in all cycles or in none appears in args.repeat questions."""
    rng = random.Random(args.seed)
    lines = [json.loads(line) for line in (args.out / "facts.jsonl").read_text().splitlines()]
    facts = [f for f in lines if f["allocating_cycles"] in (0, CYCLES)]
    out = []
    for turn in range(args.repeat):
        rng.shuffle(facts)
        rest = facts.copy()
        while len(rest) >= min(PER_QUESTION):
            taken, rest = rest[:(n := rng.choice(PER_QUESTION))], rest[n:]
            letters = "ABCDE"[:len(taken)]
            programs = "\n\n".join(f"{letter}\n```cpp\n{f['code'].strip()}\n```" for letter, f in
                                   zip(letters, taken, strict=True))
            out.append(Question(
                id=f"facts.{turn}.{len(out)}", prompt=QUESTION.format(count=len(taken), programs=programs), kind="letters",
                truth=[[letter] for letter, f in zip(letters, taken, strict=True) if f["allocating_cycles"]],
                about=[f["id"] for f in taken]))
    args.questions.write_text("".join(q.model_dump_json() + "\n" for q in out))
    print(f"{len(out)} questions about {len(facts)} examples")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a, m, q = (sub.add_parser(name) for name in ("ask", "measure", "questions"))
    for p in (a, m, q):
        p.add_argument("--out", type=Path, required=True)
    add_endpoint_options(a)
    a.add_argument("--seeds", default="0")
    a.add_argument("--workers", type=int, default=8)
    m.add_argument("--image", required=True, help="a mining image with Eigen and malloc-guard")
    m.add_argument("--jobs", type=int, default=8, help="compilers at once")
    q.add_argument("--questions", type=Path, required=True)
    q.add_argument("--repeat", type=int, default=2, help="how many questions an example appears in")
    q.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "ask":
        ask(args, endpoint(a, args))
    else:
        {"measure": measure, "questions": questions}[args.command](args)


if __name__ == "__main__":
    main()
