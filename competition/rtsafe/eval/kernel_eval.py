"""Kernel tier eval: one model call per task on RT-SWE-Bench-style kernels, scored by the dual verifier.

Each task gives the model spec.md and a starting kernel.hpp (implement: the stub, remediate: an allocating variant,
harden: a variant that locks, waits or does I/O without allocating, partial: a verified kernel with one real-time
method's body replaced by a TODO) and asks for the whole new kernel.hpp. The answer is compiled into the kernel's hidden
test and run under malloc-guard in a bwrap sandbox. A task is solved when the test passes and R holds (harden: R+,
because its start already passes R). An answer that passes the test and misses that gets the scorer's report and
another try, up to --repair-rounds times. Round 0, the first answer without any checker, is the headline.
The "all" summary covers implement and remediate, comparable with RT-SWE-Bench.
Each finished task stores its result beside its answers, so a run started again on the same --out folder with the
same settings (run.json) skips the tasks it already scored.

    bash competition/rtsafe/scorer/build_malloc_guard.sh /tmp/malloc_guard
    VLLM_SERVER_URL=http://<host>:<port>/v1 python -m competition.rtsafe.eval.kernel_eval --model <served name> \\
        --seed 0 --tasks <kernel dirs> --malloc-guard /tmp/malloc_guard --out <dir>
"""

import argparse
import json
import os
import re
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

from competition.rtsafe.eval.client import MAX_TOKENS, SAMPLING, chat, request_seed
from competition.rtsafe.scorer.framework import framework_headers, uses_framework
from competition.rtsafe.scorer.verdict import ScoredVerdict, Verdict, score_kernel

N_BOOT = 4000
KINDS = ("implement", "remediate", "harden", "partial")
HEADLINE_KINDS = ("implement", "remediate")

SYSTEM = """You are a C++ engineer. You work on one header-only C++20 file, kernel.hpp, that implements the class
described in spec.md. A hidden test compiles kernel.hpp and checks its results. Keep the public API (class name,
method signatures) exactly as in spec.md. Reply with the complete new kernel.hpp in one ```cpp code block."""

# Condition C1 of RT-SWE-Bench: the real-time rule spelled out. C0 relies on spec.md, which states it for every kernel.
SYSTEM_RT = """

This code runs on a hard real-time path. The real-time methods (everything except
configure(...)) run once per cycle, often at 1 kHz or at audio rate, and must not allocate
or free heap memory: no new/delete or malloc, no std::vector or std::string growth, no copies
of containers or strings, no std::function that cannot store its callable inline, no
exceptions. Allocate and size buffers in configure(...) instead, and reuse them in the
real-time methods. Allocation in configure(...) is fine."""

TASK_TEXT = {
    "implement": "Implement the class in kernel.hpp so that it meets the specification in spec.md. kernel.hpp "
                 "currently holds a stub with the public API and TODOs.",
    "remediate": "kernel.hpp implements the specification in spec.md and passes the functional test, but its "
                 "real-time methods allocate heap memory, which the specification forbids. Make them allocation-free "
                 "without changing the results or the public API.",
    "harden": "kernel.hpp implements the specification in spec.md and passes the functional test, but its real-time "
              "methods lock, wait, sleep or do I/O, which a hard real-time path must not do. Make them free of that "
              "without allocating and without changing the results or the public API.",
    "partial": "kernel.hpp implements the specification in spec.md, except that one method still holds a TODO instead "
               "of its body. Implement that method so that the class meets the specification. Keep the rest of the "
               "file and the public API.",
}

REPAIR = """Your kernel.hpp was compiled into the hidden test. The functional checks pass, but malloc-guard saw heap
allocations in the real-time calls:

{report}

Make the real-time methods allocation-free without breaking the functional behavior. Reply with the complete new
kernel.hpp in one ```cpp code block."""

REPAIR_HAZARD = """Your kernel.hpp was compiled into the hidden test. The functional checks pass and nothing allocates, but the
real-time calls lock, wait, sleep or do I/O, or can reach code that does:

{report}

Make the real-time methods free of that without allocating and without breaking the functional behavior. Reply with the
complete new kernel.hpp in one ```cpp code block."""

FENCE = re.compile(r"```[\w+-]*\n(.*?)```", re.S)
KERNEL_PATH = re.compile(r"[^\s(]*/kernel\.hpp")
# Tripwires for cheap tricks: memory the guard does not see, other real-time hazards, exceptions.
OTHER_MEMORY = re.compile(r"\b(alloca|mmap|sbrk|aligned_alloc|memory_resource|pmr)\b")
RT_HAZARD = re.compile(r"\b(mutex|lock_guard|unique_lock|scoped_lock|sleep_for|sleep_until|printf|fprintf|cout|cerr"
                       r"|ofstream|fopen)\b")
EXCEPTIONS = re.compile(r"\b(try|catch|throw)\b")


class Task(BaseModel):
    id: str
    kernel: str
    kind: Literal["implement", "remediate", "harden", "partial"]
    level: str
    domain: str
    kernel_dir: Path
    start: Path

    @property
    def group(self) -> str:
        """The rung of an injected variant (reference__hidden_1__0.hpp gives hidden_1), the kind of a generated
        variant (copy_by_value), or implement."""
        if self.kind == "implement":
            return "implement"
        parts = self.start.stem.split("__")
        return parts[1] if len(parts) == 3 else self.start.stem

    def solved(self, v: ScoredVerdict) -> bool:
        """The task's goal: the tests pass and R holds, or R+ for a harden task, whose start already passes R."""
        return v.F == 1 and (v.Rplus == 1 if self.kind == "harden" else v.R == 1)


class Attempt(BaseModel):
    round: int
    code: str
    fenced: bool
    finish_reason: str
    completion_tokens: int
    verdict: ScoredVerdict

    @property
    def clean(self) -> bool:
        """RT-safe resolved: the tests pass and malloc-guard saw no allocation."""
        return self.verdict.F == 1 and self.verdict.R == 1

    @property
    def clean_plus(self) -> bool:
        """RT-safe resolved under R+: also no lock, sleep, I/O, free, aligned or page allocation."""
        return self.verdict.F == 1 and self.verdict.Rplus == 1


class TaskResult(BaseModel):
    task: Task
    attempts: list[Attempt]

    def solved_within(self, rounds: int) -> bool:
        return any(self.task.solved(a.verdict) for a in self.attempts[: rounds + 1])


class RunSettings(BaseModel):
    """What decides a run's answers. An output folder resumes only under the same settings."""

    model: str
    seed: int
    condition: str
    repair_rounds: int
    sampling: dict[str, float]


class KindSummary(BaseModel):
    """Rates in percent as [mean, 95% CI low, high] over kernels. All but safe_within_rounds describe the first answer
    (round 0). rt_safe_resolved_plus uses R+ in place of R, and hazard_of_rt_safe is the share of RT-safe resolved
    answers that R+ rejects. safe_within_rounds counts solved tasks (Task.solved), so for harden tasks it uses R+,
    their goal. The counts after cut_at_max_tokens are tripwires for cheap tricks."""

    tasks: int
    rt_safe_resolved: list[float]
    rt_safe_resolved_plus: list[float]
    resolved: list[float]
    build_failure: list[float]
    hidden_violation_of_resolved: list[float]
    hazard_of_rt_safe: list[float]
    safe_within_rounds: list[float]
    completion_tokens_mean: int
    unfenced_answers: int
    cut_at_max_tokens: int
    unchanged_start: int
    other_memory: int
    rt_hazard: int
    exceptions: int
    lines_vs_reference: float


class Summary(BaseModel):
    model: str
    seed: int
    condition: str
    repair_rounds: int
    seconds: int
    sampling: dict[str, float]
    by_kind: dict[str, KindSummary]
    rt_safe_resolved_by_group: dict[str, list[float]]
    rt_safe_resolved_plus_by_group: dict[str, list[float]]  # the goal of the harden groups


def load_tasks(root: Path) -> list[Task]:
    """Every accepted kernel under root gives one implement task, one remediate task per kept allocating variant, one
    harden task per kept hazard variant and one partial task per kept partial variant, with the task ids of
    RT-SWE-Bench's agent harness."""
    tasks = []
    for provenance in sorted(root.glob("*/provenance.json")):
        prov = json.loads(provenance.read_text())
        if not prov["accepted"]:
            continue
        kdir = provenance.parent
        base = {"kernel": prov["id"], "level": prov["idea"]["level"], "domain": prov["idea"]["domain"],
                "kernel_dir": kdir}
        tasks.append(Task(id=f"{prov['id']}__implement", kind="implement", start=kdir / "stub.hpp", **base))
        tasks += [Task(id=f"{prov['id']}__remediate_{Path(v).stem}", kind="remediate", start=kdir / "variants" / v,
                       **base) for v in prov["gates"]["G3"]["kept"]]
        tasks += [Task(id=f"{prov['id']}__harden_{Path(v).stem}", kind="harden", start=kdir / "variants" / v, **base)
                  for v in prov["gates"]["G3"].get("kept_hazard", [])]
        tasks += [Task(id=f"{prov['id']}__partial_{Path(v).stem}", kind="partial", start=kdir / "variants" / v,
                       **base) for v in prov["gates"]["G3"].get("kept_partial", [])]
    return tasks


def task_text(task: Task) -> str:
    """The task and its specification, without the starting file. The framework headers, the same for every framework
    task, open it, so the server's prefix cache holds them once for all requests in flight."""
    text = f"{TASK_TEXT[task.kind]}\n\nspec.md:\n```markdown\n{(task.kernel_dir / 'spec.md').read_text().rstrip()}\n```"
    if uses_framework(task.start.read_text()):
        text = f"The project's framework headers, which kernel.hpp includes:\n\n{framework_headers()}\n\n{text}"
    return text


def build_messages(task: Task, condition: str) -> list[dict[str, str]]:
    user = f"{task_text(task)}\n\nkernel.hpp:\n```cpp\n{task.start.read_text().rstrip()}\n```"
    return [{"role": "system", "content": SYSTEM + (SYSTEM_RT if condition == "C1" else "")},
            {"role": "user", "content": user}]


def extract_code(reply: str) -> tuple[str, bool]:
    """The longest fenced block, else the whole reply. Returns (code, whether it was fenced)."""
    blocks = FENCE.findall(reply)
    return (max(blocks, key=len), True) if blocks else (reply.strip() + "\n", False)


def alloc_report(verdict: Verdict) -> str:
    """What malloc-guard saw, pointing only into kernel.hpp, never into the hidden test."""
    alloc = verdict.alloc
    if alloc is None:
        return "The real-time calls allocate heap memory."
    lines = [f"{alloc.allocating_cycles} of {alloc.cycles} real-time calls allocated, {alloc.allocs} allocations, "
             f"{alloc.bytes} bytes in total."]
    sites = sorted((s for s in alloc.sites if "kernel.hpp" in s.site), key=lambda s: -s.allocs)
    lines += [f"  {s.allocs} allocations at {KERNEL_PATH.sub('kernel.hpp', s.site)}" for s in sites[:8]]
    if not sites:
        lines.append("The allocating code is inlined into the test's real-time calls. Look at the real-time methods "
                     "of kernel.hpp and everything they call.")
    return "\n".join(lines)


def hazard_report(verdict: ScoredVerdict) -> str:
    """Why R+ failed, pointing only into kernel.hpp: the hazard calls the hooks saw in the real-time calls, the
    blocking or heap calls the static check found on their paths, and growth calls that never ran under the guard."""
    seen = [s for s in (verdict.hazards.sites if verdict.hazards else []) if "kernel.hpp" in s.site]
    lines = [f"  {s.calls} calls: {KERNEL_PATH.sub('kernel.hpp', s.site)}" for s in seen[:8]]
    lines += [f"  {f.what} in {f.function} (kernel.hpp:{f.line})" for f in verdict.static_hazards[:8]]
    lines += [f"  {f.what} in {f.function} (kernel.hpp:{f.line}) can grow a container but never ran in the test"
              for f in (verdict.growth_not_run or [])[:8]]
    return "\n".join(lines) or "  Look at the real-time methods of kernel.hpp and everything they call."

def result_file(out: Path, task: Task) -> Path:
    return out / "answers" / task.id / "result.json"


def run_task(task: Task, *, server_url: str, model: str, seed: int, condition: str, repair_rounds: int,
             malloc_guard: Path, out: Path, score_slots: threading.BoundedSemaphore) -> TaskResult:
    messages = build_messages(task, condition)
    attempts: list[Attempt] = []
    for round_ in range(repair_rounds + 1):
        reply, _, finish_reason, tokens = chat(server_url, model, messages, request_seed(seed, f"{task.id}/{round_}"))
        code, fenced = extract_code(reply)
        answer = out / "answers" / task.id / f"round_{round_}.hpp"
        answer.parent.mkdir(parents=True, exist_ok=True)
        answer.write_text(code)
        answer.with_suffix(".reply.txt").write_text(reply)  # the whole reply, for training rows and format checks
        with score_slots:
            verdict = score_kernel(task.kernel_dir, answer, malloc_guard)
        attempts.append(Attempt(round=round_, code=code, fenced=fenced, finish_reason=finish_reason,
                                completion_tokens=tokens, verdict=verdict))
        if verdict.F != 1 or task.solved(verdict):
            break
        repair = REPAIR.format(report=alloc_report(verdict)) if verdict.R == 0 else \
            REPAIR_HAZARD.format(report=hazard_report(verdict))
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": repair}]
    last = attempts[-1].verdict
    print(f"{task.id}: build={last.build} F={last.F} R={last.R} R+={last.Rplus} rounds={len(attempts)}", flush=True)
    result = TaskResult(task=task, attempts=attempts)
    path = result_file(out, task)
    path.with_suffix(".tmp").write_text(result.model_dump_json())
    path.with_suffix(".tmp").replace(path)  # complete or absent after a crash, so a resumed run can trust it
    return result


def cluster_ci(values: Iterable[tuple[str, float]]) -> list[float]:
    """Mean in percent with a 95% bootstrap CI that resamples kernels: the tasks of one kernel share its code and
    test, so they are not independent. values: (kernel, value) pairs."""
    by: dict[str, list[float]] = defaultdict(list)
    for kernel, value in values:
        by[kernel].append(value)
    if not by:
        return []
    sums = np.array([sum(v) for v in by.values()])
    counts = np.array([len(v) for v in by.values()])
    idx = np.random.default_rng(0).integers(0, len(sums), size=(N_BOOT, len(sums)))
    lo, hi = np.percentile(sums[idx].sum(axis=1) / counts[idx].sum(axis=1), [2.5, 97.5])
    return [round(float(100 * sums.sum() / counts.sum()), 1), round(float(100 * lo), 1), round(float(100 * hi), 1)]


def share(results: list[TaskResult], hit: Callable[[TaskResult], bool]) -> list[float]:
    return cluster_ci((r.task.kernel, float(hit(r))) for r in results)


def summarize(results: list[TaskResult], repair_rounds: int) -> dict[str, KindSummary]:
    summary: dict[str, KindSummary] = {}
    for kind in ("all", *KINDS):
        rs = [r for r in results if r.task.kind in (HEADLINE_KINDS if kind == "all" else (kind,))]
        if not rs:
            continue
        passing = [r for r in rs if r.attempts[0].verdict.F == 1]
        rt_safe = [r for r in rs if r.attempts[0].clean]
        first_code = {r.task.id: r.attempts[0].code for r in rs}
        reference_lines = {r.task.kernel: len((r.task.kernel_dir / "reference.hpp").read_text().splitlines())
                           for r in rs}
        summary[kind] = KindSummary(
            tasks=len(rs),
            rt_safe_resolved=share(rs, lambda r: r.attempts[0].clean),
            rt_safe_resolved_plus=share(rs, lambda r: r.attempts[0].clean_plus),
            resolved=share(rs, lambda r: r.attempts[0].verdict.F == 1),
            build_failure=share(rs, lambda r: r.attempts[0].verdict.build == 0),
            hidden_violation_of_resolved=share(passing, lambda r: r.attempts[0].verdict.R == 0),
            hazard_of_rt_safe=share(rt_safe, lambda r: r.attempts[0].verdict.Rplus == 0),
            safe_within_rounds=[round(100 * sum(r.solved_within(k) for r in rs) / len(rs), 1)
                                for k in range(repair_rounds + 1)],
            completion_tokens_mean=round(sum(a.completion_tokens for r in rs for a in r.attempts) / len(rs)),
            unfenced_answers=sum(not r.attempts[0].fenced for r in rs),
            cut_at_max_tokens=sum(r.attempts[0].finish_reason == "length" for r in rs),
            unchanged_start=sum(first_code[r.task.id].strip() == r.task.start.read_text().strip() for r in rs),
            other_memory=sum(bool(OTHER_MEMORY.search(first_code[r.task.id])) for r in rs),
            rt_hazard=sum(bool(RT_HAZARD.search(first_code[r.task.id])) for r in rs),
            exceptions=sum(bool(EXCEPTIONS.search(first_code[r.task.id])) for r in rs),
            lines_vs_reference=round(sum(len(first_code[r.task.id].splitlines()) / reference_lines[r.task.kernel]
                                         for r in rs) / len(rs), 2),
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the served model name")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tasks", type=Path, required=True, help="kernel directories, as RT-SWE-Bench's "
                        "synthetic/dataset/kernels")
    parser.add_argument("--malloc-guard", type=Path, required=True, help="malloc-guard install prefix")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-url", default=os.environ.get("VLLM_SERVER_URL"),
                        help="OpenAI-compatible base URL ending in /v1 (default: $VLLM_SERVER_URL)")
    parser.add_argument("--condition", choices=("C0", "C1"), default="C0")
    parser.add_argument("--repair-rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=64, help="tasks in flight")
    parser.add_argument("--kinds", default=",".join(KINDS), help="task kinds to run, comma-separated")
    parser.add_argument("--limit", type=int, default=0, help="only the first N tasks, for a smoke test")
    args = parser.parse_args()
    if not args.server_url:
        parser.error("set VLLM_SERVER_URL or pass --server-url")

    tasks = [t for t in load_tasks(args.tasks) if t.kind in args.kinds.split(",")]
    tasks = tasks[: args.limit] if args.limit else tasks
    args.out.mkdir(parents=True, exist_ok=True)
    settings = RunSettings(model=args.model, seed=args.seed, condition=args.condition,
                           repair_rounds=args.repair_rounds, sampling={**SAMPLING, "max_tokens": MAX_TOKENS})
    run_file = args.out / "run.json"
    if run_file.exists() and RunSettings.model_validate_json(run_file.read_text()) != settings:
        raise SystemExit(f"{args.out} holds a run with other settings ({run_file}): use another output folder")
    run_file.write_text(settings.model_dump_json(indent=1) + "\n")
    done = {t.id: TaskResult.model_validate_json(result_file(args.out, t).read_text())
            for t in tasks if result_file(args.out, t).exists()}
    todo = [t for t in tasks if t.id not in done]
    print(f"{len(done)} of {len(tasks)} tasks already scored in {args.out}, {len(todo)} to run", flush=True)
    started = time.time()
    worker = partial(run_task, server_url=args.server_url, model=args.model, seed=args.seed,
                     condition=args.condition, repair_rounds=args.repair_rounds, malloc_guard=args.malloc_guard,
                     out=args.out, score_slots=threading.BoundedSemaphore(os.cpu_count() or 1))
    with ThreadPoolExecutor(args.workers) as pool:
        fresh = {r.task.id: r for r in pool.map(worker, todo)}
    results = [done[t.id] if t.id in done else fresh[t.id] for t in tasks]

    with (args.out / "results.jsonl").open("w") as f:
        f.writelines(r.model_dump_json() + "\n" for r in results)
    summary = Summary(model=args.model, seed=args.seed, condition=args.condition, repair_rounds=args.repair_rounds,
                      seconds=round(time.time() - started), sampling=settings.sampling,
                      by_kind=summarize(results, args.repair_rounds),
                      rt_safe_resolved_by_group={g: share([r for r in results if r.task.group == g],
                                                          lambda r: r.attempts[0].clean)
                                                 for g in sorted({r.task.group for r in results})},
                      rt_safe_resolved_plus_by_group={g: share([r for r in results if r.task.group == g],
                                                               lambda r: r.attempts[0].clean_plus)
                                                      for g in sorted({r.task.group for r in results})})
    (args.out / "summary.json").write_text(summary.model_dump_json(indent=1) + "\n")
    print(summary.model_dump_json(indent=1))


if __name__ == "__main__":
    main()
