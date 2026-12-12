"""Build remediation tasks along the difficulty ladder by injecting allocations into verified allocation-free kernels,
harden tasks by injecting a lock, a wait or I/O, and partial implement tasks by removing real-time method bodies.

Rungs: hidden_1 (one hidden allocation on every cycle), rare_1 (one allocation on some cycles only), multi_2 (two sites)
and multi_3 (three sites, at least one rare). sized_1 and sized_3 are hidden_1 and multi_3 in a longer file: the
kernel's header also holds verified classes of other kernels of the same domain, which the test never calls. hazard_1
has one site that locks, waits or does I/O without allocating. partial_1 replaces the body of one real-time method with
a TODO, partial_2 and partial_3 the bodies of two and three, which comes closer to implementing the class from its stub
while the rest of the kernel still shows its design. Every candidate is scored in the bwrap sandbox. Only candidates that build, pass the kernel's test and allocate
(hazard_1: pass R and fail R+, partial rungs: build and fail the test) are kept, so each kept variant has the reference it
came from as a known fix. The output has the layout of RT-SWE-Bench's kernel dataset, so kernel_eval.py reads it as it is.

In Halo's trainer image, from the repository root, with libclang==18.1.1 on PYTHONPATH:
    python -m competition.rtsafe.injector.build_ladder --kernels <rt-swe-bench>/synthetic/dataset/kernels \\
        --malloc-guard <prefix> --out <dir>
"""

import argparse
import hashlib
import json
import os
import random
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.datagen.gates import is_allocating, is_hazard
from competition.rtsafe.injector.kernel_source import KernelSource, load_kernel_source
from competition.rtsafe.injector.operators import (
    EVERY_CYCLE,
    HAZARDS,
    PARTIAL,
    RARE_CYCLES,
    SUBTLE,
    Draft,
    Injection,
    overlaps,
    render,
)
from competition.rtsafe.scorer.trace import EXPECTED_TRACE
from competition.rtsafe.scorer.verdict import ScoredVerdict, score_kernel

REFERENCES = ("reference.hpp", "reference_2.hpp")
KERNEL_FILES = ("spec.md", "test.cpp", "stub.hpp", *REFERENCES)
# rung: (number of injections, which operators, distractor classes). "with_rare" needs at least one rare operator.
RUNGS = {"hidden_1": (1, "every", 0), "rare_1": (1, "rare", 0), "multi_2": (2, "any", 0),
         "multi_3": (3, "with_rare", 0), "sized_1": (1, "every", 5), "sized_3": (3, "with_rare", 5),
         "hazard_1": (1, "hazard", 0), "partial_1": (1, "partial", 0), "partial_2": (2, "partial", 0),
         "partial_3": (3, "partial", 0)}
DRAW_TRIES = 20


class Neighbor(BaseModel):
    """A verified class of another kernel, used as a distractor."""

    kernel: str
    class_name: str
    source: bytes


class Candidate(BaseModel):
    kernel: str
    name: str
    source: str
    rung: str
    injections: list[Injection]
    path: Path


class Outcome(BaseModel):
    candidate: Candidate
    verdict: ScoredVerdict

    @property
    def mode(self) -> str:
        return RUNGS[self.candidate.rung][1]

    @property
    def kept(self) -> bool:
        if self.mode == "partial":
            return self.verdict.build == 1 and self.verdict.F == 0
        return is_hazard(self.verdict) if self.mode == "hazard" else is_allocating(self.verdict)


def draw(ks: KernelSource, rung: str, rng: random.Random) -> list[Injection] | None:
    """One set of injections for rung, or None when the kernel offers too few places."""
    count, mode, _ = RUNGS[rung]
    pool = {"every": EVERY_CYCLE | SUBTLE, "rare": RARE_CYCLES, "hazard": HAZARDS, "partial": PARTIAL}.get(
        mode, EVERY_CYCLE | SUBTLE | RARE_CYCLES)
    for _ in range(DRAW_TRIES):
        # The partial operator may run several times, emptying a different method each time.
        names = rng.sample(sorted(pool), k=count, counts=[count] * len(pool) if mode == "partial" else None)
        if mode == "with_rare" and not any(n in RARE_CYCLES for n in names):
            continue
        draft = Draft(names=ks.identifiers, reads=set(), emptied=set())
        injections = []
        for name in names:
            injection = pool[name](ks, rng, draft)
            if injection is None:
                break
            injections.append(injection)
        else:
            if not overlaps(injections):
                return injections
    return None


def with_distractors(text: bytes, neighbors: list[Neighbor]) -> bytes:
    """The kernel file with the neighbors' classes placed before its own code, their includes merged."""
    kernel = text.decode()
    includes, bodies = [], []
    for n in neighbors:
        lines = n.source.decode().splitlines()
        includes += [line for line in lines if line.startswith("#include")]
        bodies.append("\n".join(line for line in lines if not line.startswith(("#include", "#pragma once"))).strip())
    lines = kernel.splitlines(keepends=True)
    head = max((i for i, line in enumerate(lines) if line.startswith(("#include", "#pragma once"))), default=-1) + 1
    missing = [inc + "\n" for inc in dict.fromkeys(includes) if inc not in kernel]
    return "".join([*lines[:head], *missing, "\n", "\n\n".join(bodies), "\n\n", *lines[head:]]).encode()


def candidates_for(kernel_dir: Path, out_dir: Path, variants: int, seed: int, rungs: list[str],
                   neighbors: dict[str, list[Neighbor]]) -> list[Candidate]:
    prov = json.loads((kernel_dir / "provenance.json").read_text())
    (out_dir / "variants").mkdir(parents=True, exist_ok=True)
    for f in (*KERNEL_FILES, EXPECTED_TRACE):  # a generated task's test needs its recorded values (trace.py)
        if f != EXPECTED_TRACE or (kernel_dir / f).exists():
            shutil.copyfile(kernel_dir / f, out_dir / f)
    class_name = prov["idea"]["class"]
    pool = [n for n in neighbors[prov["idea"]["domain"]] if n.kernel != prov["id"] and n.class_name != class_name]
    out, seen = [], set()
    for ref in REFERENCES:
        ks = load_kernel_source(kernel_dir / ref, kernel_dir / "test.cpp", class_name)
        for rung in rungs:
            n_distractors = RUNGS[rung][2]
            for k in range(variants):
                rng = random.Random(int(hashlib.sha256(f"{seed}/{prov['id']}/{ref}/{rung}/{k}".encode()).hexdigest(), 16))
                injections = draw(ks, rung, rng)
                if injections is None:
                    continue
                text = render(ks, injections)
                if n_distractors:
                    picked: list[Neighbor] = []
                    for n in rng.sample(pool, k=len(pool)):
                        if len(picked) < n_distractors and n.class_name not in {p.class_name for p in picked}:
                            picked.append(n)
                    if len(picked) < n_distractors:
                        continue
                    text = with_distractors(text, picked)
                if text in seen:
                    continue
                seen.add(text)
                name = f"{Path(ref).stem}__{rung}__{k}.hpp"
                (out_dir / "variants" / name).write_bytes(text)
                out.append(Candidate(kernel=prov["id"], name=name, source=ref, rung=rung, injections=injections,
                                     path=out_dir / "variants" / name))
    return out


def write_provenance(kernel_dir: Path, out_dir: Path, outcomes: list[Outcome]) -> None:
    prov = json.loads((kernel_dir / "provenance.json").read_text())
    kept = [o for o in outcomes if o.kept]
    prov_out = {**{k: prov[k] for k in ("id", "idea", "generator", "accepted")},
                "gates": {"G1": prov["gates"]["G1"],
                          "G3": {"kept": [o.candidate.name for o in kept if o.mode not in ("hazard", "partial")],
                                 "kept_hazard": [o.candidate.name for o in kept if o.mode == "hazard"],
                                 "kept_partial": [o.candidate.name for o in kept if o.mode == "partial"],
                                 **{o.candidate.name: o.verdict.model_dump() for o in outcomes}}},
                "injections": {o.candidate.name: {"source": o.candidate.source, "rung": o.candidate.rung,
                                                  "injections": [i.model_dump(exclude={"edits"})
                                                                 for i in o.candidate.injections]}
                               for o in outcomes}}
    (out_dir / "provenance.json").write_text(json.dumps(prov_out, indent=1) + "\n")
    for o in outcomes:
        if not o.kept:
            o.candidate.path.unlink()


def _candidates_in(kernel_dir: Path, *, out: Path, variants: int, seed: int, rungs: list[str],
                   neighbors: dict[str, list[Neighbor]]) -> list[Candidate]:
    return candidates_for(kernel_dir, out / kernel_dir.name, variants, seed, rungs, neighbors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernels", type=Path, required=True, help="verified kernels, as RT-SWE-Bench's "
                        "synthetic/dataset/kernels")
    parser.add_argument("--malloc-guard", type=Path, required=True, help="malloc-guard install prefix")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", type=int, default=2, help="draws per reference and rung")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rungs", default=",".join(RUNGS))
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--limit", type=int, default=0, help="only the first N kernels, for a smoke test")
    args = parser.parse_args()

    kernel_dirs = sorted(p.parent for p in args.kernels.glob("*/provenance.json")
                         if json.loads(p.read_text())["accepted"])
    neighbors: dict[str, list[Neighbor]] = {}
    for d in kernel_dirs:
        prov = json.loads((d / "provenance.json").read_text())
        neighbors.setdefault(prov["idea"]["domain"], []).append(
            Neighbor(kernel=prov["id"], class_name=prov["idea"]["class"], source=(d / "reference.hpp").read_bytes()))
    kernel_dirs = kernel_dirs[: args.limit] if args.limit else kernel_dirs
    with ProcessPoolExecutor(args.jobs) as pool:
        made = pool.map(partial(_candidates_in, out=args.out, variants=args.variants, seed=args.seed,
                                rungs=args.rungs.split(","), neighbors=neighbors), kernel_dirs)
        candidates = dict(zip(kernel_dirs, made, strict=True))
    flat = [(d, c) for d, cs in candidates.items() for c in cs]
    with ThreadPoolExecutor(args.jobs) as pool:
        verdicts = list(pool.map(lambda dc: score_kernel(args.out / dc[0].name, dc[1].path, args.malloc_guard), flat))
    outcomes: dict[Path, list[Outcome]] = {d: [] for d in kernel_dirs}
    for (d, c), v in zip(flat, verdicts, strict=True):
        outcomes[d].append(Outcome(candidate=c, verdict=v))
    for d in kernel_dirs:
        write_provenance(d, args.out / d.name, outcomes[d])

    tally: Counter[tuple[str, str]] = Counter()
    for o in (o for os_ in outcomes.values() for o in os_):
        v = o.verdict
        reason = ("kept" if o.kept else "build fails" if not v.build else "tests pass" if o.mode == "partial"
                  else "tests fail" if not v.F else "allocates" if o.mode == "hazard" and not v.R
                  else "no hazard" if o.mode == "hazard" else "no allocation")
        tally[(o.candidate.rung, reason)] += 1
    print(f"{len(kernel_dirs)} kernels, {len(flat)} candidates")
    for rung in args.rungs.split(","):
        row = {r: tally[(rung, r)] for r in ("kept", "build fails", "tests fail", "tests pass", "no allocation",
                                            "allocates", "no hazard") if tally[(rung, r)] or r in ("kept", "tests fail")}
        print(f"  {rung:9} " + ", ".join(f"{r} {n}" for r, n in row.items()))


if __name__ == "__main__":
    main()
