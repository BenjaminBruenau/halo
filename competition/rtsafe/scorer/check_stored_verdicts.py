"""Re-score every kernel's references, kept allocating variants and stub, and compare with the verdicts stored in
its provenance.json when the kernel was generated. A verdict is (build, F, R). Allocation counts are compared apart,
because another compiler or standard library can change them without changing a verdict.

Inside the Halo image, from the repository root, with malloc-guard built by build_malloc_guard.sh:
    python -m competition.rtsafe.scorer.check_stored_verdicts --kernels <rt-swe-bench>/synthetic/dataset/kernels \
        --malloc-guard <prefix> --out <results.jsonl>
Exits 1 if any verdict differs."""

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from competition.rtsafe.scorer.verdict import AllocStats, ScoredVerdict, Verdict, score_kernel

CandidateKind = Literal["reference", "variant", "stub"]


class Candidate(BaseModel):
    kernel: str
    kind: CandidateKind
    file: str
    expected_build: int | None
    expected_F: int
    expected_R: int | None
    expected_alloc: AllocStats | None


class Comparison(BaseModel):
    candidate: Candidate
    rescored: ScoredVerdict

    @property
    def verdict_matches(self) -> bool:
        c = self.candidate
        return (
            (c.expected_build is None or c.expected_build == self.rescored.build)
            and c.expected_F == self.rescored.F
            and (c.expected_R is None or c.expected_R == self.rescored.R)
        )

    @property
    def counts_match(self) -> bool | None:
        """None when the generator stored no counts, as for the stub."""
        expected, got = self.candidate.expected_alloc, self.rescored.alloc
        if expected is None:
            return None
        return got is not None and expected.model_dump(exclude={"sites"}) == got.model_dump(exclude={"sites"})


def build_candidates(kernel_dir: Path) -> list[Candidate]:
    gates = json.loads((kernel_dir / "provenance.json").read_text())["gates"]
    kernel = kernel_dir.name
    candidates = []
    for file in ("reference.hpp", "reference_2.hpp"):
        stored = Verdict.model_validate(gates["G1"][file])
        candidates.append(
            Candidate(kernel=kernel, kind="reference", file=file, expected_build=stored.build, expected_F=stored.F,
                      expected_R=stored.R, expected_alloc=stored.alloc)
        )
    for name in gates["G3"]["kept"]:
        stored = Verdict.model_validate(gates["G3"][name])
        candidates.append(
            Candidate(kernel=kernel, kind="variant", file=f"variants/{name}", expected_build=stored.build,
                      expected_F=stored.F, expected_R=stored.R, expected_alloc=stored.alloc)
        )
    # The generator stores only the stub's functional verdict: a stub must build and fail its test.
    candidates.append(
        Candidate(kernel=kernel, kind="stub", file="stub.hpp", expected_build=None, expected_F=gates["G2"]["stub_F"],
                  expected_R=None, expected_alloc=None)
    )
    return candidates


def compare(kernel_dir: Path, candidate: Candidate, malloc_guard: Path) -> Comparison:
    return Comparison(candidate=candidate, rescored=score_kernel(kernel_dir, kernel_dir / candidate.file, malloc_guard))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernels", type=Path, required=True, help="kernel directories, as RT-SWE-Bench's "
                        "synthetic/dataset/kernels")
    parser.add_argument("--malloc-guard", type=Path, required=True, help="malloc-guard install prefix")
    parser.add_argument("--out", type=Path, required=True, help="JSONL file for every comparison")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    kernel_dirs = sorted(p for p in args.kernels.iterdir() if p.is_dir())
    work = [(d, c) for d in kernel_dirs for c in build_candidates(d)]

    with ThreadPoolExecutor(args.jobs) as pool:
        comparisons = list(pool.map(lambda dc: compare(dc[0], dc[1], args.malloc_guard), work))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for comp in comparisons:
            f.write(json.dumps({**comp.model_dump(), "verdict_matches": comp.verdict_matches,
                                "counts_match": comp.counts_match}) + "\n")

    totals, verdict_ok, counts_ok = Counter(), Counter(), Counter()
    for comp in comparisons:
        kind = comp.candidate.kind
        totals[kind] += 1
        verdict_ok[kind] += comp.verdict_matches
        counts_ok[kind] += comp.counts_match is True
    print(f"{len(kernel_dirs)} kernels, {len(comparisons)} candidates")
    for kind in ("reference", "variant", "stub"):
        counts = f", counts {counts_ok[kind]}/{totals[kind]}" if kind != "stub" else ""
        print(f"  {kind:9} verdict {verdict_ok[kind]}/{totals[kind]}{counts}")
    differing = [c for c in comparisons if not c.verdict_matches]
    for comp in differing:
        c, r = comp.candidate, comp.rescored
        print(f"  DIFFERS {c.kernel}/{c.file}: stored build={c.expected_build} F={c.expected_F} R={c.expected_R}, "
              f"now build={r.build} F={r.F} R={r.R} {r.build_error or r.mismatch}")
    sys.exit(1 if differing else 0)


if __name__ == "__main__":
    main()
