"""The gates of the framework task generator, as in RT-SWE-Bench's synthetic generator, with R+ and a coverage check.

Before G1 the values the test traces with reference.hpp become the expected values of every other build (trace.py),
so the second reference must reproduce them.
G0: the stub compiles and links with the test, so the test uses only the API that stub.hpp declares. A test that
    calls anything else could not be solved from the spec and the stub, and its compiler errors would show the
    checker's repairs a member that neither file has.
G1: both references build, pass the test and pass R+, and the test runs nearly every line of the reference's
    real-time path (coverage.py).
G2: the stub fails the test, and the test fails most compiling mutants of the reference (mutate.py).
G3: the variants of the reference that passed G1 and G2. An allocating variant passes the test and allocates (F=1,
    R=0), a hazard variant passes the test and R but not R+ (it locks, waits, sleeps or does I/O on the real-time
    path). At least one variant must be kept.
Every label comes from the scorer. No gate asks whether a model can solve the task."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.datagen import mutate
from competition.rtsafe.scorer.coverage import LineCoverage, rt_line_coverage
from competition.rtsafe.scorer.trace import record_trace, write_expected_trace
from competition.rtsafe.scorer.verdict import RuntimeVerdict, ScoredVerdict, score_kernel, score_runtime

REFERENCES = ("reference.hpp", "reference_2.hpp")


def seed_of(*parts: str) -> int:
    return int(hashlib.sha256("/".join(parts).encode()).hexdigest()[:8], 16)


def is_clean(v: ScoredVerdict) -> bool:
    return v.build == 1 and v.F == 1 and v.R == 1 and v.Rplus == 1


def is_allocating(v: ScoredVerdict) -> bool:
    return v.F == 1 and v.R == 0


def is_hazard(v: ScoredVerdict) -> bool:
    return v.F == 1 and v.R == 1 and v.Rplus == 0


class GateConfig(BaseModel):
    mutants_per_kernel: int
    min_compiling_mutants: int
    min_kill_rate: float
    min_rt_line_coverage: float


class G0(BaseModel):
    stub: RuntimeVerdict


class G1(BaseModel):
    references: dict[str, ScoredVerdict]
    coverage: LineCoverage | None  # of reference.hpp, None when its instrumented build or run failed
    traced: int = 0  # values the test traced with reference.hpp, the expected values of every other build


class G2(BaseModel):
    mutants: int
    compiled: int
    killed: int
    survivors: list[str]  # descriptions of the compiling mutants the test passed

    @property
    def kill_rate(self) -> float:
        return self.killed / self.compiled if self.compiled else 0.0


class G3(BaseModel):
    variants: dict[str, ScoredVerdict]  # by pattern, the file name in variants/ without .hpp

    @property
    def kept(self) -> list[str]:
        """Allocating variants: remediate tasks."""
        return sorted(name for name, v in self.variants.items() if is_allocating(v))

    @property
    def kept_hazard(self) -> list[str]:
        """Hazard variants: harden tasks, judged by R+."""
        return sorted(name for name, v in self.variants.items() if is_hazard(v))


class GateResult(BaseModel):
    g0: G0 | None = None
    g1: G1 | None = None
    g2: G2 | None = None
    g3: G3 | None = None
    rejected: str | None = None  # "G0 ...", "G1 ...", "G2 ...", "G3 ...", or None when accepted


def run_gates(kernel_dir: Path, config: GateConfig, malloc_guard: Path, jobs: int) -> GateResult:
    """G0, G1 and G2 on a candidate directory (spec.md, reference.hpp, reference_2.hpp, stub.hpp, test.cpp). Stops at
    the first gate that fails. G3 (gate_variants) follows when both pass, because the variants are written from the
    reference that passed them. Writes kernel_dir/expected_trace.hpp from reference.hpp (empty when it does
    not build or run) and the mutants to kernel_dir/mutants/."""
    traced = record_trace(kernel_dir, kernel_dir / "reference.hpp", malloc_guard) or []
    write_expected_trace(kernel_dir, traced)
    with ThreadPoolExecutor(jobs) as pool:
        stub = pool.submit(score_runtime, kernel_dir, kernel_dir / "stub.hpp", malloc_guard, None)
        refs = dict(zip(REFERENCES, pool.map(lambda name: score_kernel(kernel_dir, kernel_dir / name, malloc_guard),
                                             REFERENCES), strict=True))
        coverage = rt_line_coverage(kernel_dir, kernel_dir / "reference.hpp", malloc_guard)
        result = GateResult(g0=G0(stub=stub.result()), g1=G1(references=refs, coverage=coverage, traced=len(traced)))
        if result.g0.stub.build != 1:
            result.rejected = "G0 the stub does not compile and link with the test"
            return result
        failed = [name for name, v in refs.items() if not is_clean(v)]
        if failed:
            result.rejected = "G1 " + ", ".join(f"{n} build={refs[n].build} F={refs[n].F} R={refs[n].R} "
                                                 f"R+={refs[n].Rplus}" for n in failed)
            return result
        if coverage is None or coverage.fraction < config.min_rt_line_coverage:
            got = "no coverage report" if coverage is None else f"{coverage.fraction:.2f}"
            result.rejected = f"G1 coverage {got} of the real-time lines"
            return result

        source = (kernel_dir / "reference.hpp").read_text()
        mutants = mutate.mutants(source, config.mutants_per_kernel, seed_of(kernel_dir.name, "mutants"))
        mutant_dir = kernel_dir / "mutants"
        mutant_dir.mkdir(exist_ok=True)
        paths = []
        for i, (description, text) in enumerate(mutants):
            path = mutant_dir / f"m{i:02d}.hpp"
            path.write_text(f"// mutant: {description}\n{text}")
            paths.append(path)
        scored = pool.map(lambda p: score_runtime(kernel_dir, p, malloc_guard, None), paths)
        compiled = [(d, v) for (d, _), v in zip(mutants, scored, strict=True) if v.build == 1]
        result.g2 = G2(mutants=len(mutants), compiled=len(compiled), killed=sum(v.F == 0 for _, v in compiled),
                       survivors=[d for d, v in compiled if v.F == 1])
        if result.g0.stub.F != 0:
            result.rejected = "G2 the stub passes the test"
            return result
        if result.g2.compiled < config.min_compiling_mutants or result.g2.kill_rate < config.min_kill_rate:
            result.rejected = f"G2 kill rate {result.g2.kill_rate:.2f} of {result.g2.compiled} compiling mutants"
        return result


def gate_variants(kernel_dir: Path, result: GateResult, variants: list[Path], malloc_guard: Path,
                  jobs: int) -> GateResult:
    """result with G3 on the given variant files (each named <pattern>.hpp): rejected unless one is kept as an
    allocating or a hazard variant."""
    with ThreadPoolExecutor(jobs) as pool:
        scored = list(pool.map(lambda v: score_kernel(kernel_dir, v, malloc_guard), variants))
    g3 = G3(variants={v.stem: verdict for v, verdict in zip(variants, scored, strict=True)})
    return result.model_copy(update={"g3": g3, "rejected": None if g3.kept or g3.kept_hazard else
                                     "G3 no variant passes the test and allocates or blocks"})
