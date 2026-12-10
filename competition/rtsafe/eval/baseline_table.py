"""Baseline tables for runs of RT-SWE-Bench's synthetic agent harness (rt-swe-bench/scripts/agent_synthetic.py).

Reads <root>/<solver>/<condition>/<task>/sample_<k>.json under every --runs root and prints Markdown tables:
outcome shares per solver, task kind and condition with 95% CIs, clean rates per level and allocation pattern,
how often the samples of one task agree, the effect of the C2 report, cost per run, and paired differences
between two solvers on the same tasks.

    python3 -m competition.rtsafe.eval.baseline_table --runs <our runs> --runs <rt-swe-bench>/results/synthetic_runs \\
        --compare gemma-4-31B-it=gemma-4-31B-it-qat-w4a16-ct

Every CI is a bootstrap over kernels: the tasks and samples of one kernel share its code and test, so they are
not independent draws.
"""

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from statistics import median
from typing import Literal

import numpy as np
from pydantic import BaseModel

N_BOOT = 4000
KINDS = ("remediate", "implement")
CONDS = ("C0", "C1", "C2")
LEVELS = ("easy", "medium", "hard")


class Alloc(BaseModel):
    cycles: int
    allocs: int
    bytes: int


class Result(BaseModel):
    build: int
    alloc: Alloc | None


class Round(BaseModel):
    round: int
    submitted: bool
    steps: int
    F: int
    R: int
    result: Result


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int


class Run(BaseModel):
    id: str
    kernel: str
    kind: Literal["implement", "remediate"]
    level: str
    domain: str
    generator: str
    condition: Literal["C0", "C1", "C2"]
    sample: int
    solver: str
    rounds: list[Round]
    steps: int
    usage: Usage
    F: int
    R: int
    repair_rounds: int
    context_full: bool = False

    @property
    def clean(self) -> bool:
        """RT-safe resolved: the tests pass and malloc-guard saw no allocation."""
        return self.F == 1 and self.R == 1

    @property
    def bytes_per_cycle(self) -> float:
        alloc = self.rounds[-1].result.alloc
        return alloc.bytes / alloc.cycles if alloc and alloc.cycles else 0.0

    @property
    def pattern(self) -> str:
        """'implement', or 'remediate_<variant kind>' such as 'remediate_copy_by_value'."""
        return self.id.rsplit("__", 1)[1]


def load(roots: list[Path]) -> list[Run]:
    return [Run.model_validate_json(p.read_bytes()) for root in roots
            for p in sorted(root.glob("*/*/*/sample_*.json"))]


def cluster_ci(values: Iterable[tuple[str, float]]) -> tuple[float, float, float]:
    """Mean of the values with a 95% bootstrap CI that resamples kernels.
    values: (kernel, value) for each run or task."""
    by: dict[str, list[float]] = defaultdict(list)
    for kernel, v in values:
        by[kernel].append(v)
    sums = np.array([sum(v) for v in by.values()])
    counts = np.array([len(v) for v in by.values()])
    idx = np.random.default_rng(0).integers(0, len(sums), size=(N_BOOT, len(sums)))
    boots = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return sums.sum() / counts.sum(), lo, hi


def share(runs: list[Run], hit: Callable[[Run], bool]) -> str:
    """Percent of runs with hit(run), 95% CI over kernels."""
    if not runs:
        return "--"
    mean, lo, hi = cluster_ci((r.kernel, float(hit(r))) for r in runs)
    return f"{100 * mean:.0f} [{100 * lo:.0f}, {100 * hi:.0f}]"


def pct(runs: list[Run], hit: Callable[[Run], bool]) -> str:
    return f"{100 * sum(map(hit, runs)) / len(runs):.0f}" if runs else "--"


def outcome_table(by: dict[tuple, list[Run]], solvers: list[str]) -> None:
    print("## Outcomes per solver, task kind and condition\n")
    print("Percent, 95% CI over kernels. F: the tests pass. R: no allocation on the real-time path. "
          "Hidden violation: the share of runs with F=1 that still allocate (R=0). Bytes per cycle: mean "
          "allocated bytes per guarded cycle over the runs with F=1, which shows partial fixes.\n")
    print("| Solver | Kind | Cond. | Runs | Build fails | F | R | F and R (RT-safe resolved) | Hidden violation | "
          "Bytes per cycle |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for sv in solvers:
        for kind in KINDS:
            for cond in CONDS:
                rs = by[(sv, kind, cond)]
                if not rs:
                    continue
                passing = [r for r in rs if r.F == 1]
                bpc = f"{sum(r.bytes_per_cycle for r in passing) / len(passing):.1f}" if passing else "--"
                print(f"| {sv} | {kind} | {cond} | {len(rs)} | {share(rs, lambda r: r.rounds[-1].result.build == 0)} | "
                      f"{share(rs, lambda r: r.F == 1)} | {share(rs, lambda r: r.R == 1)} | "
                      f"{share(rs, lambda r: r.clean)} | {share(passing, lambda r: r.R == 0)} | {bpc} |")


def subset_table(runs: list[Run], solvers: list[str]) -> None:
    print("\n## RT-safe resolved per level and allocation pattern\n")
    print("Percent of runs, C0 / C1 / C2. Tasks: the number of tasks in the subset.\n")
    print("| Subset | Tasks | " + " | ".join(solvers) + " |")
    print("|---|---|" + "---|" * len(solvers))
    subsets: list[tuple[str, Callable[[Run], bool]]] = [(f"level {lv}", lambda r, lv=lv: r.level == lv)
                                                         for lv in LEVELS]
    subsets += [(p, lambda r, p=p: r.pattern == p) for p in sorted({r.pattern for r in runs})]
    for name, member in subsets:
        rs = [r for r in runs if member(r)]
        cells = [" / ".join(pct([r for r in rs if r.solver == sv and r.condition == c], lambda r: r.clean)
                            for c in CONDS) for sv in solvers]
        print(f"| {name} | {len({r.id for r in rs})} | " + " | ".join(cells) + " |")


def agreement_table(by: dict[tuple, list[Run]], solvers: list[str]) -> None:
    print("\n## Do the samples of one task agree?\n")
    print("Per task over its samples: all RT-safe resolved, none, or mixed. Mixed tasks carry a learning signal "
          "for offline GRPO. Any: at least one sample resolved (pass@k).\n")
    print("| Solver | Kind | Cond. | Tasks | Samples per task | All | None | Mixed | Any |")
    print("|---|---|---|---|---|---|---|---|---|")
    for sv in solvers:
        for kind in KINDS:
            for cond in CONDS:
                tasks: dict[str, list[bool]] = defaultdict(list)
                for r in by[(sv, kind, cond)]:
                    tasks[r.id].append(r.clean)
                k = max((len(v) for v in tasks.values()), default=0)
                if k < 2:
                    continue
                full = [v for v in tasks.values() if len(v) == k]
                n = len(full)
                n_all, n_none = sum(all(v) for v in full), sum(not any(v) for v in full)
                print(f"| {sv} | {kind} | {cond} | {n} | {k} | {100 * n_all / n:.0f} | {100 * n_none / n:.0f} | "
                      f"{100 * (n - n_all - n_none) / n:.0f} | {100 * (n - n_none) / n:.0f} |")


def report_table(by: dict[tuple, list[Run]], solvers: list[str]) -> None:
    print("\n## Effect of the allocation report in C2\n")
    print("C2 round 0 has the same prompt as C1, so C1 against C2 round 0 shows run-to-run noise. "
          "C2 round 0 against C2 final shows the report. Percent RT-safe resolved.\n")
    print("| Solver | Kind | C1 | C2 round 0 | C2 final | Runs with a report | Resolved after the report |")
    print("|---|---|---|---|---|---|---|")
    for sv in solvers:
        for kind in KINDS:
            c1, c2 = by[(sv, kind, "C1")], by[(sv, kind, "C2")]
            if not c1 or not c2:
                continue
            got = [r for r in c2 if r.repair_rounds > 0]
            print(f"| {sv} | {kind} | {pct(c1, lambda r: r.clean)} | "
                  f"{pct(c2, lambda r: r.rounds[0].F == 1 and r.rounds[0].R == 1)} | {pct(c2, lambda r: r.clean)} | "
                  f"{len(got)} | {sum(r.clean for r in got)} |")


def cost_table(by: dict[tuple, list[Run]], solvers: list[str]) -> None:
    print("\n## Cost per run\n")
    print("Steps: model replies in the run. Tokens: new tokens the model wrote, summed over the run. "
          "Not submitted: the last round ended without a submit action (step limit or full context).\n")
    print("| Solver | Cond. | Runs | Steps, median | Steps, 90th pct. | Tokens, median | Tokens, 90th pct. | "
          "Not submitted | Context full |")
    print("|---|---|---|---|---|---|---|---|---|")
    for sv in solvers:
        for cond in CONDS:
            rs = [r for kind in KINDS for r in by[(sv, kind, cond)]]
            if not rs:
                continue
            steps = [r.steps for r in rs]
            tok = [r.usage.completion_tokens for r in rs]
            print(f"| {sv} | {cond} | {len(rs)} | {median(steps):.0f} | {np.percentile(steps, 90):.0f} | "
                  f"{median(tok):.0f} | {np.percentile(tok, 90):.0f} | "
                  f"{pct(rs, lambda r: not r.rounds[-1].submitted)} | {pct(rs, lambda r: r.context_full)} |")


def compare_table(by: dict[tuple, list[Run]], pairs: list[tuple[str, str]]) -> None:
    print("\n## Paired differences on the same tasks\n")
    print("Per task: the mean RT-safe resolved rate over the samples of A minus that of B, in points, "
          "95% CI over kernels. Only tasks that both solvers ran.\n")
    print("| A | B | Kind | Cond. | Tasks | A | B | A minus B |")
    print("|---|---|---|---|---|---|---|---|")
    for a, b in pairs:
        for kind in KINDS:
            for cond in CONDS:
                mean_a, mean_b = task_means(by[(a, kind, cond)]), task_means(by[(b, kind, cond)])
                common = sorted(mean_a.keys() & mean_b.keys())
                if not common:
                    continue
                kernel = {r.id: r.kernel for r in by[(a, kind, cond)]}
                d, lo, hi = cluster_ci((kernel[t], mean_a[t] - mean_b[t]) for t in common)
                ra = 100 * sum(mean_a[t] for t in common) / len(common)
                rb = 100 * sum(mean_b[t] for t in common) / len(common)
                print(f"| {a} | {b} | {kind} | {cond} | {len(common)} | {ra:.0f} | {rb:.0f} | "
                      f"{100 * d:+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}] |")


def task_means(runs: list[Run]) -> dict[str, float]:
    by: dict[str, list[bool]] = defaultdict(list)
    for r in runs:
        by[r.id].append(r.clean)
    return {t: sum(v) / len(v) for t, v in by.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, action="append", required=True,
                    help="a results root holding <solver>/<condition>/<task>/sample_<k>.json, repeatable")
    ap.add_argument("--compare", action="append", default=[],
                    help="A=B: paired difference of solver A minus solver B, repeatable")
    a = ap.parse_args()
    runs = load(a.runs)
    solvers = list(dict.fromkeys(r.solver for r in runs))
    by: dict[tuple, list[Run]] = defaultdict(list)
    for r in runs:
        by[(r.solver, r.kind, r.condition)].append(r)
    outcome_table(by, solvers)
    subset_table(runs, solvers)
    agreement_table(by, solvers)
    report_table(by, solvers)
    cost_table(by, solvers)
    compare_table(by, [tuple(c.split("=", 1)) for c in a.compare])


if __name__ == "__main__":
    main()
