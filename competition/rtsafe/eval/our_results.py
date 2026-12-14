"""Our own benchmark results as a table, and beside them the results of a run of eval/judged_eval.sh on the same tasks.

our_results.csv holds one line per task: its level, kind and library, which part of the benchmark eval/judged_eval.sh runs
(eval_command) and for every seed if the untouched model (base) and our model (ours) solved it, 1 or 0.

    python -m competition.rtsafe.eval.our_results
        our results on the whole benchmark and on the parts that eval/judged_eval.sh runs
    python -m competition.rtsafe.eval.our_results <output dir>/seed_0 [<other output dir>/seed_0 ...]
        these runs beside ours, counted only on the tasks that all of them have
"""

import argparse
import csv
from pathlib import Path

from competition.rtsafe.realcode.agent import Session

RESULTS = Path(__file__).with_name("our_results.csv")
LEVELS = ("easy", "medium", "hard", "super hard")
Solved = dict[str, bool]


def table(tasks: dict[str, str], runs: dict[str, Solved]) -> str:
    """Solved tasks per level (tasks: id -> level) and run as a Markdown table."""
    lines = [f"| Level | Tasks | {' | '.join(runs)} |", "|---|---|" + "---|" * len(runs)]
    for level in (*LEVELS, "all"):
        chosen = [t for t, its_level in tasks.items() if level in (its_level, "all")]
        if chosen:
            solved = (str(sum(run[t] for t in chosen)) for run in runs.values())
            lines.append(f"| {level} | {len(chosen)} | {' | '.join(solved)} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="*", help="result folders of eval/judged_eval.sh, <output dir>/seed_<n>")
    args = parser.parse_args()
    with RESULTS.open(newline="") as f:
        rows = list(csv.DictReader(f))
    levels = {r["task"]: r["level"] for r in rows}
    ours: dict[str, Solved] = {
        column.replace("_", " "): {r["task"]: r[column] == "1" for r in rows}
        for column in rows[0] if column.startswith(("base_seed", "ours_seed"))
    }
    if args.runs:
        theirs: dict[str, Solved] = {}
        for folder in args.runs:
            sessions = [Session.model_validate_json(p.read_text()) for p in folder.glob("*/session_*.json")]
            name = f"this run: {sessions[0].model} seed {sessions[0].seed}"
            theirs[name] = {s.task: bool(s.verdict and s.verdict.solved) for s in sessions}
        shared = {t: level for t, level in levels.items() if all(t in run for run in theirs.values())}
        print(f"Tasks solved, our own runs and this one, on the same {len(shared)} tasks:\n\n{table(shared, ours | theirs)}")
        return
    parts = {
        "The whole benchmark": ("default", "LEVELS=all", "no"),
        "What eval/judged_eval.sh runs": ("default",),
        "What it runs with LEVELS=all": ("default", "LEVELS=all"),
    }
    for title, part in parts.items():
        tasks = {r["task"]: r["level"] for r in rows if r["eval_command"] in part}
        print(f"{title}, {len(tasks)} tasks, tasks solved:\n\n{table(tasks, ours)}\n")


if __name__ == "__main__":
    main()
