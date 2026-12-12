"""Real-code eval with the files given, scoring: every answer of repo_files_ask that has a patch and no verdict yet
goes to the scorer, each distinct patch of a task once (RT-SWE-Bench's scripts/evaluate.sh, or
competition/rtsafe/realcode's for the mined tasks), with its logs beside the answer. Prints a table per task and
condition, with R+ where the scorer reports it. Runs on the host, because the scorers start Docker containers.

From the repository root:
    python3 -m competition.rtsafe.eval.repo_files_score --benchmark <folder with tasks/> --out <dir> \
        [--scorer <evaluate.sh>] [--match <regex of task ids>]
The scorer defaults to the benchmark's own scripts/evaluate.sh. Generated task sets outside a benchmark name
competition/rtsafe/realcode/scripts/evaluate.sh.
"""

import argparse
import os
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from competition.rtsafe.eval.repo_files_eval import Answer, RepoVerdict


def score(args: argparse.Namespace) -> None:
    paths = [p for p in sorted(args.out.glob("*/*/seed_*.json")) if re.search(args.match, p.parts[-3])]
    scorer = (args.scorer or args.benchmark / "scripts" / "evaluate.sh").resolve()
    answers = {path: Answer.model_validate_json(path.read_text()) for path in paths}
    # Seeds often write the same patch, and the same patch on the same task builds and tests the same, so each distinct
    # patch is scored once. Its verdict, logs path included, goes to every answer with that patch.
    verdicts = {(a.task, a.diff): a.verdict for a in answers.values() if a.diff and a.verdict is not None}
    pending: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for path, a in answers.items():
        if a.diff and a.verdict is None:
            pending[(a.task, a.diff)].append(path)

    def one(key: tuple[str, str]) -> None:
        group = pending[key]
        if key not in verdicts:
            first = group[0]
            patch = first.with_suffix(".diff")
            patch.write_text(key[1])
            env = {**os.environ, "LOG_DIR": str(first.with_suffix(".logs").resolve())}
            task = (args.benchmark / "tasks" / key[0]).resolve()
            line = subprocess.run(["bash", str(scorer), str(task), str(patch.resolve())],
                                  env=env, capture_output=True, text=True, check=True).stdout
            verdicts[key] = RepoVerdict.model_validate_json(line.strip().splitlines()[-1])
        for path in group:
            answers[path].verdict = verdicts[key]
            path.write_text(answers[path].model_dump_json(indent=1))

    print(f"{sum(map(len, pending.values()))} answers to score, {sum(k not in verdicts for k in pending)} distinct "
          "patches to build", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(one, pending))
    table: dict[tuple[str, str], list[Answer]] = defaultdict(list)
    for a in answers.values():
        table[(a.task, a.condition)].append(a)
    print("| Task | Cond. | Answers | Patch | Applied | Build | F | R | F and R | F and R+ |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (task, cond), rs in sorted(table.items()):
        v = [a.verdict for a in rs if a.verdict]
        plus = str(sum(x.F * x.Rplus for x in v if x.Rplus is not None)) if any(x.Rplus is not None for x in v) else "n/a"
        print(f"| {task} | {cond} | {len(rs)} | {sum(bool(a.diff) for a in rs)} | {sum(x.applied for x in v)} | "
              f"{sum(x.build for x in v)} | {sum(x.F for x in v)} | {sum(x.R for x in v)} | "
              f"{sum(x.F * x.R for x in v)} | {plus} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, required=True, help="a folder with tasks/<id>/")
    parser.add_argument("--scorer", type=Path, help="evaluate.sh to use (default: the benchmark's scripts/evaluate.sh)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--match", default="", help="only tasks whose id this regex finds, such as ^(ruckig|q)[.]")
    parser.add_argument("--jobs", type=int, default=3, help="patches built at once")
    score(parser.parse_args())


if __name__ == "__main__":
    main()
