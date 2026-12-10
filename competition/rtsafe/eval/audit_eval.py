"""TA, the audit: the model lists the heap allocations that happen while update() of a real controller runs, given the
files the task's reference touches, with line numbers. Its list is compared with the sites malloc-guard recorded on the
unpatched code (the task's oracle.txt). Two measures: by line, a recorded site in the repository counts as found when a
listed site names the same file and a line at most LINE_SLACK away. By function, a recorded site counts as found when a
listed site names its function. Sites that malloc-guard attributes to a library header (an inlined allocation) count
only by function.

On the host, from the repository root (Docker reads the files from the benchmark image):
    VLLM_SERVER_URL=... python3 -m competition.rtsafe.eval.audit_eval --benchmark <rt-swe-bench> \\
        --model <served name> --seeds 0,1,2 --out <dir>
"""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, ValidationError

from competition.rtsafe.eval.client import chat, request_seed
from competition.rtsafe.eval.repo_tasks import DESIGN_HALF, AllocationSite, RepoTask, load_repo_task, numbered

LINE_SLACK = 2
JSON_BLOCK = re.compile(r"```json\s*\n(.*?)```", re.S)

SYSTEM = """You are a C++ engineer reviewing ros2_controllers code (ROS 2 Jazzy) that runs in a hard real-time control
loop. The controller's update() method and everything it calls run once per control cycle and must not allocate or free
heap memory."""

TASK = """List every place in these files where heap memory is allocated or freed while update() runs, directly or in a
function that update() calls. Count hidden allocations too, for example copies of containers, strings or messages that
hold them. Each file is shown with its line numbers. Answer with a JSON list in one ```json block, one object per place:
[{"file": "<path>", "line": <line number>, "function": "<function>", "reason": "<what allocates>"}]. An empty list
means that update() does not allocate."""


class ListedSite(BaseModel):
    file: str
    line: int
    function: str = ""
    reason: str = ""


class AuditAnswer(BaseModel):
    task: str
    seed: int
    reply: str
    parsed: bool
    listed: list[ListedSite]
    recorded: list[AllocationSite]

    def matches(self, site: AllocationSite, listed: ListedSite) -> bool:
        same_file = listed.file == site.path or Path(listed.file).name == Path(site.path).name
        return same_file and abs(listed.line - site.line) <= LINE_SLACK

    @property
    def repo_sites(self) -> list[AllocationSite]:
        return [s for s in self.recorded if s.in_repository]

    @property
    def found(self) -> int:
        return sum(any(self.matches(s, ls) for ls in self.listed) for s in self.repo_sites)

    @property
    def found_by_function(self) -> int:
        listed = {_short(ls.function) for ls in self.listed}
        return sum(_short(s.function) in listed for s in self.recorded)

    @property
    def correct(self) -> int:
        return sum(any(self.matches(s, ls) for s in self.repo_sites) for ls in self.listed)


def _short(function: str) -> str:
    """The bare name of a function as a model or malloc-guard writes it: pkg::Class::update(...) gives update."""
    return function.split("(")[0].strip().split("::")[-1]


def build_messages(task: RepoTask) -> list[dict[str, str]]:
    files = "\n\n".join(f"{path}\n```\n{numbered(text)}```" for path, text in task.files.items())
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{TASK}\n\n{files}"}]


def parse_listed(reply: str) -> list[ListedSite] | None:
    """The sites of the reply's last JSON block, or None when there is no valid list. The reply is model output, so a
    malformed one is a result, not an error."""
    blocks = JSON_BLOCK.findall(reply)
    if not blocks:
        return None
    try:
        return [ListedSite.model_validate(item) for item in json.loads(blocks[-1])]
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, required=True, help="RT-SWE-Bench checkout")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--tasks", default=",".join(DESIGN_HALF))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-url", default=os.environ.get("VLLM_SERVER_URL"))
    parser.add_argument("--rescore", action="store_true", help="report on the saved answers in --out, no model calls")
    args = parser.parse_args()
    if not args.server_url and not args.rescore:
        parser.error("set VLLM_SERVER_URL or pass --server-url")

    if args.rescore:
        answers = [AuditAnswer.model_validate_json(line) for line in (args.out / "audit.jsonl").read_text().splitlines()]
    else:
        answers = ask(args)
    print_report(answers)


def ask(args: argparse.Namespace) -> list[AuditAnswer]:
    tasks = [load_repo_task(args.benchmark / "tasks" / t) for t in args.tasks.split(",")]
    jobs = [(t, int(s)) for t in tasks for s in args.seeds.split(",")]

    def one(job: tuple[RepoTask, int]) -> AuditAnswer:
        task, seed = job
        reply, _, _ = chat(args.server_url, args.model, build_messages(task), request_seed(seed, f"audit/{task.id}"))
        listed = parse_listed(reply)
        return AuditAnswer(task=task.id, seed=seed, reply=reply, parsed=listed is not None, listed=listed or [],
                           recorded=task.sites)

    with ThreadPoolExecutor(len(jobs)) as pool:
        answers = list(pool.map(one, jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "audit.jsonl").open("w") as f:
        f.writelines(a.model_dump_json() + "\n" for a in answers)
    return answers


def print_report(answers: list[AuditAnswer]) -> None:
    print("| Task | Seed | Valid list | Recorded sites (in repository) | Found by line | Found by function | Listed | "
          "Listed and right by line |")
    print("|---|---|---|---|---|---|---|---|")
    for a in answers:
        print(f"| {a.task} | {a.seed} | {'yes' if a.parsed else 'no'} | {len(a.recorded)} ({len(a.repo_sites)}) | "
              f"{a.found} | {a.found_by_function} | {len(a.listed)} | {a.correct} |")
    repo = sum(len(a.repo_sites) for a in answers)
    recorded = sum(len(a.recorded) for a in answers)
    listed = sum(len(a.listed) for a in answers)
    print(f"\nBy line: recall {100 * sum(a.found for a in answers) / repo:.0f}% of {repo} recorded sites in the "
          f"repository, precision {100 * sum(a.correct for a in answers) / listed:.0f}% of {listed} listed sites. "
          f"By function: recall {100 * sum(a.found_by_function for a in answers) / recorded:.0f}% of {recorded} "
          "recorded sites.")


if __name__ == "__main__":
    main()
