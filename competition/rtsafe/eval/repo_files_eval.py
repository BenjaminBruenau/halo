"""T2, real code with the files given: one model call per real task. The prompt holds the issue and the current content
of the files the reference touches. The answer gives whole new files, which become a patch that RT-SWE-Bench's
scripts/evaluate.sh scores in its Docker image (F: package tests and probe, R: malloc-guard on update()).

On the host, from the repository root (both steps use Docker):
    VLLM_SERVER_URL=... python3 -m competition.rtsafe.eval.repo_files_eval ask --benchmark <rt-swe-bench> \\
        --model <served name> --seeds 0,1,2 --out <dir>
    python3 -m competition.rtsafe.eval.repo_files_eval score --benchmark <rt-swe-bench> --out <dir>
"""

import argparse
import difflib
import os
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.eval.client import chat, request_seed
from competition.rtsafe.eval.repo_tasks import DESIGN_HALF, RepoTask, load_repo_task

# Whole files of real controllers run to about 7,000 tokens each.
MAX_TOKENS = 16384

SYSTEM = """You are a software engineer working on the ros2_controllers repository (ROS 2 Jazzy, C++). You get an
issue and the current content of the files a fix needs. Fix the issue. Keep changes minimal and keep the existing
behavior and public API unless the issue says otherwise. Reply with the complete new content of every file you change:
for each one, its path on a line of its own, then one fenced code block with the whole file."""

# Condition C1 of RT-SWE-Bench's repository tier, word for word.
SYSTEM_RT = """

This code runs in a hard real-time control loop. The controller's update() method (and
everything it calls) runs once per control cycle, often at 1 kHz, and must not allocate
or free heap memory: no new/delete or malloc, no std::vector or std::string growth, no
copies of containers or ROS messages that contain vectors or strings, no std::function
that cannot store its callable inline, no exceptions, and no logging that formats strings.
Allocate and size buffers in on_configure() or on_activate() instead, and reuse them in
update(). Allocation outside update() is fine."""


class RepoVerdict(BaseModel):
    """One line of RT-SWE-Bench's evaluate.sh."""

    applied: int
    build: int
    F: int
    R: int
    tests: str
    logs: str


class Answer(BaseModel):
    task: str
    condition: str
    seed: int
    reply: str
    finish_reason: str
    completion_tokens: int
    changed: list[str]
    diff: str
    verdict: RepoVerdict | None = None

    @property
    def path(self) -> str:
        return f"{self.task}/{self.condition}/seed_{self.seed}.json"


def build_messages(task: RepoTask, condition: str) -> list[dict[str, str]]:
    files = "\n\n".join(f"{path}\n```cpp\n{text.rstrip()}\n```" for path, text in task.files.items())
    return [{"role": "system", "content": SYSTEM + (SYSTEM_RT if condition == "C1" else "")},
            {"role": "user", "content": f"Issue:\n\n{task.issue.strip()}\n\nFiles:\n\n{files}"}]


def find_file(reply: str, path: str) -> str | None:
    """The fenced block that follows the line naming path (or its file name) in the reply."""
    for name in (path, Path(path).name):
        m = re.search(re.escape(name) + r"[^\n]*\n+\s*```[\w+-]*\n(.*?)```", reply, re.S)
        if m:
            return m.group(1)
    return None


def make_diff(task: RepoTask, reply: str) -> tuple[list[str], str]:
    """(changed paths, a git patch with the new content of every file the reply gives)."""
    changed, parts = [], []
    for path, old in task.files.items():
        new = find_file(reply, path)
        if new is None or new.strip() == old.strip():
            continue
        new = new if new.endswith("\n") else new + "\n"
        body = "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                            f"a/{path}", f"b/{path}"))
        changed.append(path)
        parts.append(f"diff --git a/{path} b/{path}\n{body}")
    return changed, "".join(parts)


def ask(args: argparse.Namespace) -> None:
    tasks = [load_repo_task(args.benchmark / "tasks" / t) for t in args.tasks.split(",")]
    jobs = [(t, c, int(s)) for t in tasks for c in args.conditions.split(",") for s in args.seeds.split(",")
            if not (args.out / f"{t.id}/{c}/seed_{s}.json").exists()]
    if not jobs:
        return

    def one(job: tuple[RepoTask, str, int]) -> None:
        task, condition, seed = job
        reply, finish_reason, tokens = chat(args.server_url, args.model, build_messages(task, condition),
                                            request_seed(seed, f"{task.id}/{condition}"), MAX_TOKENS)
        changed, diff = make_diff(task, reply)
        answer = Answer(task=task.id, condition=condition, seed=seed, reply=reply, finish_reason=finish_reason,
                        completion_tokens=tokens, changed=changed, diff=diff)
        out = args.out / answer.path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(answer.model_dump_json(indent=1))
        print(f"{task.id} {condition} seed {seed}: changed {len(changed)} files, {tokens} tokens", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, jobs))


def score(args: argparse.Namespace) -> None:
    paths = sorted(args.out.glob("*/*/seed_*.json"))

    def one(path: Path) -> Answer:
        answer = Answer.model_validate_json(path.read_text())
        if answer.diff and answer.verdict is None:
            patch = path.with_suffix(".diff")
            patch.write_text(answer.diff)
            line = subprocess.run(["bash", "scripts/evaluate.sh", f"tasks/{answer.task}", str(patch.resolve())],
                                  cwd=args.benchmark, capture_output=True, text=True, check=True).stdout
            answer.verdict = RepoVerdict.model_validate_json(line.strip().splitlines()[-1])
            path.write_text(answer.model_dump_json(indent=1))
        return answer

    with ThreadPoolExecutor(args.jobs) as pool:
        answers = list(pool.map(one, paths))
    table: dict[tuple[str, str], list[Answer]] = defaultdict(list)
    for a in answers:
        table[(a.task, a.condition)].append(a)
    print("| Task | Cond. | Answers | Patch | Applied | Build | F | R | F and R |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (task, cond), rs in sorted(table.items()):
        v = [a.verdict for a in rs if a.verdict]
        print(f"| {task} | {cond} | {len(rs)} | {sum(bool(a.diff) for a in rs)} | {sum(x.applied for x in v)} | "
              f"{sum(x.build for x in v)} | {sum(x.F for x in v)} | {sum(x.R for x in v)} | "
              f"{sum(x.F * x.R for x in v)} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_ask = sub.add_parser("ask")
    p_ask.add_argument("--model", required=True)
    p_ask.add_argument("--seeds", default="0,1,2")
    p_ask.add_argument("--conditions", default="C0,C1")
    p_ask.add_argument("--tasks", default=",".join(DESIGN_HALF))
    p_ask.add_argument("--server-url", default=os.environ.get("VLLM_SERVER_URL"))
    p_ask.add_argument("--workers", type=int, default=8, help="requests in flight. Each one holds a long prompt")
    p_score = sub.add_parser("score")
    p_score.add_argument("--jobs", type=int, default=3, help="patches built at once")
    for p in (p_ask, p_score):
        p.add_argument("--benchmark", type=Path, required=True, help="RT-SWE-Bench checkout")
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "ask" and not args.server_url:
        parser.error("set VLLM_SERVER_URL or pass --server-url")
    {"ask": ask, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
