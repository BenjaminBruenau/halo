"""A coding agent on the real-code tasks: the model searches, reads and edits the repository with native tool calls. The
task's own scorer judges the result: it builds the repository in a sandbox without a network, runs the tests and
measures the real-time loops. The model's code runs nowhere else: the agent edits a plain copy of the sources.

Its check tool has two forms. --check tests is the one to measure with, because it is how an engineer works: it builds
the repository and runs the tests that are in it, so nobody tells the model about hidden tests or about an allocation.
--check all is the scorer itself, for sessions that should become training rows or that compare teachers.

    python -m competition.rtsafe.realcode.agent --benchmark <folder with tasks/<id>/> --out <dir> \\
        --model <served name> --check tests|all [--match <regex of task ids>] [--seeds 0,1] \\
        [--tools drawn|per-task|fixed]

It runs on a host with Docker in a Python environment with the openai package, where every check starts a container of
the task's image, or inside Halo's image after scripts/prepare_workspaces.sh. endpoint.py names the options for a paid
endpoint. A local vLLM server needs --enable-auto-tool-choice and Gemma 4's
tool-call parser. Sessions that exist in --out are skipped, and <out>/summary.json counts all of them by label.

--tools drawn gives every session its own tool and argument names, so sessions used for training do not teach one
harness. --tools per-task draws them once for all seeds of a task, for sessions that are compared with each other
(train/session_groups.py). --tools fixed is for measuring: its names are never drawn.
"""

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Literal

from openai import BadRequestError
from pydantic import BaseModel

from competition.rtsafe.datagen.budget import BudgetExhausted, cached_tokens
from competition.rtsafe.eval.endpoint import Endpoint, add_endpoint_options, endpoint
from competition.rtsafe.eval.repo_files_eval import RepoVerdict
from competition.rtsafe.eval.repo_files_score import Outcome, summarize
from competition.rtsafe.realcode.agent_tools import FIXED_TOOLS, MAX_MATCHES, MAX_VIEW_LINES, Job, Toolbox, draw_tools
from competition.rtsafe.realcode.task_score import (
    IN_IMAGE,
    WORKSPACES,
    broken,
    feedback,
    score,
    without_probes,
)

SEARCH = Path(__file__).with_name("agent_search.py")
SEARCH_SECONDS = 30
MAX_VIEW_CHARS = 14_000
MAX_RESULT_CHARS = 16_000  # longer results lose their middle
MAX_REMINDERS = 2
REMINDER = "Your reply had no tool call. Go on with the tools. {end}"
SYSTEM = """{role} The repository is {repo} (C++). Solve the user's task by changing its code with the tools. {check}
builds the repository, runs its tests and measures the code that runs in real-time loops: it counts heap allocations,
locks, waits and output there. Find the cause before you change anything. {talk} Keep the change small, keep the public
API and do not edit the tests. {end}"""
SYSTEM_TESTS = """{role} The repository is {repo} (C++). Solve the user's task by changing its code with the tools. {check}
builds the repository and runs its tests. Find the cause before you change anything. {talk} Keep the change small, keep
the public API and do not edit the tests. {end}"""
TALK = "Write one or two short sentences before each tool call: what you found and what you do next."
ROLES = (
    "You are a C++ engineer who works on real-time code.",
    "You are a coding agent in a sandbox.",
    "You help a team with a C++ library.",
    "You maintain a C++ code base.",
)

Ending = Literal["finished", "steps", "cut", "context", "budget"]


class Session(BaseModel):
    task: str
    model: str
    seed: int
    tools: str  # the tool declarations as JSON text
    jobs: dict[str, Job]  # what each tool name does
    messages: list[dict]
    ending: Ending
    patch: str
    checks: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    verdict: RepoVerdict | None  # None for a session that changed nothing


def clipped(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    half = MAX_RESULT_CHARS // 2
    return f"{text[:half]}\n... ({len(text) - MAX_RESULT_CHARS} characters left out) ...\n{text[-half:]}"


class Workspace:
    """A copy of the task's files in their start state. It is its own git repository, so it holds neither the upstream
    history nor the change that made the start state."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self._git("init", "--quiet")
        self._git("add", "--all", "--force")
        self._git("-c", "user.name=agent", "-c", "user.email=agent@localhost", "commit", "--quiet", "-m", "start")

    def _git(self, *args: str) -> str:
        return subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=self.root, check=True,
                              capture_output=True, text=True).stdout

    def patch(self) -> str:
        return self._git("diff", "--no-ext-diff", "HEAD")

    def inside(self, name: str) -> Path | None:
        """The file or folder name stands for, None if it leaves the repository."""
        path = (self.root / name.strip().lstrip("/")).resolve()
        allowed = path.is_relative_to(self.root) and ".git" not in path.relative_to(self.root).parts
        return path if allowed and path.exists() else None

    def search(self, pattern: str, where: str) -> str:
        try:
            re.compile(pattern)
        except re.error as e:
            return f"error: the expression is not valid: {e}"
        start = self.inside(where)
        if start is None:
            return f"error: {where} does not exist in the repository"
        try:
            hits = subprocess.run([sys.executable, str(SEARCH), str(self.root), str(start), pattern], check=True,
                                  capture_output=True, encoding="utf-8", timeout=SEARCH_SECONDS).stdout.splitlines()
        except subprocess.TimeoutExpired:
            return f"error: the search took longer than {SEARCH_SECONDS} seconds, use a simpler expression"
        more = f"\n... and {len(hits) - MAX_MATCHES} more matches" if len(hits) > MAX_MATCHES else ""
        return "\n".join(hits[:MAX_MATCHES]) + more if hits else "no matches"

    def view(self, name: str, first: int, last: int | None) -> str:
        path = self.inside(name)
        if path is None:
            return f"error: {name} does not exist in the repository"
        if path.is_dir():
            return "\n".join(sorted(f"{p.name}/" if p.is_dir() else p.name for p in path.iterdir() if p.name != ".git"))
        lines = path.read_text(errors="replace").splitlines()
        shown, size, first = [], 0, max(1, first)
        for n in range(first, min(len(lines), last or len(lines), first + MAX_VIEW_LINES - 1) + 1):
            line = f"{n}\t{lines[n - 1]}"
            size += len(line) + 1
            if size > MAX_VIEW_CHARS:
                break
            shown.append(line)
        return f"{name}, lines {first} to {first + len(shown) - 1} of {len(lines)}\n" + "\n".join(shown)

    def edit(self, name: str, old: str, new: str) -> str:
        path = self.inside(name)
        if path is None or not path.is_file():
            return f"error: {name} is not a file in the repository"
        text = path.read_text()
        count = text.count(old) if old else 0
        if count != 1:
            return f"error: the text to replace occurs {count} times in {name}, it must occur once"
        path.write_text(text.replace(old, new))
        return f"changed {name}"


class Solve:
    """The assignment to solve a task. An assignment says what the agent is told and what its check does."""

    system = SYSTEM
    measures = True  # its check measures the real-time loops

    def __init__(self, task_dir: Path, logs: Path, slots: threading.Semaphore):
        self.task_dir, self.logs, self.slots = task_dir, logs, slots
        self.meta = self.load()
        self.name = self.meta["id"]
        self.verdicts: dict[str, tuple[RepoVerdict, Path]] = {}  # each distinct patch is scored once
        self.checks = 0  # of changed code

    def load(self) -> dict:
        return json.loads((self.task_dir / "task.json").read_text())

    def fill(self, root: Path) -> None:
        """Put the task's files into root, in their start state."""
        if IN_IMAGE:
            family = Path(self.meta.get("target", ".")).name or "ros"  # as in evaluate_in_image.sh
            tar = ["tar", "-C", str(WORKSPACES / family / "src" / self.meta["repo"])]
        else:
            tar = ["docker", "run", "--rm", "--network", "none", "--entrypoint", "tar", self.meta["image"], "-C",
                   f"/ws/src/{self.meta['repo']}"]
        sources = subprocess.Popen([*tar, "--exclude=.git", "-cf", "-", "."], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-C", str(root), "-xf", "-"], stdin=sources.stdout, check=True)
        if sources.wait() != 0:
            raise RuntimeError(f"could not read the sources of {self.meta['repo']}")
        if "base_patch" in self.meta:
            subprocess.run(["git", "apply", "--whitespace=nowarn", str(self.task_dir / self.meta["base_patch"])],
                           cwd=root, check=True)

    def prompt(self) -> str:
        return (self.task_dir / self.meta["issue"]).read_text().strip()

    def verdict(self, patch: str) -> tuple[RepoVerdict, Path]:
        if patch not in self.verdicts:
            log = self.logs / f"check_{len(self.verdicts)}"
            self.verdicts[patch] = self.run(patch, log), log
        return self.verdicts[patch]

    def run(self, patch: str, log: Path) -> RepoVerdict:
        return score(self.task_dir, patch, log, self.slots)

    def check(self, patch: str) -> str:
        self.checks += bool(patch)
        return feedback(*self.verdict(patch))

    def whole(self, patch: str) -> str:
        """The patch to keep: what the session changed, unless it started from somebody else's changes."""
        return patch


class SolveWithTests(Solve):
    """The same assignment for an agent whose check knows only the tests that are in the repository."""

    system = SYSTEM_TESTS
    measures = False

    def check(self, patch: str) -> str:
        self.checks += bool(patch)
        log = self.logs / f"tests_{self.checks}"
        shutil.rmtree(log, ignore_errors=True)
        return self.run_tests(patch, log) or "The build works and all tests pass."

    def run_tests(self, patch: str, log: Path) -> str:
        """What the build or the tests say is wrong, empty if both are fine."""
        task = without_probes(self.task_dir, log / "task", "tests.diff", "reference.diff")
        return broken(score(task, patch, log, self.slots), log)


def act(job: Job, args: dict[str, str | int], names: Toolbox, files: Workspace, assignment: Solve) -> str:
    if job == "search":
        return files.search(str(args[names.pattern]), str(args.get(names.path) or "."))
    if job == "view":
        first, last = (args.get(k) for k in names.lines)
        return files.view(str(args[names.path]), int(first or 1), int(last) if last else None)
    if job == "edit":
        old, new = (str(args[k]) for k in names.old_new)
        return files.edit(str(args[names.path]), old, new)
    return assignment.check(files.patch())


def run_session(assignment: Solve, model: Endpoint, seed: int, names: Toolbox, role: str, talk: bool, advice: str,
                max_steps: int, max_tokens: int) -> Session:
    end = "" if names.finish else "When the work is done and the check is clean, reply without a tool call."
    system = assignment.system.format(role=role, repo=assignment.meta["repo"], check=names.check, end=end,
                                      talk=TALK if talk else "").replace("  ", " ")
    tools = names.declarations(assignment.measures)
    messages: list[dict] = [{"role": "system", "content": f"{system.strip()}\n\n{advice}".strip()},
                            {"role": "user", "content": assignment.prompt()}]
    ending: Ending = "steps"
    reminders = 0
    tokens = [0, 0, 0]  # prompt, cached part of it, completion
    with tempfile.TemporaryDirectory(prefix="rtsafe-agent-") as tmp:
        assignment.fill(Path(tmp))
        files = Workspace(Path(tmp))
        for step in range(max_steps):
            try:
                response = model.respond(messages, seed, f"agent/{assignment.name}/{step}", max_tokens, tools)
            except BudgetExhausted:
                ending = "budget"
                break
            except BadRequestError as e:
                if "context" not in str(e).lower():
                    raise
                ending = "context"
                break
            tokens = [a + b for a, b in zip(tokens, (response.usage.prompt_tokens, cached_tokens(response.usage),
                                                     response.usage.completion_tokens), strict=True)]
            choice = response.choices[0]
            # The reasoning goes back with the reply, under the field the server used: models that think between tool
            # calls expect to see it.
            messages.append({"content": "", **choice.message.model_dump(exclude_none=True)})
            if choice.finish_reason == "length":
                ending = "cut"
                break
            calls = choice.message.tool_calls or []
            for call in calls:
                job = names.jobs.get(call.function.name)
                try:
                    result = "Done." if job == "finish" else f"error: there is no tool {call.function.name}" \
                        if job is None else act(job, json.loads(call.function.arguments), names, files, assignment)
                except (KeyError, ValueError) as e:  # arguments a model left out or wrote wrongly
                    result = f"error: wrong arguments: {e!r}"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": clipped(result)})
            if any(names.jobs.get(c.function.name) == "finish" for c in calls):
                ending = "finished"
                break
            if not calls:
                # A reply without a call ends the work only where no tool does that and something was changed.
                if reminders == MAX_REMINDERS or (names.finish is None and files.patch()):
                    ending = "finished"
                    break
                reminders += 1
                messages.append({"role": "user", "content": REMINDER.format(end=(
                    f"Call {names.finish} when the work is done." if names.finish else "Nothing is changed yet."))})
        patch = assignment.whole(files.patch())
        return Session(task=assignment.name, model=model.model, seed=seed, tools=json.dumps(tools),
                       jobs=names.jobs, messages=messages, ending=ending, patch=patch, checks=assignment.checks,
                       verdict=assignment.verdict(patch)[0] if patch else None,
                       prompt_tokens=tokens[0], cached_tokens=tokens[1], completion_tokens=tokens[2])


def add_session_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, required=True)
    add_endpoint_options(parser)
    parser.add_argument("--match", default="", help="only tasks whose id this regex finds")
    parser.add_argument("--tasks-file", type=Path, help="only the tasks this file names, one id per line")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--tools", choices=("drawn", "per-task", "fixed"), default="drawn")
    parser.add_argument("--role", action="append",
                        help=f"how the instructions begin, such as {ROLES[1]!r}, which says nothing about real-time "
                             "code. Give it several times to let each session draw one. --tools fixed takes the first")
    parser.add_argument("--talk", action="store_true",
                        help="ask for a sentence before each tool call, for sessions that become training rows. Not for "
                             "Gemma 4: its template puts such text behind the call")
    parser.add_argument("--advice", type=Path, help="a file with advice that the instructions end with, for sessions "
                                                    "that become training rows without it (train/session_rows.py)")
    parser.add_argument("--max-steps", type=int, default=40, help="replies per session")
    parser.add_argument("--max-tokens", type=int, default=16384, help="new tokens per reply")
    parser.add_argument("--workers", type=int, default=8, help="sessions at once")
    parser.add_argument("--jobs", type=int, default=6, help="builds at once")


def run_sessions(args: argparse.Namespace, model: Endpoint,
                 assignments: dict[str, Callable[[Path, threading.Semaphore], Solve]]) -> None:
    """One session per task and seed that has none in --out yet. assignments makes a task's assignment from the folder
    for its logs and the limit on builds at a time."""
    slots = threading.Semaphore(args.jobs)
    advice = args.advice.read_text().strip() if args.advice else ""
    named = set(args.tasks_file.read_text().split()) if args.tasks_file else set(assignments)
    todo = [(task, int(s)) for s in args.seeds.split(",") for task in assignments
            if task in named and re.search(args.match, task) and not (args.out / task / f"session_{s}.json").exists()]

    def one(job: tuple[str, int]) -> None:
        task, seed = job
        out = args.out / task
        logs = (out / f"session_{seed}.logs").resolve()
        shutil.rmtree(logs, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        rng = random.Random(task if args.tools == "per-task" else f"{task}/{seed}")
        names = FIXED_TOOLS if args.tools == "fixed" else draw_tools(rng)
        roles = args.role or ROLES
        role = roles[0] if args.tools == "fixed" else rng.choice(roles)
        s = run_session(assignments[task](logs, slots), model, seed, names, role, args.talk, advice,
                        args.max_steps, args.max_tokens)
        (out / f"session_{seed}.json").write_text(s.model_dump_json(indent=1))
        print(f"{s.task} seed {seed}: {'solved' if s.verdict and s.verdict.solved else 'not solved'}, {s.ending}, "
              f"{sum(m['role'] == 'assistant' for m in s.messages)} replies, {s.checks} checks, {s.prompt_tokens} prompt "
              f"tokens ({s.cached_tokens} cached), {s.completion_tokens} new", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, todo))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, required=True, help="a folder with tasks/<id>/")
    parser.add_argument("--check", choices=("tests", "all"), required=True,
                        help="what the agent's check runs: the repository's own tests, or the task's whole scorer")
    add_session_options(parser)
    args = parser.parse_args()
    folders = sorted((args.benchmark.resolve() / "tasks").iterdir())
    assignment = SolveWithTests if args.check == "tests" else Solve
    run_sessions(args, endpoint(parser, args), {f.name: partial(assignment, f) for f in folders})
    sessions = [Session.model_validate_json(p.read_text()) for p in sorted(args.out.glob("*/session_*.json"))]
    summarize([Outcome(s.task, s.patch, s.verdict) for s in sessions], args.benchmark, args.out)


if __name__ == "__main__":
    main()
