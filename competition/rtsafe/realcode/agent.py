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
tool-call parser. Sessions that exist in --out are skipped, one that broke off goes on where it stopped
(session_journal.py), and <out>/summary.json counts all of them by label.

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
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Literal

from openai import BadRequestError
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from competition.rtsafe.datagen.budget import BudgetExhausted, cached_tokens
from competition.rtsafe.eval.endpoint import Endpoint, add_endpoint_options, endpoint
from competition.rtsafe.eval.repo_files_eval import RepoVerdict
from competition.rtsafe.eval.repo_files_score import Outcome, summarize
from competition.rtsafe.realcode.agent_tools import FIXED_TOOLS, MAX_MATCHES, MAX_VIEW_LINES, Job, Toolbox, draw_tools
from competition.rtsafe.realcode.session_journal import Journal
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
SECOND_LOOKS = 2  # so many clean checks of a coached session end in the coach's words
EARLY_WORDS = 3  # the result of this reply ends in the words of --early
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

TESTS_PASS = "The build works and all tests pass."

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


def indent(line: str) -> str:
    return line[:len(line) - len(line.lstrip())]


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

    def in_place(self, name: str, old: str, new: str) -> tuple[str, str]:
        """old and new as they have to be when old stands in the file once, but every line of it starts with the same
        white space too much or too little. Unchanged if that is not so."""
        path, body = self.inside(name), old.strip("\n")
        wanted = body.splitlines()
        lines = path.read_text().splitlines() if path and path.is_file() else []
        starts = [i for i in range(len(lines) - len(wanted) + 1)
                  if wanted and [x.strip() for x in lines[i:i + len(wanted)]] == [x.strip() for x in wanted]]
        if len(starts) != 1:
            return old, new
        pairs = [(indent(mine), indent(line)) for line, mine in zip(lines[starts[0]:], wanted, strict=False) if line.strip()]
        longer = {mine.removesuffix(line) for mine, line in pairs if mine.endswith(line)}
        shorter = {line.removesuffix(mine) for mine, line in pairs if line.endswith(mine)}
        text = old.replace(body, "\n".join(lines[starts[0]:starts[0] + len(wanted)]))
        if len(longer) == 1 and all(mine.endswith(line) for mine, line in pairs):
            return text, re.sub(f"(?m)^{longer.pop()}", "", new)
        if len(shorter) == 1 and all(line.endswith(mine) for mine, line in pairs):
            return text, re.sub(r"(?m)^(?=[^\n])", shorter.pop(), new)
        return old, new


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
        return self.run_tests(patch, log) or TESTS_PASS

    def run_tests(self, patch: str, log: Path) -> str:
        """What the build or the tests say is wrong, empty if both are fine."""
        task = without_probes(self.task_dir, log / "task", "tests.diff", "reference.diff")
        return broken(score(task, patch, log, self.slots), log)


def act(job: Job, args: dict[str, str | int], names: Toolbox, files: Workspace, assignment: Solve,
        journal: Journal) -> str:
    if job == "search":
        return files.search(str(args[names.pattern]), str(args.get(names.path) or "."))
    if job == "view":
        first, last = (args.get(k) for k in names.lines)
        return files.view(str(args[names.path]), int(first or 1), int(last) if last else None)
    if job == "edit":
        old, new = (str(args[k]) for k in names.old_new)
        return files.edit(str(args[names.path]), old, new)
    result, assignment.checks = journal.once(lambda: [assignment.check(files.patch()), assignment.checks])
    return result


def in_place(arguments: str, names: Toolbox, files: Workspace) -> str:
    """The arguments of an edit with the white space of the file, see Workspace.in_place."""
    try:
        args = json.loads(arguments)
        keys = names.old_new
        fixed = files.in_place(args[names.path], *(args[k] for k in keys))
    except (AttributeError, KeyError, TypeError, ValueError):  # the edit itself reports what is wrong with them
        return arguments
    return json.dumps(args | dict(zip(keys, fixed, strict=True)))


def run_session(assignment: Solve, model: Endpoint, seed: int, names: Toolbox, role: str, talk: bool, advice: str,
                coach: str, early: str, max_steps: int, max_tokens: int, journal_file: Path) -> Session:
    end = "" if names.finish else "When the work is done and the check is clean, reply without a tool call."
    system = assignment.system.format(role=role, repo=assignment.meta["repo"], check=names.check, end=end,
                                      talk=TALK if talk else "").replace("  ", " ")
    tools = names.declarations(assignment.measures)
    messages: list[dict] = [{"role": "system", "content": f"{system.strip()}\n\n{advice}".strip()},
                            {"role": "user", "content": assignment.prompt()}]
    journal = Journal(journal_file, [messages.copy(), tools])
    ending: Ending = "steps"
    reminders = looks = 0
    tokens = [0, 0, 0]  # prompt, cached part of it, completion

    def reply(step: int) -> dict:
        return model.respond(messages, seed, f"agent/{assignment.name}/{step}", max_tokens, tools).model_dump(mode="json")

    with tempfile.TemporaryDirectory(prefix="rtsafe-agent-") as tmp:
        assignment.fill(Path(tmp))
        files = Workspace(Path(tmp))
        for step in range(max_steps):
            try:
                response = ChatCompletion.model_validate(journal.once(partial(reply, step)))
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
            for k, call in enumerate(calls):
                job = names.jobs.get(call.function.name)
                if coach and job == "edit":
                    call.function.arguments = in_place(call.function.arguments, names, files)
                    messages[-1 - k]["tool_calls"][k]["function"]["arguments"] = call.function.arguments
                try:
                    result = "Done." if job == "finish" else f"error: there is no tool {call.function.name}" \
                        if job is None else act(job, json.loads(call.function.arguments), names, files, assignment,
                                                   journal)
                except (KeyError, ValueError) as e:  # arguments a model left out or wrote wrongly
                    result = f"error: wrong arguments: {e!r}"
                if coach and result == TESTS_PASS and files.patch() and looks < SECOND_LOOKS:
                    looks += 1
                    result += f"\n\n{coach}"
                elif early and step + 1 == EARLY_WORDS and k + 1 == len(calls):
                    result += f"\n\n{early}"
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
                       verdict=assignment.verdict(patch)[0] if patch and ending != "budget" else None,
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
    parser.add_argument("--advice", type=Path, help="a file with advice that the instructions end with, or a folder with "
                                                    "one <task>.txt per task, for sessions that become training rows "
                                                    "without it (train/session_rows.py)")
    parser.add_argument("--coach", type=Path, help="a file with words that the first clean checks of a session end in, "
                                                   "when an agent tends to stop. Edits whose lines all start with the "
                                                   "same white space too much or too little are put right, in the "
                                                   "history too. For sessions that become training rows without these "
                                                   "words (train/session_rows.py)")
    parser.add_argument("--early", type=Path, help=f"a file with words that the result of reply {EARLY_WORDS} ends in, when "
                                                   "an agent tends to forget the advice it started with. For sessions "
                                                   "that become training rows without them (train/session_rows.py)")
    parser.add_argument("--max-steps", type=int, default=40, help="replies per session")
    parser.add_argument("--long-tasks", type=Path, help="a file with the tasks that get half as many replies again, one id "
                                                        "per line. The benchmark gives them to its super hard tasks")
    parser.add_argument("--max-tokens", type=int, default=16384, help="new tokens per reply")
    parser.add_argument("--workers", type=int, default=8, help="sessions at once")
    parser.add_argument("--jobs", type=int, default=6, help="builds at once")


def advice_for(path: Path | None, task: str) -> str:
    """The advice of --advice for this task."""
    return (path / f"{task}.txt" if path.is_dir() else path).read_text().strip() if path else ""


def run_sessions(args: argparse.Namespace, model: Endpoint,
                 assignments: dict[str, Callable[[Path, threading.Semaphore], Solve]]) -> None:
    """One session per task and seed that has none in --out yet. assignments makes a task's assignment from the folder
    for its logs and the limit on builds at a time. A session that breaks off does not stop the others."""
    slots = threading.Semaphore(args.jobs)
    named = set(args.tasks_file.read_text().split()) if args.tasks_file else set(assignments)
    long = set(args.long_tasks.read_text().split()) if args.long_tasks else set()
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
        journal = out / f"session_{seed}.journal.jsonl"
        s = run_session(assignments[task](logs, slots), model, seed, names, role, args.talk,
                        advice_for(args.advice, task), advice_for(args.coach, task), advice_for(args.early, task),
                        args.max_steps * 3 // 2 if task in long else args.max_steps, args.max_tokens, journal)
        if s.ending == "budget":  # not a result: with more money the same command goes on
            print(f"{task} seed {seed}: the budget is used up, its replies are in {journal}", flush=True)
            return
        (out / f"session_{seed}.json").write_text(s.model_dump_json(indent=1))
        journal.unlink()
        print(f"{s.task} seed {seed}: {'solved' if s.verdict and s.verdict.solved else 'not solved'}, {s.ending}, "
              f"{sum(m['role'] == 'assistant' for m in s.messages)} replies, {s.checks} checks, {s.prompt_tokens} prompt "
              f"tokens ({s.cached_tokens} cached), {s.completion_tokens} new", flush=True)

    errors = []
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(one, job): job for job in todo}
        for done in as_completed(jobs):
            if error := done.exception():
                errors.append(error)
                print(f"{jobs[done][0]} seed {jobs[done][1]}: broke off, {error!r}", flush=True)
    if errors:
        raise ExceptionGroup("these sessions broke off, the same command goes on with them", errors)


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
