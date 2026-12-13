"""Real-code eval with the files given: the prompt (the issue and the current content of the files the
reference touches), the answer (whole new files, or SEARCH/REPLACE edits to them, turned into a patch) and the verdict
of the task's scorer. Asking runs in Halo's image (repo_files_ask, it needs the openai package), scoring on the host
(repo_files_score, it starts the scorer's Docker containers)."""

import difflib
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from competition.rtsafe.eval.repo_tasks import RepoTask, file_patch

# Whole files of real controllers run to about 7,000 tokens each. Edits name only the lines that change.
MAX_TOKENS = 16384
EDIT_MAX_TOKENS = 8192

AnswerFormat = Literal["files", "edits", "drawn"]  # drawn: one of answer_formats.py, by task and seed

# {repo} is the task's repository. For RT-SWE-Bench's tasks it is ros2_controllers, as in its own prompts.
SYSTEM = """You are a software engineer working on the {repo} repository (ROS 2 Jazzy, C++). You get an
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

# The edit form of the RT-SWE-Bench agent's edit action (an exact old text that occurs once, and its replacement), in
# one reply, so that an answer holds only the lines that change.
EDIT_FORM = """For each edit, write the file's path on a line
of its own, then one fenced block in this form:

```cpp
<<<<<<< SEARCH
the exact lines of the current file that change, with a few unchanged lines around them
=======
the lines that replace them
>>>>>>> REPLACE
```"""
EDITS_SYSTEM = f"""You are a software engineer working on the {{repo}} repository (C++). You get an issue and the
current content of the files a fix needs. Fix the issue. Keep changes minimal and keep the existing behavior and public
API unless the issue says otherwise. Reply with edits, not whole files. {EDIT_FORM}

The SEARCH lines must match the current file exactly, including indentation, and occur in it only once. Edits apply
in order, each to the file as the edits before it left it."""
SEARCH, DIVIDER, REPLACE = "<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE"
FILE_NAME = re.compile(r"[\w./+-]+\.(?:h|hh|hpp|hxx|ipp|inl|tpp|c|cc|cpp|cxx)\b")


class RepoVerdict(BaseModel):
    """One line of RT-SWE-Bench's evaluate.sh, or of competition/rtsafe/realcode's, which also reports R+."""

    applied: int
    build: int
    F: int
    R: int
    Rplus: int | None = None  # None from RT-SWE-Bench's scorer, which has no R+
    tests: str
    logs: str

    @property
    def solved(self) -> bool:
        """The tests pass and the real-time loops are clean."""
        return self.F == 1 and (self.R if self.Rplus is None else self.Rplus) == 1


class Edit(BaseModel):
    path: str
    search: str
    replace: str


class Answer(BaseModel):
    task: str
    condition: str
    seed: int
    reply: str
    reasoning: str = ""  # what the model thought before the reply, if it was asked to think
    finish_reason: str
    completion_tokens: int
    changed: list[str]
    diff: str
    format: AnswerFormat = "files"
    edit_errors: list[str] = []  # why the edits of an answer in the edit format did not apply, then diff is empty
    skipped_paths: list[str] = []  # files an answer changes that the prompt did not give, so they stay unchanged
    verdict: RepoVerdict | None = None

    @property
    def path(self) -> str:
        return f"{self.task}/{self.condition}/seed_{self.seed}.json"


def build_messages(task: RepoTask, condition: str, fmt: AnswerFormat = "files") -> list[dict[str, str]]:
    files = "\n\n".join(f"{path}\n```cpp\n{text.rstrip()}\n```" for path, text in task.files.items())
    system = (SYSTEM if fmt == "files" else EDITS_SYSTEM).format(repo=task.repo)
    return [{"role": "system", "content": system + (SYSTEM_RT if condition == "C1" else "")},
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
        changed.append(path)
        parts.append(file_patch(path, old, new if new.endswith("\n") else new + "\n"))
    return changed, "".join(parts)


def parse_edits(reply: str) -> list[Edit]:
    """The SEARCH/REPLACE blocks of a reply. Each belongs to the last file name written before it outside a block."""
    edits: list[Edit] = []
    path, part = "", ""
    search: list[str] = []
    replace: list[str] = []
    for line in reply.splitlines():
        mark = line.strip()
        if not part:
            if mark == SEARCH:
                part, search, replace = "search", [], []
            elif names := FILE_NAME.findall(mark):
                path = names[-1]
        elif part == "search" and mark == DIVIDER:
            part = "replace"
        elif part == "replace" and mark == REPLACE:
            edits.append(Edit(path=path, search="".join(f"{x}\n" for x in search),
                              replace="".join(f"{x}\n" for x in replace)))
            part = ""
        else:
            (search if part == "search" else replace).append(line)
    return edits


def resolve_path(path: str, files: dict[str, str]) -> str | None:
    """The one file of the task that path names: the same path, a path that ends in it, or the same file name. An
    edit written without a file name belongs to the task's only file, if it has one."""
    if path in files:
        return path
    if not path:
        return next(iter(files)) if len(files) == 1 else None
    hits = [p for p in files if p.endswith(f"/{path}") or Path(p).name == Path(path).name]
    return hits[0] if len(hits) == 1 else None


def edited_file(edit: Edit, files: dict[str, str]) -> str | None:
    """The file that an edit is for. If its path names none of them, because the reply mentions another file last, it is
    the one file that holds the SEARCH text once."""
    holders = [p for p, text in files.items() if edit.search and text.count(edit.search) == 1]
    return resolve_path(edit.path, files) or (holders[0] if len(holders) == 1 else None)


def apply_edits(files: dict[str, str], edits: list[Edit]) -> tuple[dict[str, str], list[str], list[str]]:
    """(the files after the edits, applied in order, an error for each edit whose SEARCH text does not occur exactly
    once, the paths of edits to files that the prompt did not give). Those edits are skipped, as a whole-file answer's
    other files are. A reply without edits to the given files is an error too."""
    new, errors, skipped = dict(files), [], []
    for k, e in enumerate(edits, start=1):
        path = edited_file(e, new)
        if path is None:
            skipped.append(e.path)
            continue
        count = new[path].count(e.search) if e.search else 0
        if count != 1:
            errors.append(f"edit {k}: the SEARCH text occurs {count} times in {path}")
            continue
        new[path] = new[path].replace(e.search, e.replace, 1)
    if len(skipped) == len(edits):
        errors.append("no edits to the given files")
    return new, errors, skipped


def files_diff(task: RepoTask, new: dict[str, str]) -> tuple[list[str], str]:
    """(changed paths, a git patch from the task's files to new)."""
    changed = [p for p in task.files if new[p] != task.files[p]]
    return changed, "".join(file_patch(p, task.files[p], new[p]) for p in changed)


def answer_diff(task: RepoTask, reply: str, fmt: AnswerFormat) -> tuple[list[str], str, list[str], list[str]]:
    """(changed paths, a git patch, the edit errors, the skipped paths). The edits to the given files apply all or
    nothing: one error gives no patch."""
    if fmt == "files":
        return *make_diff(task, reply), [], []
    new, errors, skipped = apply_edits(task.files, parse_edits(reply))
    return (*files_diff(task, task.files if errors else new), errors, skipped)


def diff_edits(old: dict[str, str], new: dict[str, str], context: int = 3) -> list[Edit]:
    """Edits that turn old into new: one per group of changed lines, with context unchanged lines around it, widened
    until its SEARCH text occurs once in the file. Raises if the edits do not reproduce new exactly."""
    edits = []
    for path, text in old.items():
        a, b = text.splitlines(keepends=True), new[path].splitlines(keepends=True)
        for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(context):
            i1, i2, j1, j2 = group[0][1], group[-1][2], group[0][3], group[-1][4]
            while text.count("".join(a[i1:i2])) != 1:
                start, end = int(i1 > 0 and j1 > 0), int(i2 < len(a) and j2 < len(b))
                if not start + end:
                    break
                i1, j1, i2, j2 = i1 - start, j1 - start, i2 + end, j2 + end
            edits.append(Edit(path=path, search="".join(a[i1:i2]), replace="".join(b[j1:j2])))
    result, errors, _ = apply_edits(old, edits)
    if errors or result != new:
        raise ValueError(f"the edits do not reproduce the new files: {errors or 'different content'}")
    return edits


def format_edits(edits: list[Edit]) -> str:
    """Edits written as EDITS_SYSTEM asks for them."""
    return "\n\n".join(f"{e.path}\n```cpp\n{SEARCH}\n{e.search}{DIVIDER}\n{e.replace}{REPLACE}\n```" for e in edits)
