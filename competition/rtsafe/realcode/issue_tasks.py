"""Real-code tasks from a mined repository's history. A change is a pull request on the main line (a squash commit, or a
merge commit against its first parent, so all its commits count as one) or a run of direct commits by one author within
a day that share a source file. A candidate is a change whose source hunks reach a function that runs in every cycle of
a real-time loop (found from coverage.sh's runs as partial_tasks.py finds them) and that a passing test runs. The task
takes the change's source part out of the mined version (base.diff) and keeps the tests as they are there: they include
the tests added with or after the change, and the model never sees them, since it gets only the changed source files.
The change's source part is the reference (reference.diff).

What the validation finds decides the kind (validate.sh, kind "history"): with the change taken out, a test fails
(bugfix, or feature when the change's title says so), the tests pass and a probe sees an allocation (remediate), or only
a lock, wait, sleep or I/O (harden). The reference must pass F, R and R+.

From the repository root, on the host (git, Docker, and the GitHub CLI for read-only calls):
    python3 -m competition.rtsafe.realcode.issue_tasks mine --target <target folder> --coverage <coverage.jsonl> \
        --census <census.log> --clones <dir> --out <dir>
    bash competition/rtsafe/realcode/validate.sh <log dir> <dir>/tasks/*
    python3 -m competition.rtsafe.realcode.issue_tasks finish --logs <log dir> <dir>/tasks/*
--clones holds a full clone of each of the target's repositories, one folder per repository name. mine writes
<dir>/tasks/<id>/ and <dir>/candidates.jsonl (every change considered, with the reason it was left out). finish writes
the kind into task.json and the issue.md of every valid task. A bugfix or feature needs a linked issue or a report
from issue_writer.py (written from what the start state shows): the change's own text comes from the fixer, so without
either finish marks the task dropped in task.json.
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from competition.rtsafe.realcode.partial_tasks import (
    HELD_OUT_REPOS,
    HERE,
    Candidate,
    Run,
    candidates,
    census_reports,
    has_dependents,
    probe_commands,
)

# The scorer drops a model's edits to these paths (scripts/evaluate.sh), so a task's tests stay as they are.
TEST_PATH = re.compile(r"(^|/)tests?/")
BUILD_FILES = ("CMakeLists.txt", "package.xml")
CODE_SUFFIXES = (".cpp", ".cc", ".cxx", ".hpp", ".h", ".hh", ".hxx")
HEADER_SUFFIXES = (".hpp", ".h", ".hh", ".hxx")
PR_NUMBER = re.compile(r"\(#(\d+)\)\s*$|^Merge pull request #(\d+)")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", re.M)
FEATURE = re.compile(r"\b(add(s|ed)?|support|implement|allow|enable|introduce|feature|option|new)\b", re.I)
BUGFIX = re.compile(r"\b(fix(es|ed)?|bug|bugfix|crash|segfault|wrong|incorrect|broken|regression)\b", re.I)
LINKED_ISSUE = re.compile(r"\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s+([\w.-]+/[\w.-]+)?#(\d+)", re.I)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
DIFF_BLOCK = re.compile(r"```diff\n.*?```", re.S)
GROUP_SECONDS = 24 * 3600
REALTIME_RULE = "On its normal path it must not allocate or free heap memory, lock a mutex, wait, sleep or do I/O, logging included."


class Commit(BaseModel):
    sha: str
    parents: list[str]
    date: str
    author: str
    subject: str
    body: str


class Change(BaseModel):
    repo: str
    first: str  # oldest commit; the change is the diff from its first parent to last
    last: str
    pull_request: int | None
    merged_at: str
    subjects: list[str]  # newest first
    messages: list[str]
    commits: list[str]  # newest first
    id: str = ""
    files: dict[str, str] = {}  # path: "source", "test", "build" or "other"
    source_lines: int = 0
    functions: list[str] = []  # the real-time functions its source part reaches
    verdict: str = ""  # "task", or why the change was left out


def git(clone: Path, *args: str, index: str | None = None, stdin: str | None = None) -> str:
    env = {**os.environ, "GIT_INDEX_FILE": index} if index else None
    return subprocess.run(
        ["git", "-C", str(clone), *args], input=stdin, env=env, capture_output=True, text=True, check=True
    ).stdout


def gh(path: str) -> dict:
    return json.loads(subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True).stdout)


def file_class(path: str) -> str:
    if TEST_PATH.search(path):
        return "test"
    if Path(path).name in BUILD_FILES or path.endswith(".cmake"):
        return "build"
    if path.endswith(CODE_SUFFIXES):
        return "source"
    return "other"


def main_line(clone: Path, head: str, depth: int) -> list[Commit]:
    """The main line's commits up to head, newest first."""
    out = git(clone, "log", "--first-parent", f"-n{depth}", "--format=%H%x1f%P%x1f%cI%x1f%ae%x1f%s%x1f%b%x1e", head)
    return [
        Commit(sha=sha, parents=parents.split(), date=date, author=author, subject=subject, body=body.strip())
        for sha, parents, date, author, subject, body in (
            record.strip("\n").split("\x1f") for record in out.split("\x1e") if record.strip()
        )
    ]


def changes(repo: str, clone: Path, commits: list[Commit]) -> list[Change]:
    """Pull requests and merges stand alone. A direct commit joins the direct commits just after it when they have one
    author, lie within a day of it and share a source file with it."""
    found: list[Change] = []
    sources: dict[str, set[str]] = {}
    previous: Commit | None = None
    for c in commits:
        if not c.parents:  # a repository's first commit has nothing to take out
            break
        m = PR_NUMBER.search(c.subject)
        files = git(clone, "diff-tree", "--no-commit-id", "--name-only", "-r", "-m", "--first-parent", c.sha).split()
        sources[c.sha] = {f for f in files if file_class(f) == "source"}
        group = found[-1] if found else None
        joins = (
            m is None
            and len(c.parents) == 1
            and group is not None
            and previous is not None
            and group.pull_request is None
            and len(previous.parents) == 1
            and previous.author == c.author
            and (datetime.fromisoformat(previous.date) - datetime.fromisoformat(c.date)).total_seconds()
            <= GROUP_SECONDS
            and bool(sources[c.sha] & set().union(*(sources[s] for s in group.commits)))
        )
        message = f"{c.subject}\n\n{c.body}".strip()
        if joins:
            group.first = c.sha
            group.subjects.append(c.subject)
            group.messages.append(message)
            group.commits.append(c.sha)
        else:
            number = int(m.group(1) or m.group(2)) if m else None
            found.append(
                Change(
                    repo=repo,
                    first=c.sha,
                    last=c.sha,
                    pull_request=number,
                    merged_at=c.date,
                    subjects=[c.subject],
                    messages=[message],
                    commits=[c.sha],
                    id=f"{repo}.pr{number}" if m else f"{repo}.{c.sha[:8]}",
                )
            )
        previous = c
    return found


def reversed_tree(clone: Path, head: str, change: Change, sources: list[str]) -> str | None:
    """The tree of head with the change's source part taken out, or None if it does not come out cleanly."""
    patch = git(clone, "diff", "--no-renames", "--binary", f"{change.first}^1", change.last, "--", *sources)
    with tempfile.NamedTemporaryFile(prefix="index-") as index:
        git(clone, "read-tree", head, index=index.name)
        try:
            git(clone, "apply", "--cached", "--3way", "-R", index=index.name, stdin=patch)
        except subprocess.CalledProcessError:
            return None
        return git(clone, "write-tree", index=index.name).strip()


def touched_lines(clone: Path, head: str, tree: str, path: str) -> list[tuple[int, int]]:
    """The line ranges of path at head that the change touched (a pure insertion as the line it follows)."""
    ranges = []
    for start, count in HUNK.findall(git(clone, "diff", "-U0", head, tree, "--", path)):
        first = int(start)
        ranges.append((first, first + max(int(count or 1), 1) - 1))
    return ranges


def package_of(path: str, package_dirs: dict[str, str]) -> str | None:
    """The package whose folder holds path (the deepest match), from the folders coverage.sh saw."""
    matches = [d for d in package_dirs if d == "." or path.startswith(d.rstrip("/") + "/")]
    return package_dirs[max(matches, key=len)] if matches else None


def screen(
    clone: Path,
    head: str,
    change: Change,
    image: str,
    package_dirs: dict[str, str],
    realtime: dict[str, list[Candidate]],
    max_lines: int,
) -> tuple[str, str | None, list[Candidate]]:
    """Why the change cannot be a task ('' if it may be one), the reversed tree and the real-time functions its source
    part reaches."""
    status = git(clone, "diff", "--no-renames", "--name-status", f"{change.first}^1", change.last)
    entries = [line.split("\t", 1) for line in status.splitlines()]
    change.files = {path: file_class(path) for _, path in entries}
    sources = sorted(p for p, c in change.files.items() if c == "source")
    if not sources:
        return "no source change", None, []
    if any(s[0] in "AD" for s, p in entries if change.files[p] == "source"):
        return "adds or deletes a source file", None, []
    numstat = git(clone, "diff", "--no-renames", "--numstat", f"{change.first}^1", change.last, "--", *sources)
    change.source_lines = sum(int(a) + int(d) for a, d, _ in (line.split("\t") for line in numstat.splitlines()))
    if change.source_lines > max_lines:
        return "size", None, []
    if any(package_of(p, package_dirs) is None for p in sources):
        return "changes a package coverage did not build", None, []
    if any(p.endswith(HEADER_SUFFIXES) and has_dependents(image, package_of(p, package_dirs)) for p in sources):
        return "changes a header of a package that others depend on", None, []
    tree = reversed_tree(clone, head, change, sources)
    if tree is None:
        return "does not reverse on the mined version", None, []
    reached = {
        c.function.key: c
        for path in sources
        for first, last in touched_lines(clone, head, tree, path)
        for c in realtime.get(path, [])
        if first <= c.function.end_line and last >= c.function.start_line
    }
    if not reached:
        return "reaches no function of a real-time cycle", None, []
    if not any(c.tests for c in reached.values()):
        return "no passing test runs what it reaches", None, []
    return "", tree, list(reached.values())


def linked_issues(texts: list[str], owner: str, name: str) -> list[str]:
    """The numbers of this repository's issues that the texts say they fix, close or resolve."""
    return list(
        dict.fromkeys(
            number
            for text in texts
            for repo, number in LINKED_ISSUE.findall(text)
            if not repo or repo.lower() == f"{owner}/{name}".lower()
        )
    )


def description(change: Change, owner: str, name: str) -> tuple[str, str, str]:
    """The change's title, the text of the issues it fixes and its link. Only the linked issues reach the model: they
    were written before the fix, while the title, the pull request's description and the commit messages tell the fix.
    The text is empty for a change that links no issue."""
    if change.pull_request is None:
        numbers = linked_issues(change.messages, owner, name)
        title, url = change.subjects[-1], f"https://github.com/{owner}/{name}/commit/{change.last}"
    else:
        pr = gh(f"repos/{owner}/{name}/pulls/{change.pull_request}")
        numbers = linked_issues([pr["body"] or ""], owner, name)
        title, url = pr["title"], pr["html_url"]
    issues = [gh(f"repos/{owner}/{name}/issues/{n}") for n in numbers]
    return title, "\n\n".join(f"# {i['title']}\n\n{cleaned(i['body'])}" for i in issues), url


def cleaned(text: str | None) -> str:
    """A text without HTML comments (pull-request templates) and diff blocks (the change itself)."""
    return DIFF_BLOCK.sub("", HTML_COMMENT.sub("", text or "")).strip()


def write_task(
    out: Path,
    clone: Path,
    head: str,
    tree: str,
    change: Change,
    reached: list[Candidate],
    target: Path,
    image: str,
    package_dirs: dict[str, str],
    commands: dict[str, list[str]],
    title: str,
    text: str,
    url: str,
) -> None:
    sources = sorted(p for p, c in change.files.items() if c == "source")
    tests: dict[str, set[str]] = defaultdict(set)
    for c in reached:
        for t in c.tests:
            package, name = t.split("/", 1)
            tests[package].add(re.escape(name))
    rebuild = sorted({package_of(p, package_dirs) for p in sources})
    task = {
        "id": change.id,
        "track": 1,
        "kind": "history",
        "source": url,
        "merged_at": change.merged_at,
        "title": title,
        "image": image,
        "target": str(target.relative_to(HERE)),
        "repo": change.repo,
        "package": rebuild[0],
        "issue": "issue.md",
        "base_patch": "base.diff",
        "files": sources,
        "rebuild": rebuild,
        "tests": [[p, f"^({'|'.join(sorted(names))})$"] for p, names in sorted(tests.items())],
        "probes": [commands[p] for p in sorted({p for c in reached for p in c.probes})],
        "functions": change.functions,
        "source_lines": change.source_lines,
    }
    folder = out / "tasks" / change.id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "task.json").write_text(json.dumps(task, indent=2) + "\n")
    (folder / "description.md").write_text(text + "\n" if text else "")
    (folder / "base.diff").write_text(git(clone, "diff", "--no-renames", "--binary", head, tree, "--", *sources))
    (folder / "reference.diff").write_text(git(clone, "diff", "--no-renames", tree, head, "--", *sources))


def mine(args: argparse.Namespace) -> None:
    runs = [Run.model_validate_json(line) for line in args.coverage.read_text().splitlines()]
    target = args.target.resolve()
    image = (target / "image.txt").read_text().strip()
    commands = probe_commands(target)
    realtime: dict[tuple[str, str], list[Candidate]] = defaultdict(list)
    for c in candidates(runs, census_reports(args.census)):
        realtime[(c.function.repo, c.function.file)].append(c)
    considered = []
    for repo in sorted({repo for repo, _ in realtime} - set(HELD_OUT_REPOS)):
        clone = args.clones / repo
        head = subprocess.run(
            ["docker", "run", "--rm", "--network", "none", image, "git", "-C", f"/ws/src/{repo}", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        owner, name = re.search(
            r"github\.com[:/]([^/]+)/(.+?)(\.git)?$", git(clone, "remote", "get-url", "origin").strip()
        ).group(1, 2)
        repo_realtime = {file: cs for (r, file), cs in realtime.items() if r == repo}
        repo_dirs = {f.package_dir: f.package for run in runs for f in run.functions if f.repo == repo}
        for change in changes(repo, clone, main_line(clone, head, args.depth)):
            considered.append(change)
            change.verdict, tree, reached = screen(
                clone, head, change, image, repo_dirs, repo_realtime, args.max_lines
            )
            if change.verdict:
                continue
            change.functions = sorted({c.function.qualified for c in reached})
            change.verdict = "task"
            title, text, url = description(change, owner, name)
            write_task(
                args.out, clone, head, tree, change, reached, target, image, repo_dirs, commands, title, text, url
            )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "candidates.jsonl").write_text("".join(c.model_dump_json() + "\n" for c in considered))
    verdicts: dict[str, int] = defaultdict(int)
    for c in considered:
        verdicts[c.verdict] += 1
    print(
        f"{len(considered)} changes: "
        + ", ".join(f"{v} {n}" for n, v in sorted(verdicts.items(), key=lambda x: -x[1]))
    )


def kind_of(title: str, none: dict, reference: dict) -> Literal["bugfix", "feature", "remediate", "harden"] | None:
    """The task's kind from its two verdicts, or None if the change is not a valid task. A start state that does not
    build fails F too: the kept tests may call what the change added."""
    if not (reference["F"] == 1 and reference["R"] == 1 and reference["Rplus"] == 1):
        return None
    if none["F"] == 0:
        return "feature" if FEATURE.search(title) and not BUGFIX.search(title) else "bugfix"
    if none["R"] == 0:
        return "remediate"
    if none["Rplus"] == 0:
        return "harden"
    return None


def issue_text(kind: str, description: str) -> str:
    """The issue the model gets. It holds nothing taken from the reference or the hidden tests: no changed function,
    no failing test (the change may have added it), no text the fixer wrote."""
    if kind in ("bugfix", "feature"):
        return f"{description.strip()}\n\nSome of the code in the given files runs in every cycle of a real-time loop. {REALTIME_RULE}\n"
    title, hazard = {
        "remediate": ("A real-time cycle allocates heap memory", "allocates or frees heap memory"),
        "harden": ("A real-time cycle blocks", "locks a mutex, waits, sleeps or does I/O"),
    }[kind]
    return (
        f"# {title}\n\nSome of the code in the given files runs in every cycle of a real-time loop. On the current "
        f"code a cycle {hazard}. Change the code so that no cycle does, and keep the package's tests passing. "
        f"{REALTIME_RULE}\n"
    )


def finish(args: argparse.Namespace) -> None:
    kinds: dict[str, int] = defaultdict(int)
    for folder in args.tasks:
        task = json.loads((folder / "task.json").read_text())
        verdicts = {}
        for which in ("none", "reference"):
            result = args.logs / f"{task['id']}-{which}" / "result.json"
            verdicts[which] = json.loads(result.read_text()) if result.exists() else None
        if verdicts["none"] is None or verdicts["reference"] is None:
            kinds["not validated"] += 1
            continue
        kind = kind_of(task["title"], verdicts["none"], verdicts["reference"])
        if kind is None:
            kinds["invalid"] += 1
            continue
        description = (folder / "description.md").read_text()
        if not description.strip() and (folder / "report.md").exists():
            description = (folder / "report.md").read_text()
        if kind in ("bugfix", "feature") and not description.strip():
            kinds[f"{kind} without a linked issue"] += 1
            task["kind"], task["dropped"] = "history", f"{kind} without a linked issue"
            (folder / "task.json").write_text(json.dumps(task, indent=2) + "\n")
            continue
        kinds[kind] += 1
        task["kind"] = kind
        task.pop("dropped", None)
        task["start_builds"] = verdicts["none"]["build"] == 1
        (folder / "task.json").write_text(json.dumps(task, indent=2) + "\n")
        (folder / "issue.md").write_text(issue_text(kind, description))
    print(", ".join(f"{v} {k}" for k, v in sorted(kinds.items(), key=lambda x: -x[1])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--coverage", type=Path, required=True, help="coverage.sh's coverage.jsonl")
    m.add_argument("--census", type=Path, required=True, help="census.sh's census.log for the same image")
    m.add_argument("--clones", type=Path, required=True, help="full clones, one folder per repository name")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--target", type=Path, default=HERE, help="the mining target (default: ros2_control's family)")
    m.add_argument("--depth", type=int, default=400, help="main-line commits to look back from the mined version")
    m.add_argument("--max-lines", type=int, default=200, help="most changed source lines")
    f = sub.add_parser("finish")
    f.add_argument("--logs", type=Path, required=True, help="validate.sh's log dir")
    f.add_argument("tasks", type=Path, nargs="+")
    args = parser.parse_args()
    {"mine": mine, "finish": finish}[args.command](args)


if __name__ == "__main__":
    main()
