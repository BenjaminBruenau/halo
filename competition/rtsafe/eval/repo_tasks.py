"""Real tasks in RT-SWE-Bench's task format (tasks/<id>/): RT-SWE-Bench's own and the mined ones of
competition/rtsafe/realcode. Each comes with the start state of the files its reference touches, read from the task's
Docker image, and, where the task has one, the malloc-guard report of the unpatched code as allocation sites.
The start state is the pinned commit with the task's base patch applied, where it has one (bug fixes and partial
implement tasks).

Reading the files needs Docker, so it runs on the host and writes the tasks as JSON lines for the evals that run in
Halo's image:
    python3 -m competition.rtsafe.eval.repo_tasks --benchmark <folder with tasks/<id>/> --tasks <id,...> --out <file>
"""

import argparse
import difflib
import json
import re
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel

# The only real tasks whose code and answers anyone may read during development.
DESIGN_HALF = ("rt-001", "rt-002", "rt-003", "rt-005", "rt-013")
# RT-SWE-Bench's task.json names neither, so its tasks use these. A mined task names its repository and image.
IMAGE = "rt-swe-bench/base:jazzy-d71703b"
REPO = "ros2_controllers"
ORACLE_SITE = re.compile(r"^\s*(\d+) allocations \((\d+) bytes\) at (.+) \((.+):(\d+)\)\s*$")


class AllocationSite(BaseModel):
    function: str
    path: str
    line: int
    allocs: int

    @property
    def in_repository(self) -> bool:
        return not self.path.startswith("/")


class RepoTask(BaseModel):
    id: str
    repo: str  # the repository's folder under /ws/src of the task's image
    package: str
    issue: str
    files: dict[str, str]
    sites: list[AllocationSite]


def numbered(text: str) -> str:
    """Each line as its number, a tab, then the line, as the agent harness's view action shows files."""
    return "".join(f"{i}\t{line}\n" for i, line in enumerate(text.splitlines(), start=1))


def parse_oracle(text: str) -> list[AllocationSite]:
    """Sites of a malloc-guard report. A site in the repository gets its path relative to the repository root."""
    sites = []
    for line in text.splitlines():
        m = ORACLE_SITE.match(line)
        if m:
            path = m.group(4)
            path = path.split("ros2_controllers/", 1)[1] if "ros2_controllers/" in path else path
            sites.append(AllocationSite(function=m.group(3), path=path, line=int(m.group(5)), allocs=int(m.group(1))))
    return sites


def read_files(image: str, repo: str, paths: list[str]) -> dict[str, str]:
    """The content of each path (relative to the repository root) at the commit the image holds."""
    return {p: subprocess.run(["docker", "run", "--rm", "--network", "none", image, "cat", f"/ws/src/{repo}/{p}"],
                              capture_output=True, text=True, check=True).stdout for p in paths}


def file_patch(path: str, old: str, new: str) -> str:
    """A git patch that turns old into new at path."""
    body = "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                        f"a/{path}", f"b/{path}"))
    return f"diff --git a/{path} b/{path}\n{body}"


def apply_patch(files: dict[str, str], patch: Path) -> dict[str, str]:
    """files after git applies the patch's changes to them. Changes to other files are skipped."""
    with tempfile.TemporaryDirectory() as tmp:
        for path, text in files.items():
            (Path(tmp) / path).parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / path).write_text(text)
        subprocess.run(["git", "apply", *[f"--include={p}" for p in files], str(patch.resolve())], cwd=tmp, check=True)
        return {path: (Path(tmp) / path).read_text() for path in files}


def load_repo_task(task_dir: Path) -> RepoTask:
    meta = json.loads((task_dir / "task.json").read_text())
    repo, image = meta.get("repo", REPO), meta.get("image", IMAGE)
    files = read_files(image, repo, meta["files"])
    if "base_patch" in meta:
        files = apply_patch(files, task_dir / meta["base_patch"])
    oracle = task_dir / "oracle.txt"
    return RepoTask(id=meta["id"], repo=repo, package=meta["package"], issue=(task_dir / meta["issue"]).read_text(),
                    files=files, sites=parse_oracle(oracle.read_text()) if oracle.exists() else [])


def load_exported(path: Path) -> list[RepoTask]:
    return [RepoTask.model_validate_json(line) for line in path.read_text().splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, required=True, help="a folder with tasks/<id>/")
    parser.add_argument("--tasks", default=",".join(DESIGN_HALF))
    parser.add_argument("--out", type=Path, required=True, help="JSON lines, one task per line")
    args = parser.parse_args()
    tasks = [load_repo_task(args.benchmark / "tasks" / t) for t in args.tasks.split(",")]
    args.out.write_text("".join(t.model_dump_json() + "\n" for t in tasks))


if __name__ == "__main__":
    main()
