"""RT-SWE-Bench's real tasks (tasks/<id>/ of the benchmark checkout) with the start state of the files each reference
touches, read from the benchmark's Docker image, and the malloc-guard report of the unpatched code as allocation sites.
Only allocation removals (track 2) are supported: their start state is the pinned commit itself."""

import json
import re
import subprocess
from pathlib import Path

from pydantic import BaseModel

# Decision D29: the only real tasks whose code and answers anyone may read during development.
DESIGN_HALF = ("rt-001", "rt-002", "rt-003", "rt-005", "rt-013")
IMAGE = "rt-swe-bench/base:jazzy-d71703b"
REPO = "/ws/src/ros2_controllers"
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


def load_repo_task(task_dir: Path, image: str = IMAGE) -> RepoTask:
    meta = json.loads((task_dir / "task.json").read_text())
    if meta["track"] != 2:
        raise ValueError(f"{meta['id']} is a bug fix (track 1): its start state needs base.diff, which is not supported")
    files = {f: subprocess.run(["docker", "run", "--rm", "--network", "none", image, "cat", f"{REPO}/{f}"],
                               capture_output=True, text=True, check=True).stdout for f in meta["files"]}
    return RepoTask(id=meta["id"], package=meta["package"], issue=(task_dir / meta["issue"]).read_text(), files=files,
                    sites=parse_oracle((task_dir / "oracle.txt").read_text()))
