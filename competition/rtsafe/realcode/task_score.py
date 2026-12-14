"""What the scorer says about a patch to a real-code task, as a verdict and as the text an agent's check returns. The
scorer is scripts/evaluate.sh on a host with Docker and scripts/evaluate_in_image.sh inside Halo's image."""

import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

from competition.rtsafe.eval.repo_files_eval import RepoVerdict
from competition.rtsafe.realcode.test_failures import what_fails

WORKSPACES = Path("/workspaces")  # what prepare_workspaces.sh builds, so it exists only inside Halo's image
IN_IMAGE = WORKSPACES.is_dir()
SCORER = Path(__file__).resolve().parent / "scripts" / ("evaluate_in_image.sh" if IN_IMAGE else "evaluate.sh")
MAX_SITES = 6
TESTS_PASS = re.compile(r"(Summary: [1-9]\d* tests, 0 errors, 0 failures, \d+ skipped\s*)+")
COMPILE_ERROR = re.compile(r"error:|undefined reference|CMake Error")


def compile_errors(log: Path) -> str:
    """The compiler's error lines with what follows them, from the build of the repository or of the probes."""
    shown: list[str] = []
    for name in ("apply.log", "build.log", "build_probes.log"):
        lines = (log / name).read_text(errors="replace").splitlines() if (log / name).exists() else []
        for i, line in enumerate(lines):
            if COMPILE_ERROR.search(line) and line not in shown:
                shown += lines[i:i + 5]
    return "\n".join(line.replace("/ws/src/", "") for line in shown[:60])


def unsafe_calls(log: Path) -> str:
    """What each real-time loop did that it must not do, with the places in the code, and its wrong results."""
    out = []
    for p in json.loads((log / "result.json").read_text())["probes"]:
        if p["allocating_cycles"]:
            out.append(f"{p['config']}: {p['allocs']} heap allocations in {p['allocating_cycles']} of {p['cycles']} "
                       "cycles")
            out += [f"  {s['site']}" for s in p["sites"][:MAX_SITES]]
        if p["hazard_cycles"]:
            out.append(f"{p['config']}: {p['hazards']} calls that lock, wait, free or do I/O in {p['hazard_cycles']} of "
                       f"{p['cycles']} cycles")
            out += [f"  {s['site']}" for s in p["hazard_sites"][:MAX_SITES]]
        if p["failed_cycles"]:
            out.append(f"{p['config']}: {p['failed_cycles']} of {p['cycles']} cycles gave a wrong result")
    printed = (log / "probes.log").read_text(errors="replace").splitlines()
    for n, line in enumerate(printed):
        if line.startswith("[rtsafe] probe exit"):
            out += ["a loop stopped early: its first cycles gave a wrong result, it crashed or it never ended. Its last "
                    "lines:", *(f"  {p[:300]}" for p in printed[max(0, n - 3):n])]
    return "\n".join(out)


def broken(v: RepoVerdict, log: Path) -> str:
    """What the build or the tests say is wrong, empty if both are fine."""
    if v.build == 0:
        return f"The build failed.\n{compile_errors(log)}"
    return "" if v.F == 1 else f"The build works.\n\n{what_fails(log).strip()}"


def feedback(v: RepoVerdict, log: Path) -> str:
    if v.build == 0:
        return broken(v, log)
    if v.solved:
        return "The build works, all tests pass and the real-time loops are clean."
    text = "The build works.\n\nAll tests pass." if v.F or TESTS_PASS.fullmatch(v.tests) else broken(v, log)
    return text if v.Rplus else f"{text}\n\nThe real-time loops are not clean:\n{unsafe_calls(log)}"


def score(task_dir: Path, patch: str, log: Path, slots: threading.Semaphore) -> RepoVerdict:
    """The scorer's verdict on a patch. slots limits how many builds run at a time."""
    log.mkdir(parents=True, exist_ok=True)
    (log / "patch.diff").write_text(patch)
    with slots:
        line = subprocess.run(["bash", str(SCORER), str(task_dir), str(log / "patch.diff") if patch else "none"],
                              check=True, env={**os.environ, "LOG_DIR": str(log)}, capture_output=True,
                              text=True).stdout
    return RepoVerdict.model_validate_json(line.strip().splitlines()[-1])


def without_probes(task_dir: Path, out: Path, *left_out: str) -> Path:
    """A copy of a task that only builds and runs tests, without the files named in left_out."""
    out.mkdir(parents=True)  # not with copytree, which also copies the rights: a frozen benchmark is read-only
    for path in task_dir.iterdir():
        if path.is_file() and path.name not in left_out:
            shutil.copyfile(path, out / path.name)
    meta = json.loads((task_dir / "task.json").read_text())
    (out / "task.json").write_text(json.dumps(meta | {"probes": []}))
    return out
