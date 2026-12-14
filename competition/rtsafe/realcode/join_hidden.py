"""Tasks over a whole module: the causes of two or more tasks with hidden causes (hidden_causes.py) of one repository stand
in the code at once. An agent has to clean every file that the loop reaches, as an engineer does who takes over a module,
and one cause that stays leaves the loop unsafe. No model writes anything here. Causes, tests and loops are those of the
parts, so a joined task belongs to the same cluster as its parts.

A joined task is kept if the code as it starts passes all tests, at least one loop of every part is measured unsafe in
it, and the clean code is solved in every repeat.

From the repository root, on the host with Docker:
    python -m competition.rtsafe.realcode.join_hidden --tasks <dir>/tasks --out <dir>/tasks --logs <dir> \
        --join ur.module0=ur.gpio.hidden0,ur.tool_contact.hidden0 [--join ...] [--jobs 4]
"""

import argparse
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from competition.rtsafe.eval.repo_tasks import read_files
from competition.rtsafe.realcode.feature_checks import patched
from competition.rtsafe.realcode.hidden_causes import REPEATS, counted, difference, issue, write_task
from competition.rtsafe.realcode.task_score import score

HERE = Path(__file__).resolve().parent
OWN_PROBE = "feature_probe"  # the program of a part that brings a loop of its own


def own_target(cmake: str) -> str:
    """The lines of a part's CMakeLists.txt that build its own program, none if the file builds every source it finds."""
    lines = cmake.split("ament_package()")[0].splitlines()
    return "\n".join(lines[next((i for i, line in enumerate(lines) if OWN_PROBE in line), len(lines)):])


def join_probes(parts: list[Path], target: Path, out: Path) -> list[list[str]]:
    """Writes one package with the loops of all parts and returns the calls that run them, in the order of the parts."""
    own = [(part / "probes").is_dir() for part in parts]
    shutil.copytree(parts[0] / "probes" if all(own) else target / "probes", out)
    cmake = (out / "CMakeLists.txt").read_text()
    if all(own):
        (out / "src" / f"{OWN_PROBE}.cpp").unlink()
        cmake = cmake.replace(own_target(cmake), "")
    body, closing = cmake.split("ament_package()")[0], "\nament_package()\n" * ("ament_package()" in cmake)
    head, include, rest = body.partition("include(${RTSAFE_SCORER}")
    calls = []
    for k, part in enumerate(parts):
        name = f"part{k}_probe"
        calls += [[name if call[0] == OWN_PROBE else call[0], *call[1:]]
                  for call in json.loads((part / "task.json").read_text())["probes"]]
        if own[k]:
            text = (part / "probes" / "CMakeLists.txt").read_text()
            head += "".join(f"{line}\n" for line in text.splitlines()
                            if line.startswith("find_package(") and line not in head)
            rest += f"\n{own_target(text).replace(OWN_PROBE, name)}\n"
            shutil.copy(part / "probes" / "src" / f"{OWN_PROBE}.cpp", out / "src" / f"{name}.cpp")
    (out / "CMakeLists.txt").write_text(head + include + rest + closing)
    return calls


def join(name: str, parts: list[Path], out: Path, slots: threading.Semaphore) -> str:
    metas = [json.loads((part / "task.json").read_text()) for part in parts]
    first = metas[0]
    if any(m[k] != first[k] for m in metas for k in ("image", "repo")):
        raise ValueError(f"{name}: the parts come from different repositories")
    unit = out / "unit"
    unit.mkdir(parents=True)
    probes = join_probes(parts, HERE / first.get("target", "."), unit / "probes")
    if tests := "".join(f.read_text() for p in parts if (f := p / "tests.diff").exists()):
        (unit / "tests.diff").write_text(tests)
    meta = {k: first[k] for k in ("image", "target", "repo") if k in first} | {
        "package": " and ".join(dict.fromkeys(m["package"] for m in metas)), "probes": probes,
        "tests": [t for m in metas for t in m["tests"]],
        **{k: list(dict.fromkeys(x for m in metas for x in m[k])) for k in ("rebuild", "files")},
        "causes": [c for m in metas for c in m["causes"]], "written_by": first["written_by"],
        "parts": [m["id"] for m in metas]}
    if any("guard" in m for m in metas):
        meta["guard"] = "allocations"
    today = read_files(meta["image"], meta["repo"], meta["files"])
    start = today
    for part in parts:
        start = patched(start, (part / "base.diff").read_text())
    clean = start
    for part in reversed(parts):
        clean = patched(clean, (part / "reference.diff").read_text())
    task, reference = out / "task", difference(start, clean)
    write_task(unit, name, meta, difference(today, start), reference, task)
    begin = score(task, "", out / "start", slots)
    if begin.F == 0:
        return "dropped, the code as it starts fails its tests"
    measured = json.loads((out / "start" / "result.json").read_text())["probes"]
    quiet = []
    for m in metas:
        own, measured = measured[:len(m["probes"])], measured[len(m["probes"]):]
        if not any(loop["allocating_cycles"] for loop in own):
            quiet.append(m["id"])
    if quiet:
        return f"dropped, no loop of these parts allocates: {quiet}"
    (task / "issue.md").write_text(issue(meta, counted(out / "start")))
    solved = sum(score(task, reference, out / f"reference_{k}", slots).solved for k in range(REPEATS))
    return f"{'kept' if solved == REPEATS else 'dropped'}, the clean code is solved in {solved} of {REPEATS}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True, help="the folder with the parts")
    parser.add_argument("--out", type=Path, required=True, help="the tasks/ folder that gets the joined tasks")
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--join", action="append", required=True, help="<name>=<part>,<part>[,...]")
    parser.add_argument("--jobs", type=int, default=4, help="builds at once")
    args = parser.parse_args()
    slots = threading.Semaphore(args.jobs)

    def one(spec: str) -> None:
        name, _, parts = spec.partition("=")
        logs = (args.logs / name).resolve()
        shutil.rmtree(logs, ignore_errors=True)
        result = join(name, [args.tasks / p for p in parts.split(",")], logs, slots)
        if result.startswith("kept"):
            shutil.copytree(logs / "task", args.out / name)
        print(f"{name}: {result}", flush=True)

    with ThreadPoolExecutor(len(args.join)) as pool:
        list(pool.map(one, args.join))


if __name__ == "__main__":
    main()
