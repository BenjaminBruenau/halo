"""Inside the mining image (called by coverage.sh): turn each run's gcov output folder into one JSON line with the
run's kind (test or probe), name, exit status and every function of a mined repository that ran, with its package,
file, line and column range and call count. Template instantiations of one function are summed. Functions of test
files and of the probes are left out. Code outside a package that includes a header sees colcon's installed copy
(/ws/install/<package>/include/...), which is mapped back to the identical file in the package's source folder. Uses
only the standard library, because the image has no other packages.
    python3 coverage_report.py <runs.tsv> <coverage.jsonl>
runs.tsv has one line per run: kind, name, exit status and gcov output folder, separated by tabs.
"""

import filecmp
import json
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path("/ws/src")
INSTALL = Path("/ws/install")
SKIPPED_PARTS = {"test", "tests", "rtsafe_realcode_probes"}
BATCH = 200  # .gcda files per gcov call


def package_folders() -> dict[str, Path]:
    """The source folder of every colcon package under /ws/src, by package name, as colcon finds them (a package.xml or
    a plain CMake project)."""
    command = ["colcon", "list", "--base-paths", str(SRC)]
    out = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return {name: Path(folder) for name, folder, _ in (line.split("\t") for line in out.splitlines())}


def package_of(path: Path, folders: dict[str, Path]) -> tuple[str, Path]:
    """The name and folder of the innermost colcon package that holds path."""
    owners = [(name, folder) for name, folder in folders.items() if path.is_relative_to(folder)]
    if not owners:
        raise ValueError(f"{path} lies in no colcon package")
    return max(owners, key=lambda owner: len(owner[1].parts))


def source_of(path: Path, folders: dict[str, Path], cache: dict[Path, Path | None]) -> Path | None:
    """The file under /ws/src that path is, or None for a file outside the workspace sources. An installed header maps
    to the file with the same name and content in its package's source folder."""
    if path.is_relative_to(SRC):
        return path
    if not path.is_relative_to(INSTALL) or not path.exists():
        return None
    if path not in cache:
        folder = folders.get(path.relative_to(INSTALL).parts[0])
        same = [f for f in folder.rglob(path.name) if filecmp.cmp(f, path, shallow=False)] if folder else []
        cache[path] = same[0] if len(same) == 1 else None
    return cache[path]


def gcov_documents(run_dir: Path) -> list[dict]:
    """gcov's JSON for every .gcda file of the run, after copying each object's .gcno file beside its .gcda."""
    gcdas = sorted(run_dir.rglob("*.gcda"))
    for gcda in gcdas:
        shutil.copy(Path("/") / gcda.relative_to(run_dir).with_suffix(".gcno"), gcda.with_suffix(".gcno"))
    docs, decoder = [], json.JSONDecoder()
    for i in range(0, len(gcdas), BATCH):
        out = subprocess.run(["gcov", "--json-format", "--stdout", *map(str, gcdas[i:i + BATCH])],
                             capture_output=True, text=True, check=True, cwd=run_dir).stdout
        pos = 0
        while (pos := len(out) - len(out[pos:].lstrip())) < len(out):
            doc, pos = decoder.raw_decode(out, pos)
            docs.append(doc)
    return docs


def functions(run_dir: Path, folders: dict[str, Path], sources: dict[Path, Path | None]) -> list[dict]:
    merged: dict[tuple[str, int, int], dict] = {}
    for doc in gcov_documents(run_dir):
        for f in doc["files"]:
            path = source_of(Path(f["file"]), folders, sources)
            if path is None or SKIPPED_PARTS & set(path.parts):
                continue
            repo = path.relative_to(SRC).parts[0]
            package, folder = package_of(path, folders)
            for fn in f["functions"]:
                key = (str(path), fn["start_line"], fn["start_column"])
                if key not in merged:
                    merged[key] = {"repo": repo, "package": package,
                                   "package_dir": str(folder.relative_to(SRC / repo)),
                                   "file": str(path.relative_to(SRC / repo)), "name": fn["demangled_name"],
                                   "start_line": fn["start_line"], "start_column": fn["start_column"],
                                   "end_line": fn["end_line"], "end_column": fn["end_column"], "count": 0}
                merged[key]["count"] += fn["execution_count"]
    return [f for f in merged.values() if f["count"] > 0]


def main() -> None:
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    folders = package_folders()
    sources: dict[Path, Path | None] = {}
    with out.open("w") as dst:
        for line in runs.read_text().splitlines():
            kind, name, status, folder = line.split("\t")
            run_dir = Path(folder)
            found = functions(run_dir, folders, sources) if run_dir.exists() else []
            dst.write(json.dumps({"kind": kind, "name": name, "status": int(status), "functions": found}) + "\n")


if __name__ == "__main__":
    main()
