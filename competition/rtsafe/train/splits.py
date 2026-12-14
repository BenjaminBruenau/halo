"""Train, dev and test splits of verified kernels by concept, so near duplicates never sit on both sides.

Two kernels share a concept cluster when their names give the same concept (RT-SWE-Bench names kernels
<domain>__<level>__<concept>__<generator>, so one concept can come from two generators or levels) or when their
spec.md texts are similar (TF-IDF cosine at least --similarity, computed within one kernel root, because the kernels of
one generator share its boilerplate words, which the root's own word weights discount). Whole clusters go to one split, filled per source in
an order given by a hash of the cluster, so each source spreads over the splits and the result is the same on every
run. Every task built from a kernel (implement, injected and generated variants) inherits the kernel's split.

    python -m competition.rtsafe.train.splits --kernels <kernel root>... --out splits.json
    python -m competition.rtsafe.train.splits --select <splits.json> --split dev --tasks <task root> --out <dir>

The second form copies the kernel folders of one split out of a task root (a kernel set or a ladder), so that
kernel_eval.py runs on that split alone.
"""

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

Split = Literal["train", "dev", "test"]
WORD = re.compile(r"[a-z][a-z0-9]{2,}")


class KernelSplit(BaseModel):
    split: Split
    cluster: str  # the smallest kernel id in the cluster
    source: str  # the kernel root's folder name
    concept: str
    domain: str


class Splits(BaseModel):
    similarity: float
    fractions: dict[Split, float]
    kernels: dict[str, KernelSplit]


def concept_of(kernel_id: str, idea_name: str) -> str:
    """The concept name: RT-SWE-Bench's third id field, or the generator's idea name."""
    parts = kernel_id.split("__")
    return parts[2] if len(parts) == 4 else idea_name


def tfidf(texts: list[str]) -> np.ndarray:
    """Rows of L2-normalized TF-IDF vectors over the words of each text."""
    docs = [Counter(WORD.findall(t.lower())) for t in texts]
    vocab = sorted({w for d in docs for w in d})
    index = {w: i for i, w in enumerate(vocab)}
    df = Counter(w for d in docs for w in d)
    m = np.zeros((len(docs), len(vocab)))
    for row, d in enumerate(docs):
        for w, n in d.items():
            m[row, index[w]] = (1 + math.log(n)) * math.log(len(docs) / df[w])
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def similarities(texts: list[str], sources: list[str]) -> np.ndarray:
    """Cosine similarity of every pair of texts from the same source, 0 across sources."""
    sims = np.zeros((len(texts), len(texts)))
    for source in set(sources):
        rows = [i for i, s in enumerate(sources) if s == source]
        vectors = tfidf([texts[i] for i in rows])
        sims[np.ix_(rows, rows)] = vectors @ vectors.T
    return sims


def clusters(ids: list[str], concepts: list[str], sims: np.ndarray, similarity: float) -> dict[str, str]:
    """kernel id -> cluster name (the smallest id in it), by union-find over same-concept and similar pairs."""
    parent = list(range(len(ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if concepts[i] == concepts[j] or sims[i, j] >= similarity:
                parent[find(i)] = find(j)
    members: dict[int, list[str]] = defaultdict(list)
    for i, kid in enumerate(ids):
        members[find(i)].append(kid)
    return {kid: min(group) for group in members.values() for kid in group}


def assign(cluster_of: dict[str, str], source_of: dict[str, str], fractions: dict[Split, float]) -> dict[str, Split]:
    """kernel id -> split. Per source, clusters in hash order fill test, then dev, up to their share of kernels."""
    out: dict[str, Split] = {}
    for source in sorted(set(source_of.values())):
        kernels = [k for k in cluster_of if source_of[k] == source]
        groups: dict[str, list[str]] = defaultdict(list)
        for k in kernels:
            groups[cluster_of[k]].append(k)
        order = sorted(groups, key=lambda c: hashlib.sha256(c.encode()).hexdigest())
        want = {s: round(fractions[s] * len(kernels)) for s in ("test", "dev")}
        have: Counter[str] = Counter()
        for c in order:
            split: Split = next((s for s in ("test", "dev") if have[s] < want[s]), "train")
            have[split] += len(groups[c])
            out.update(dict.fromkeys(groups[c], split))
    return out


def build_splits(roots: list[Path], similarity: float, fractions: dict[Split, float]) -> Splits:
    dirs = sorted((p.parent for root in roots for p in root.glob("*/provenance.json")
                   if json.loads(p.read_text())["accepted"]), key=lambda d: d.name)
    provs = [json.loads((d / "provenance.json").read_text()) for d in dirs]
    ids = [p["id"] for p in provs]
    if len(set(ids)) != len(ids):
        raise ValueError("a kernel id appears in two kernel roots")
    concepts = [concept_of(p["id"], p["idea"]["name"]) for p in provs]
    sources = [d.parent.name for d in dirs]
    sims = similarities([(d / "spec.md").read_text() for d in dirs], sources)
    cluster_of = clusters(ids, concepts, sims, similarity)
    source_of = dict(zip(ids, sources, strict=True))
    split_of = assign(cluster_of, source_of, fractions)
    return Splits(similarity=similarity, fractions=fractions, kernels={
        p["id"]: KernelSplit(split=split_of[p["id"]], cluster=cluster_of[p["id"]], source=source_of[p["id"]],
                             concept=c, domain=p["idea"]["domain"]) for p, c in zip(provs, concepts, strict=True)})


def select(splits: Splits, split: Split, tasks: Path, out: Path) -> int:
    """Copy the kernel folders of tasks whose kernel is in split to out. Returns how many. Raises on a kernel the
    splits file does not know, so no unsplit kernel reaches an eval or a training set."""
    dirs = sorted(p.parent for p in tasks.glob("*/provenance.json"))
    unknown = sorted(d.name for d in dirs if d.name not in splits.kernels)
    if unknown:
        raise ValueError(f"kernels missing from the splits file: {unknown}")
    picked = [d for d in dirs if splits.kernels[d.name].split == split]
    out.mkdir(parents=True)
    for d in picked:
        shutil.copytree(d, out / d.name)
    return len(picked)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernels", type=Path, nargs="+", help="kernel roots with provenance.json")
    parser.add_argument("--select", type=Path, help="a splits file: copy one split of --tasks to --out")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--tasks", type=Path, help="with --select: a task root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--similarity", type=float, default=0.38, help="TF-IDF cosine that joins two kernels")
    parser.add_argument("--dev", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.2)
    args = parser.parse_args()
    if args.select is not None:
        n = select(Splits.model_validate_json(args.select.read_text()), args.split, args.tasks, args.out)
        print(f"{n} kernels of the {args.split} split copied to {args.out}")
        return
    if not args.kernels:
        parser.error("give --kernels to build splits, or --select with --tasks to copy one split")
    splits = build_splits(args.kernels, args.similarity,
                          {"train": 1 - args.dev - args.test, "dev": args.dev, "test": args.test})
    args.out.write_text(splits.model_dump_json(indent=1) + "\n")
    table: Counter[tuple[str, str]] = Counter((k.source, k.split) for k in splits.kernels.values())
    n_clusters = len({k.cluster for k in splits.kernels.values()})
    sizes = Counter(k.cluster for k in splits.kernels.values())
    print(f"{len(splits.kernels)} kernels in {n_clusters} concept clusters, largest: "
          + ", ".join(f"{c} ({n})" for c, n in sizes.most_common(3)))
    for source in sorted({k.source for k in splits.kernels.values()}):
        print(f"  {source}: " + ", ".join(f"{s} {table[(source, s)]}" for s in ("train", "dev", "test")))


if __name__ == "__main__":
    main()
