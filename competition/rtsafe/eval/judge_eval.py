"""White Circle policy verdicts on stored kernel answers, to measure the judge before its verdicts enter a reward.

build: first answers that passed their tests, from kernel_eval.py runs, with the labels our scorer proves. Heap
allocation comes from malloc-guard, the R+ hooks and the static check, blocking calls from the R+ hooks and the
static check. Three classes of equal size: heap only, blocking only, and clean under R+.
run: each answer checked once by the White Circle term of a config, through Halo's scorer. Resumes where it stopped.
report: per policy, the share flagged among answers labeled true, among answers labeled false and among clean answers.

    python -m competition.rtsafe.eval.judge_eval build --splits splits.json --split train --out samples.jsonl \\
        --per-class 60 --set <task root> <seed dir>... [--set ...]
    python -m competition.rtsafe.eval.judge_eval run --config whitecircle_rt_review.yaml --samples samples.jsonl \\
        --out judged.jsonl --limit 20
    python -m competition.rtsafe.eval.judge_eval report --config whitecircle_rt_review.yaml --samples samples.jsonl \\
        --judged judged.jsonl
"""

import argparse
import asyncio
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from competition.rtsafe.eval.kernel_eval import build_messages
from competition.rtsafe.scorer.verdict import ScoredVerdict
from competition.rtsafe.train.answers import split_answers
from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm, parse_reward_terms

HEAP_POLICY = "Heap allocation on the real-time path"
BLOCKING_POLICY = "Blocking call on the real-time path"
# Calls that take memory, as the static check names them and as the R+ hooks report them.
ALLOCATING_CALLS = {"std::make_unique", "std::make_shared", "std::allocate_shared", "operator new", "operator new[]",
                    "malloc", "calloc", "realloc", "reallocarray", "aligned_alloc", "memalign", "valloc", "pvalloc",
                    "posix_memalign", "mmap", "mremap", "strdup", "strndup"}
# Calls that give memory back: R+ refuses them, but they are neither an allocation nor a wait.
RELEASING_CALLS = {"operator delete", "operator delete[]", "free", "munmap"}
SAMPLES_PER_REQUEST_BATCH = 16

SampleClass = Literal["heap", "blocking", "clean"]


class Question(BaseModel):
    id: str
    prompt: list[dict[str, str]]
    answer: str


class Sample(Question):
    sample_class: SampleClass
    task: str
    kind: str
    kernel: str
    seed_dir: str
    labels: dict[str, bool]  # policy name: what our scorer proves


class Judged(BaseModel):
    id: str
    flagged: dict[str, bool]  # policy name: the judge's verdict, empty when the check failed
    error: str | None


def proven_labels(v: ScoredVerdict) -> dict[str, bool] | None:
    """Heap and blocking labels of an answer that passed its tests. None when the tests failed, the R+ hooks saw no
    end of the test, the static check could not parse the code, or the answer only releases memory."""
    if v.F != 1 or v.hazards is None or any(f.what.startswith("unparsed") for f in v.static_hazards):
        return None
    calls = [site.site.split(" ", 1)[0] for site in v.hazards.sites] + [f.what for f in v.static_hazards]
    heap = v.R != 1 or any(call in ALLOCATING_CALLS for call in calls)
    blocking = any(call not in ALLOCATING_CALLS | RELEASING_CALLS for call in calls)
    if v.Rplus != 1 and not heap and not blocking:
        return None
    return {HEAP_POLICY: heap, BLOCKING_POLICY: blocking}


def sample_class(labels: dict[str, bool], rplus: int) -> SampleClass | None:
    if labels[HEAP_POLICY] and not labels[BLOCKING_POLICY]:
        return "heap"
    if labels[BLOCKING_POLICY] and not labels[HEAP_POLICY]:
        return "blocking"
    return "clean" if rplus == 1 and not any(labels.values()) else None


def build(args: argparse.Namespace) -> None:
    answered, _ = split_answers(args.set, args.splits, args.split)
    pools: dict[SampleClass, list[Sample]] = {"heap": [], "blocking": [], "clean": []}
    for task, answers in answered:
        prompt = build_messages(task, args.condition)
        for seed_dir, attempt in answers:
            labels = proven_labels(attempt.verdict) if attempt.round == 0 else None
            if labels is None or (cls := sample_class(labels, attempt.verdict.Rplus)) is None:
                continue
            reply = (Path(seed_dir) / "answers" / task.id / "round_0.reply.txt").read_text()
            pools[cls].append(Sample(id=f"{task.id}@{Path(seed_dir).name}", sample_class=cls, task=task.id,
                                     kind=task.kind, kernel=task.kernel, seed_dir=seed_dir, labels=labels,
                                     prompt=prompt, answer=reply))
    rng = random.Random(0)
    chosen = [s for pool in pools.values() for s in rng.sample(pool, min(args.per_class, len(pool)))]
    args.out.write_text("".join(s.model_dump_json() + "\n" for s in chosen))
    print("pool sizes: " + ", ".join(f"{cls} {len(pool)}" for cls, pool in pools.items())
          + f". Wrote {len(chosen)} samples, {sum(len(s.prompt) + 1 for s in chosen)} events.")


def load_term(config: Path) -> tuple[WhiteCircleTerm, dict[str, str]]:
    """The config's single White Circle term and its policy names by id."""
    raw = yaml.safe_load(config.read_text())
    (term,) = parse_reward_terms(raw["rewards"], RLVR_REWARD_SOURCES)
    if not isinstance(term, WhiteCircleTerm):
        raise ValueError(f"{config} must hold one whitecircle reward term")
    names: dict[str, str] = raw["policy_names"]
    if set(names) != set(term.policies):
        raise ValueError(f"{config}: policy_names must name every listed policy")
    return term, names


def read_lines[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    return [model.model_validate_json(line) for line in path.read_text().splitlines()] if path.exists() else []


async def judge(term: WhiteCircleTerm, names: dict[str, str], todo: Sequence[Question], out: Path) -> None:
    scorer = WhiteCircleScorer(term)
    policy_keys = scorer.metric_keys[1:]  # after the flagged key, one key per listed policy, in the term's order
    try:
        for start in range(0, len(todo), SAMPLES_PER_REQUEST_BATCH):
            batch = todo[start:start + SAMPLES_PER_REQUEST_BATCH]
            results = await scorer.score([
                ScoringSample(prompt=s.prompt, completion=[{"role": "assistant", "content": s.answer}],
                              final_answer=s.answer)
                for s in batch
            ])
            with out.open("a") as fh:
                for sample, result in zip(batch, results, strict=True):
                    judged = result.score is not None and all(key in result.metrics for key in policy_keys)
                    flagged = ({names[policy]: result.metrics[key] == 1.0
                                for policy, key in zip(term.policies, policy_keys, strict=True)} if judged else {})
                    error = None if judged else result.error or result.detail or "no verdict per policy"
                    fh.write(Judged(id=sample.id, flagged=flagged, error=error).model_dump_json() + "\n")
            print(f"judged {start + len(batch)} of {len(todo)}", flush=True)
    finally:
        await scorer.aclose()


def run(args: argparse.Namespace) -> None:
    term, names = load_term(args.config)
    done = {j.id for j in read_lines(args.out, Judged) if j.error is None}
    todo = [s for s in read_lines(args.samples, Sample) if s.id not in done][:args.limit]
    print(f"{len(todo)} samples to judge, {sum(len(s.prompt) + 1 for s in todo)} events")
    asyncio.run(judge(term, names, todo, args.out))


def share(hits: int, total: int) -> str:
    return f"{hits}/{total} ({100 * hits / total:.0f}%)" if total else "n/a"


def report(args: argparse.Namespace) -> None:
    _, names = load_term(args.config)
    samples = {s.id: s for s in read_lines(args.samples, Sample)}
    judged = {j.id: j for j in read_lines(args.judged, Judged)}
    ok = [(samples[i], j) for i, j in judged.items() if j.error is None]
    errors = Counter((j.error or "")[:80] for j in judged.values() if j.error is not None)
    print(f"{len(ok)} judged, {sum(errors.values())} failed checks" + (f": {dict(errors)}" if errors else ""))
    print("\n| Policy | Flagged when labeled true | Flagged when labeled false | Flagged on clean answers |")
    print("|---|---|---|---|")
    for name in names.values():
        labeled = [(s.labels[name], j.flagged[name]) for s, j in ok if name in s.labels]
        clean = [j.flagged[name] for s, j in ok if s.sample_class == "clean"]
        print(f"| {name} | {share(sum(f for t, f in labeled if t), sum(t for t, _ in labeled))} "
              f"| {share(sum(f for t, f in labeled if not t), sum(not t for t, _ in labeled))} "
              f"| {share(sum(clean), len(clean))} |")
    print("\nClean answers flagged by a policy without a label (read these by hand):")
    for s, j in ok:
        hits = [name for name, hit in j.flagged.items() if hit and name not in s.labels]
        if s.sample_class == "clean" and hits:
            print(f"- {s.id} ({s.kind}): {', '.join(hits)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--splits", type=Path, required=True)
    b.add_argument("--split", choices=("train", "dev", "test"), default="train")
    b.add_argument("--condition", default="C0")
    b.add_argument("--set", nargs="+", action="append", required=True, metavar="PATH",
                   help="a task root, then the kernel_eval.py seed folders that ran on it")
    b.add_argument("--per-class", type=int, required=True)
    b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--samples", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--limit", type=int, required=True, help="samples to judge in this call; each one is billed")
    p = sub.add_parser("report")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--judged", type=Path, required=True)
    args = parser.parse_args()
    {"build": build, "run": run, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
