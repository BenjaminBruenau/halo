"""One shuffled SFT set from the row builders' files: task rows, and replay rows up to a chosen share of the set.

    python -m competition.rtsafe.train.mix_rows --task kernels.jsonl:250 --task real-edits.jsonl ... \\
        --replay rows-v0.jsonl --replay rows-thinking.jsonl --replay-share 0.5 --out mix.jsonl

FILE:N draws N rows at random, FILE alone takes all. Replay files share the replay rows evenly, as far as they go. Every
row gets the same columns, so train with tools_field: tools. The printed table shows what each file adds: rows, and the
characters the loss covers, because a few long answers can outweigh many short ones. --most-per-library leaves out
drawn rows of a library until it holds no more than that share of the trained text: a model that saw mostly three
libraries did better in these three and not in others.
"""

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from competition.rtsafe.train.chat_rows import TrainingRow


class MixedRow(TrainingRow):
    source: str


class Source(NamedTuple):
    path: Path
    count: int | None

    @classmethod
    def parse(cls, text: str) -> "Source":
        path, _, count = text.partition(":")
        return cls(Path(path), int(count) if count else None)


def read(source: Source, rng: random.Random) -> list[MixedRow]:
    columns = TrainingRow.model_fields.keys()
    rows = [MixedRow(source=source.path.stem, **TrainingRow.model_validate_json(line).model_dump(include=set(columns)))
            for line in source.path.read_text().splitlines()]
    return rows if source.count is None else rng.sample(rows, min(source.count, len(rows)))


def trained_chars(row: TrainingRow) -> int:
    return sum(len(m.content) + len(m.reasoning_content or "") + sum(len(c.function.arguments) for c in
                                                                     m.tool_calls or [])
               for m in row.messages if m.role == "assistant")


def replay_rows(files: list[list[MixedRow]], wanted: int, rng: random.Random) -> list[MixedRow]:
    """wanted rows, the same number from each file until a file runs out."""
    out: list[MixedRow] = []
    for left, rows in zip(range(len(files), 0, -1), sorted(files, key=len), strict=True):
        out += rng.sample(rows, min(len(rows), (wanted - len(out)) // left))
    return out


def library(row: TrainingRow) -> str:
    """Tasks on real code are named <library>.<...>."""
    return row.task.split(".")[0].lower()


def limited(rows: list[MixedRow], share: float, replay: set[str]) -> list[MixedRow]:
    """rows, in drawn order, without the last ones of every library that holds more than share of the trained text."""
    rows, size = rows.copy(), Counter()
    for r in rows:
        size[library(r)] += trained_chars(r)
    while large := [r for r in rows if r.source not in replay and size[library(r)] > share * size.total()]:
        largest = max(large, key=lambda r: size[library(r)])
        out = next(r for r in reversed(large) if library(r) == library(largest))
        rows.remove(out)
        size[library(out)] -= trained_chars(out)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=Source.parse, action="append", required=True, metavar="FILE[:N]")
    parser.add_argument("--replay", type=Source.parse, action="append", default=[], metavar="FILE[:N]")
    parser.add_argument("--replay-share", type=float, default=0.5, help="replay rows as a share of the whole set")
    parser.add_argument("--most-per-library", type=float, default=1.0, help="share of the trained text")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    rows = [row for source in args.task for row in read(source, rng)]
    if args.replay:
        wanted = round(len(rows) * args.replay_share / (1 - args.replay_share))
        rows += replay_rows([read(source, rng) for source in args.replay], wanted, rng)
    rng.shuffle(rows)
    rows = limited(rows, args.most_per_library, {s.path.stem for s in args.replay})
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    total = sum(map(trained_chars, rows))
    for name in sorted({r.source for r in rows}):
        mine = [r for r in rows if r.source == name]
        thinking = sum(any(m.reasoning_content for m in r.messages) for r in mine)
        print(f"{name:32} {len(mine):5} rows, {thinking:4} with thinking, "
              f"{100 * sum(map(trained_chars, mine)) / total:5.1f}% of the trained text")
    sizes = Counter()
    for r in rows:
        sizes[library(r)] += trained_chars(r)
    print("largest libraries:", ", ".join(f"{name} {100 * n / total:.1f}%" for name, n in sizes.most_common(12)))
    print(f"{len(rows)} rows, {total} trained characters")


if __name__ == "__main__":
    main()
