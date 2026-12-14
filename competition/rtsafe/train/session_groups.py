"""Offline GRPO rows from agent sessions: one group per task, the sessions of its seeds as completions, each with a
graded reward for where the session ended. The sessions come from the model that is trained next (eval/kernel_agent.py or
realcode/agent.py with --tools per-task, so that a group shares one prompt and one set of tools).

    python -m competition.rtsafe.train.session_groups --sessions <dir>... --out rows.jsonl [--per-group 4]

Train with tools_field: tools. A group holds at most --per-group sessions, the best and the worst ones in turn, because
the middle of a group costs as much training time as its ends and says less. A group whose rewards are all equal carries
no signal and is left out.

With --thinking, a session in which the harness had to remind the model to go on is left out: Gemma's chat template drops
the reasoning of all turns before a user message, so the rendered session would not hold what the model wrote.

With --tasks, sessions that pass the tests but still allocate are told apart by the share of the task's measured causes
that they repaired (the tasks of realcode/hidden_causes.py say what each cause alone allocates). With --solved-once, only
groups with a solved session stay. In the others the best session is one that stopped too early, and training would
strengthen just that.

A session that solves its task with new static storage gets the reward of a failed one: memory in static arrays never
shows up as an allocation, so it is a way around the check and not a way to write the code. Long tool results lose their
middle as in session_rows.py. They carry no loss, but every token of them costs a forward pass.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from pydantic import BaseModel

from competition.rtsafe.eval.repo_files_eval import RepoVerdict
from competition.rtsafe.realcode.agent import Session
from competition.rtsafe.train.chat_rows import THINKING_SWITCH, Function, Message, ToolCall
from competition.rtsafe.train.session_rows import own_reasoning, shortened

NEW_STATIC = re.compile(r"^\+(?!\+\+).*\b(static|thread_local)\b(?!\s*(constexpr|const|inline|_cast|_assert|void|bool)\b)"
                        r"[^(]*[;={\[]", re.M)
UNSAFE, UNSAFE_STEP = 0.5, 0.25  # a session that passes the tests and allocates, and what its repaired causes add
ALLOCATIONS = re.compile(r"`([^`]+)`: (\d+) heap allocations")


class Cause(BaseModel):
    """One cause in a task of realcode/hidden_causes.py: what each loop allocates if only this one is in the code."""

    seen: list[str]

    def allocations(self, loops: list[str]) -> dict[str, int]:
        counts = {m[1]: int(m[2]) for line in self.seen if (m := ALLOCATIONS.search(line))}
        # The text may call a task's only loop by another name than its measurement does.
        return {loops[0]: sum(counts.values())} if len(loops) == 1 else counts


class Loop(BaseModel):
    probe: str
    allocs: int


class Measurement(BaseModel):
    probes: list[Loop]


class GroupRow(BaseModel):
    prompt: list[Message]
    completions: list[list[Message]]
    rewards: list[float]
    tools: str
    task: str
    seeds: list[int]


def reward(v: RepoVerdict | None, patch: str) -> float:
    """0 for no change or no build, then a step for each thing that has to hold: it builds, the tests pass, nothing
    allocates, nothing else blocks either."""
    if v is None or v.build != 1:
        return 0.0
    if v.F != 1:
        return 0.25
    if v.R != 1:
        return UNSAFE
    if NEW_STATIC.search(patch):
        return 0.25
    return 1.0 if v.Rplus in (1, None) else 0.8  # None: the task does not measure what else can block


def repaired_share(v: RepoVerdict, task: Path) -> float:
    """The share of the task's causes that are gone, by the fewest causes that explain all allocations that are left. 0
    if nothing explains them."""
    causes = [Cause.model_validate(c) for c in json.loads((task / "task.json").read_text()).get("causes", [])]
    lines = (Path(v.logs) / "result.json").read_text().strip().splitlines()
    left = {p.probe: p.allocs for p in Measurement.model_validate_json(lines[-1]).probes}
    own = [c.allocations(list(left)) for c in causes]
    for n in range(1, len(own)):
        for some in combinations(own, n):
            if all(sum(c.get(loop, 0) for c in some) == count for loop, count in left.items()):
                return 1 - n / len(own)
    return 0.0


def message(m: dict, max_result: int) -> Message:
    if m["role"] == "tool":
        return Message(role="tool", content=shortened(m["content"], max_result), tool_call_id=m["tool_call_id"])
    calls = [ToolCall(id=c["id"], function=Function(name=c["function"]["name"], arguments=c["function"]["arguments"]))
             for c in m.get("tool_calls") or []]
    # Text beside a call is left out: Gemma's chat template renders it behind the call's result, where it was never written.
    spoken = "" if calls and m["role"] == "assistant" else m["content"]
    return Message(role=m["role"], content=spoken, tool_calls=calls or None, reasoning_content=own_reasoning(m) or None)


def ends_first(scored: list[tuple[float, Session]]) -> list[tuple[float, Session]]:
    """The sessions in the order best, worst, second best, second worst and so on. Of two with the same reward, the one
    with fewer new tokens is the better one."""
    ranked = sorted(scored, key=lambda x: (-x[0], x[1].completion_tokens))
    return [ranked[i // 2] if i % 2 == 0 else ranked[-1 - i // 2] for i in range(len(ranked))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", type=Path, nargs="+", required=True)
    parser.add_argument("--exclude-rules", type=lambda s: tuple(f".{r}" for r in s.split(",")), default=())
    parser.add_argument("--per-group", type=int, default=4)
    parser.add_argument("--max-result-chars", type=int, default=6_000)
    parser.add_argument("--thinking", action="store_true", help="the sessions were held with thinking on")
    parser.add_argument("--tasks", type=Path, help="the tasks, to grade unsafe sessions by the causes they repaired")
    parser.add_argument("--solved-once", action="store_true", help="only groups with a solved session")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups: dict[str, list[Session]] = defaultdict(list)
    reminded = 0
    for folder in args.sessions:
        for path in sorted(folder.glob("*/session_*.json")):
            s = Session.model_validate_json(path.read_text())
            if s.task.endswith(args.exclude_rules) or s.ending == "budget":
                continue
            if args.thinking and any(m["role"] == "user" for m in s.messages[2:]):
                reminded += 1
                continue
            groups[s.task].append(s)
    rows, uniform, statics, never_solved = [], Counter(), 0, 0
    for task, sessions in sorted(groups.items()):
        if len({(s.tools, s.messages[0]["content"]) for s in sessions}) != 1:
            raise ValueError(f"the sessions of {task} do not share one prompt: hold them with --tools per-task")
        scored = [(reward(s.verdict, s.patch), s) for s in sessions]
        if args.tasks:
            scored = [(r + UNSAFE_STEP * repaired_share(s.verdict, args.tasks / task) if r == UNSAFE else r, s)
                      for r, s in scored]
        statics += sum(bool(NEW_STATIC.search(s.patch)) for s in sessions)
        chosen = ends_first(scored)[: args.per_group]
        if len({r for r, _ in chosen}) < 2:
            uniform[scored[0][0]] += 1
            continue
        if args.solved_once and max(r for r, _ in scored) < 1:
            never_solved += 1
            continue
        prompt = [message(m, args.max_result_chars) for m in sessions[0].messages[:2]]
        if args.thinking:
            prompt[0].content = THINKING_SWITCH + prompt[0].content
        completions = []
        for _, s in chosen:
            turns = [message(m, args.max_result_chars) for m in s.messages[2:]]
            while turns[-1].role != "assistant":  # nothing follows the last action
                turns.pop()
            completions.append(turns)
        rows.append(GroupRow(prompt=prompt, completions=completions, rewards=[r for r, _ in chosen],
                             tools=sessions[0].tools, task=task, seeds=[s.seed for _, s in chosen]))
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    print(f"{len(rows)} groups from {len(groups)} tasks, {statics} of {sum(map(len, groups.values()))} sessions add "
          "static storage. Left out, all sessions with one reward: "
          + (", ".join(f"{n} at {r:g}" for r, n in sorted(uniform.items())) or "none")
          + f". Left out, {never_solved} groups without a solved session and {reminded} sessions with a reminder from "
          "the harness")


if __name__ == "__main__":
    main()
