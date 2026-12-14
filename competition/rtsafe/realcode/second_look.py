"""Other ends for an agent's own sessions: what would it have done if it had not stopped when the tests passed?

A model that repairs all but one cause mostly stops soon after its first green test. This takes the sessions that reached
one and lets the same model write its next reply anew. A draw that goes on with the work is kept as the start of a new
session, first those that search for several kinds of memory at once. Draws that end the session are only counted. Nobody
tells the model to go on, and nothing in a session is changed, so the ones that end solved fit for training as they are:

    VLLM_SERVER_URL=... python -m competition.rtsafe.realcode.second_look --sessions <dir> --out <new dir> \\
        --model <served name> --thinking [--draws 4] [--keep 2]

Each kept draw is a journal (session_journal.py) in <new dir>/<task>/, and the agent goes on from it as from a session that
broke off. It needs the options of the first run, the task and the seed in the journal's name:

    python -m competition.rtsafe.realcode.agent ... --out <new dir> --match '^<task>$' --seeds <seed>

<new dir>/draws.jsonl has a line per draw, and the same command goes on after a stop. The token counts of the new sessions
leave out the replies that they share with the old ones.
"""

import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from competition.rtsafe.eval.endpoint import add_endpoint_options, endpoint
from competition.rtsafe.realcode.agent import MAX_RESULT_CHARS, TESTS_PASS, Session

# Words for things that own memory or take it. A search for one of them follows a suspicion, a search for three looks
# for whatever is there.
OWNERS = ("vector", "string", "function", "map", "shared_ptr", "unique_ptr", "make_", "deque", "list", "valarray", "any",
          "sort", "queue", "Matrix", "new", "malloc")
SEEDS_PER_SESSION = 1000  # draw k of the session with seed s gets the seed (s + 1) * 1000 + k

Next = Literal["wide search", "other step", "end"]


class Draw(BaseModel):
    task: str
    source: int  # the seed of the session it starts from
    seed: int
    next: Next


def next_step(reply: dict, jobs: dict[str, str]) -> Next:
    """reply: an assistant message."""
    calls = [c["function"] for c in reply.get("tool_calls") or []]
    if any(jobs.get(c["name"]) == "search" and sum(word in c["arguments"] for word in OWNERS) >= 3 for c in calls):
        return "wide search"
    return "end" if all(jobs.get(c["name"]) == "finish" for c in calls) else "other step"


def green_test(messages: list[dict]) -> int | None:
    """Where the result of the first check stands that passes after a change."""
    changed = False
    for k, m in enumerate(messages):
        if m["role"] == "tool":
            changed |= m["content"].startswith("changed ")
            if changed and m["content"] == TESTS_PASS:
                return k
    return None


def completion(reply: dict, model: str) -> dict:
    """A stored assistant message in the form in which the server sent it."""
    choice = {"index": 0, "finish_reason": "tool_calls" if reply.get("tool_calls") else "stop", "message": reply}
    return {"id": "", "object": "chat.completion", "created": 0, "model": model, "choices": [choice],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


def journal(session: Session, end: int) -> list:
    """What the agent's journal held when the message at end was written. It works the edits and searches out again."""
    checks = {c["id"] for m in session.messages[:end] for c in m.get("tool_calls") or []
              if session.jobs.get(c["function"]["name"]) == "check"}
    entries, count, changed = [[session.messages[:2], json.loads(session.tools)]], 0, False
    for m in session.messages[2:end + 1]:
        if m["role"] == "assistant":
            entries.append(completion(m, session.model))
        elif m.get("tool_call_id") in checks:
            count += changed  # the agent counts the checks of changed code
            entries.append([m["content"], count])
        else:
            changed |= m["content"].startswith("changed ")
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    add_endpoint_options(parser)
    parser.add_argument("--draws", type=int, default=4, help="new replies per session at most")
    parser.add_argument("--keep", type=int, default=2, help="new ends per session, then it stops drawing")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    model = endpoint(parser, args)
    args.out.mkdir(parents=True, exist_ok=True)
    log, lock = args.out / "draws.jsonl", threading.Lock()
    past = [Draw.model_validate_json(line) for line in log.read_text().splitlines()] if log.exists() else []
    starts = []
    for path in sorted(args.sessions.glob("*/session_*.json")):
        s = Session.model_validate_json(path.read_text())
        end = green_test(s.messages)
        if (end in (None, len(s.messages) - 1)  # no green test, or it took the last reply
                or s.verdict is None or s.verdict.F != 1
                or any(len(m["content"]) > MAX_RESULT_CHARS for m in s.messages[:end] if m["role"] == "tool")):
            continue
        starts.append((s, end))
    random.Random(0).shuffle(starts)  # so that every library has a part of the first ones
    starts.sort(key=lambda x: x[0].verdict.R == 1)  # first those where something is left to find

    def draw(s: Session, end: int, k: int) -> tuple[int, dict, Next]:
        seed = (s.seed + 1) * SEEDS_PER_SESSION + k
        step = sum(m["role"] == "assistant" for m in s.messages[:end])
        reply = model.respond(s.messages[:end + 1], seed, f"agent/{s.task}/{step}", args.max_tokens,
                              json.loads(s.tools)).model_dump(mode="json")
        return seed, reply, next_step(reply["choices"][0]["message"], s.jobs)

    def new_ends(s: Session, end: int) -> str:
        mine = [d for d in past if (d.task, d.source) == (s.task, s.seed)]
        kept, open_draws = min(args.keep, sum(d.next != "end" for d in mine)), range(len(mine), args.draws)
        # The first draw puts the history into the server's cache, the others share it and run at once.
        for wave in (open_draws[:1], open_draws[1:]):
            if kept >= args.keep or not wave:
                break
            with ThreadPoolExecutor(len(wave)) as pool:
                drawn = list(pool.map(lambda k: draw(s, end, k), wave))
            for seed, reply, found in sorted(drawn, key=lambda x: x[2] != "wide search"):
                if found != "end" and kept < args.keep:
                    kept += 1
                    file = args.out / s.task / f"session_{seed}.journal.jsonl"
                    file.parent.mkdir(exist_ok=True)
                    part = file.with_suffix(".part")
                    part.write_text("".join(json.dumps(entry) + "\n" for entry in [*journal(s, end), reply]))
                    part.rename(file)
                with lock, log.open("a") as f:
                    f.write(Draw(task=s.task, source=s.seed, seed=seed, next=found).model_dump_json() + "\n")
        return f"{s.task} seed {s.seed}: {kept} kept"

    with ThreadPoolExecutor(args.workers) as pool:
        for done in as_completed([pool.submit(new_ends, s, end) for s, end in starts]):
            print(done.result(), flush=True)


if __name__ == "__main__":
    main()
