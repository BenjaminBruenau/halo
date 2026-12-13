"""SFT rows from solved agent sessions on real code (realcode/agent.py). The session was held with tool names drawn for
it, so its tools and calls go into the row as they are.

    python -m competition.rtsafe.train.session_rows --sessions <dir>... --out rows.jsonl [--exclude-rules logical,...]

--own is for sessions that the model to be trained held itself with thinking on: they go into the rows with their
reasoning. With --advice they were held with that file's advice in their instructions (agent.py --advice): the row leaves
it out, so the model learns to think of it by itself. Sessions whose reasoning speaks of the advice or quotes it are
left out.
Another model's reasoning is never used. Other agents write text beside their calls instead (--talk). Half of
their sessions are written with thinking on, with that text as the reasoning, as Gemma 4 thinks before a call. The
others hold the calls alone, as Gemma 4 calls tools with thinking off. Text beside a call is no option, because the chat
templates render it behind the call's result. Calls that only got an error back are left out with that error, so a row
shows the way to the fix without the missteps in using the tools.

A session often reads more than a training row holds. Its longest tool results then lose their middle until the row fits
--max-row-chars, except the results that show the code it changed. Tool results carry no loss, so this takes context
from the model, not what it learns to write.
"""

import argparse
import json
import random
import re
from pathlib import Path

from competition.rtsafe.realcode.agent import TALK, Session
from competition.rtsafe.train.chat_rows import THINKING_SWITCH, Function, Message, ToolCall, TrainingRow

ASKED_TO_TALK = re.compile(r"\s+".join(map(re.escape, TALK.split())) + r"\s*")
LAST_THOUGHT = "The tests pass, so the work is done."  # sessions without reasoning end in their closing message
SPEAKS_OF_ADVICE = re.compile(r"\b(advice|advised|hints?|(?:was|were|been) told|system (?:prompt|message|instructions?))\b", re.I)
QUOTE_WORDS = 7  # so many words in a row from the advice are a quote of it
SHORTEST_RESULT = 400  # characters. A row that does not fit with results this short is left out


class SessionRow(TrainingRow):
    repo: str
    model: str
    thinking: bool


def own_reasoning(m: dict) -> str:
    """The reasoning a server returned with a reply, under either name that servers use."""
    return (m.get("reasoning") or m.get("reasoning_content") or "").strip()


def without_failed_calls(messages: list[dict]) -> list[dict]:
    failed = {m["tool_call_id"] for m in messages if m["role"] == "tool" and m["content"].startswith("error:")}
    out = []
    for m in messages:
        if m["role"] == "tool" and m["tool_call_id"] in failed:
            continue
        calls = [c for c in m.get("tool_calls") or [] if c["id"] not in failed]
        if m["role"] == "assistant" and m.get("tool_calls") and not calls:
            continue
        out.append(m | ({"tool_calls": calls} if calls else {}))
    return out


def shortened(text: str, limit: int) -> str:
    """text cut to about limit characters, at line ends, with a note in place of its middle."""
    if len(text) <= limit:
        return text
    head, tail = text[: limit // 2].rsplit("\n", 1)[0], text[-(limit // 2):].split("\n", 1)[-1]
    return f"{head}\n... ({text.count(chr(10)) - head.count(chr(10)) - tail.count(chr(10))} lines left out) ...\n{tail}"


def changed_code(session: Session) -> list[str]:
    """The first long line of every text the session replaced."""
    lines = []
    for m in session.messages:
        for call in m.get("tool_calls") or []:
            if session.jobs.get(call["function"]["name"]) == "edit":
                old = list(json.loads(call["function"]["arguments"]).values())[1]
                lines.append(max(str(old).splitlines() or [""], key=len).strip())
    return [line for line in lines if line]


def word_runs(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z:]+", text.lower())
    return {tuple(words[i:i + QUOTE_WORDS]) for i in range(len(words) - QUOTE_WORDS + 1)}


def mentions(session: Session, advice: str) -> bool:
    thoughts = "\n".join(own_reasoning(m) for m in session.messages)
    return bool(SPEAKS_OF_ADVICE.search(thoughts)) or not word_runs(advice).isdisjoint(word_runs(thoughts))


def without_advice(session: Session, advice: str) -> Session:
    first = session.messages[0]["content"]
    if not first.endswith(advice):
        raise ValueError(f"{session.task} seed {session.seed} was not held with this advice")
    start = {"role": "system", "content": first.removesuffix(advice).strip()}
    return session.model_copy(update={"messages": [start, *session.messages[1:]]})


def row_for(session: Session, max_chars: int, own: bool) -> SessionRow | None:
    thinking = own or random.Random(f"{session.task}/{session.seed}").random() < 0.5
    messages, changed = without_failed_calls(session.messages), changed_code(session)
    fixed = sum(len(m["content"]) + own * len(own_reasoning(m)) + len(json.dumps(m.get("tool_calls") or ""))
                for m in messages if m["role"] != "tool")
    results = [m["content"] for m in messages if m["role"] == "tool"]
    keep = [any(line in r for line in changed) for r in results]

    def size(limit: int) -> int:
        return fixed + sum(len(r if k else shortened(r, limit)) for r, k in zip(results, keep, strict=True))

    limit = max(map(len, results))
    while size(limit) > max_chars and limit > SHORTEST_RESULT:
        limit = limit * 4 // 5
    if size(limit) > max_chars:
        return None
    out = []
    for m in messages:
        content = m["content"]
        if m["role"] == "system":
            out.append(Message(role="system", content=(THINKING_SWITCH if thinking else "") + ASKED_TO_TALK.sub(
                "", content)))
        elif m["role"] == "assistant":
            calls = [ToolCall(id=c["id"], function=Function(**{k: c["function"][k] for k in ("name", "arguments")}))
                     for c in m.get("tool_calls") or []]
            thought = own_reasoning(m) if own else content.strip() if calls else LAST_THOUGHT
            out.append(Message(role="assistant", content="" if calls else content.strip(), tool_calls=calls or None,
                               reasoning_content=thought or None if thinking else None))
        elif m["role"] == "tool":
            shown = content if any(line in content for line in changed) else shortened(content, limit)
            out.append(Message(role="tool", content=shown, tool_call_id=m["tool_call_id"]))
        else:
            out.append(Message(role=m["role"], content=content))
    while out[-1].role != "assistant":  # nothing follows the last action
        out.pop()
    return SessionRow(messages=out, tools=session.tools, task=session.task, repo=session.task.split(".")[0],
                      model=session.model, thinking=thinking)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", type=Path, nargs="+", required=True)
    parser.add_argument("--exclude-rules", type=lambda s: tuple(f".{r}" for r in s.split(",")), default=())
    parser.add_argument("--leave-out", type=Path, help="ids of tasks that must never become rows, one per line")
    parser.add_argument("--own", action="store_true", help="the model to be trained held these sessions, thinking on")
    parser.add_argument("--advice", type=Path, help="the advice these sessions were held with, not for the rows")
    parser.add_argument("--max-checks", type=int, default=4, help="leave out sessions that needed more checks")
    parser.add_argument("--max-row-chars", type=int, default=37_000, help="about 2.5 characters per token")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = [p for folder in args.sessions for p in sorted(folder.glob("*/session_*.json"))]
    sessions = [Session.model_validate_json(p.read_text()) for p in paths]
    left_out = set(args.leave_out.read_text().split()) if args.leave_out else set()
    good = [s for s in sessions if s.verdict and s.verdict.solved and s.ending == "finished"
            and s.checks <= args.max_checks and not s.task.endswith(args.exclude_rules) and s.task not in left_out]
    if args.advice:
        advice = args.advice.read_text().strip()
        good = [without_advice(s, advice) for s in good if not mentions(s, advice)]
    rows = [r for s in good if (r := row_for(s, args.max_row_chars, args.own)) is not None]
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    print(f"{len(rows)} rows ({sum(r.thinking for r in rows)} with thinking) from {len(sessions)} sessions, {len(good)} "
          f"of them usable, {len(good) - len(rows)} too long")


if __name__ == "__main__":
    main()
