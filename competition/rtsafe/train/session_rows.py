"""SFT rows from solved agent sessions on real code (realcode/agent.py). The session was held with tool names drawn for
it, so its tools and calls go into the row as they are.

    python -m competition.rtsafe.train.session_rows --sessions <dir>... --out rows.jsonl [--exclude-rules logical,...]

--own is for sessions that the model to be trained held itself with thinking on: they go into the rows with their
reasoning. With --advice they were held with that file's advice in their instructions (agent.py --advice): the row leaves
it out, so the model learns to think of it by itself. With --coach and --early the same holds for the words that their
clean checks and an early result ended in. Sentences of the reasoning that speak of these words or quote them are cut
out, and a session that lives on them is left out.
Another model's reasoning is never used. Other agents write text beside their calls instead (--talk). Half of
their sessions are written with thinking on, with that text as the reasoning, as Gemma 4 thinks before a call. The
others hold the calls alone, as Gemma 4 calls tools with thinking off. Text beside a call is no option, because the chat
templates render it behind the call's result. Calls that only got an error back are left out with that error, so a row
shows the way to the fix without the missteps in using the tools. If the next reply makes the same change rightly, it
keeps the reasoning of the first try, which speaks of the code and not of the error.

A session often reads more than a training row holds. Its longest tool results then lose their middle until the row fits
--max-row-chars, except the results that show the code it changed. Tool results carry no loss, so this takes context
from the model, not what it learns to write.

--whole takes none of these steps. A row then shows every call, error and result just as the model saw them, so its
reasoning always fits what came before. A session that such a row could not show is left out.
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from competition.rtsafe.realcode.agent import TALK, Session, advice_for
from competition.rtsafe.train.chat_rows import THINKING_SWITCH, Function, Message, ToolCall, TrainingRow

ASKED_TO_TALK = re.compile(r"\s+".join(map(re.escape, TALK.split())) + r"\s*")
LAST_THOUGHT = "The tests pass, so the work is done."  # sessions without reasoning end in their closing message
SPEAKS_OF_ADVICE = re.compile(r"\b(advice|advised|hints?|private note|(?:the|this) note (?:says?|asks?|mentions?|tells?|lists?)|"
                              r"(?:was|were|been) told|remind(?:er|ed|s)?|(?:as|was) instructed|(?:the|these|your|my) instructions?|system (?:prompt|message|instructions?))\b", re.I)
# The help as something given: as instructions, as words of the prompt or as its numbered steps. The thought goes on from
# there over many sentences, so such a session is left out.
TREATS_HELP_AS_GIVEN = re.compile(r"\b(?:provided|internal|prompt) instructions?\b|\bthe prompt (?:suggests|mentions)\b|"
                                  r"\bas the prompt says\b|^\W*(?:step )?(?:one|two|three|four|five|six):", re.I | re.M)
QUOTE_WORDS = 7  # so many words in a row from the advice are a quote of it
MOST_CUT = 0.25  # of a session's reasoning
SENTENCE = re.compile(r"[^\n]*?(?:[.!?:](?=\s)|\n+|\Z)\s*")
ALTERNATIVES = re.compile(r"\S*\|\S*")  # a search expression is a tool's input, not a sentence of the advice
FILE_NAME = re.compile(r"[\w./-]+\.\w+")  # both may list the same files without one quoting the other
SHORTEST_RESULT = 400  # characters. A row that does not fit with results this short is left out


class SessionRow(TrainingRow):
    repo: str
    model: str
    thinking: bool


def own_reasoning(m: dict) -> str:
    """The reasoning a server returned with a reply, under either name that servers use."""
    return (m.get("reasoning") or m.get("reasoning_content") or "").strip()


def targets(m: dict) -> set[str]:
    """The tools a reply calls and the files it names."""
    found = set()
    for call in m["tool_calls"]:
        found.add(call["function"]["name"])
        try:
            arguments = json.loads(call["function"]["arguments"])
        except json.JSONDecodeError:  # written wrongly by the model
            continue
        found |= {v for v in arguments.values() if isinstance(v, str) and FILE_NAME.fullmatch(v)}
    return found


def without_failed_calls(messages: list[dict]) -> list[dict]:
    failed = {m["tool_call_id"] for m in messages if m["role"] == "tool" and m["content"].startswith("error:")}
    out, first_try = [], None
    for m in messages:
        if m["role"] == "tool" and m["tool_call_id"] in failed:
            continue
        calls = [c for c in m.get("tool_calls") or [] if c["id"] not in failed]
        if m["role"] == "assistant" and m.get("tool_calls") and not calls:
            first_try = first_try or m
            continue
        kept = m | ({"tool_calls": calls} if calls else {})
        if first_try and calls and targets(first_try) == targets(kept):
            kept |= {"reasoning": own_reasoning(first_try), "content": first_try["content"]}
        out.append(kept)
        first_try = None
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
    words = re.findall(r"[a-z:]+", FILE_NAME.sub(" ", ALTERNATIVES.sub(" ", text)).lower())
    return {tuple(words[i:i + QUOTE_WORDS]) for i in range(len(words) - QUOTE_WORDS + 1)}


def without_quotes(session: Session, advice: str) -> Session | None:
    """session without the sentences that speak of the advice or quote it. None if too much of its reasoning goes or if it
    takes the advice for a part of the task."""
    runs, before, after, messages = word_runs(advice), 0, 0, []
    for m in session.messages:
        thought = own_reasoning(m)
        if TREATS_HELP_AS_GIVEN.search(thought):
            return None
        kept = "".join(x for x in SENTENCE.findall(thought) if not SPEAKS_OF_ADVICE.search(x) and word_runs(x).isdisjoint(runs))
        if not word_runs(kept).isdisjoint(runs):  # a quote over several sentences
            return None
        before, after = before + len(thought), after + len(kept)
        messages.append(m | {"reasoning": kept.strip()} if thought else m)
    return session.model_copy(update={"messages": messages}) if after >= (1 - MOST_CUT) * before else None


def without_words(session: Session, words: str) -> Session:
    """session without the private words that results end in."""
    messages = [m | {"content": m["content"].removesuffix(words).strip()} if m["role"] == "tool" else m
                for m in session.messages]
    return session.model_copy(update={"messages": messages})


def without_advice(session: Session, advice: str) -> Session:
    first = session.messages[0]["content"]
    if not first.endswith(advice):
        raise ValueError(f"{session.task} seed {session.seed} was not held with this advice")
    start = {"role": "system", "content": first.removesuffix(advice).strip()}
    return session.model_copy(update={"messages": [start, *session.messages[1:]]})


def fits_whole(session: Session, max_chars: int, most_failed: int) -> bool:
    """Whether a row can show the session as it was: short enough, few failed calls, no text beside a call."""
    failed = sum(m["role"] == "tool" and m["content"].startswith("error:") for m in session.messages)
    beside = any(m.get("tool_calls") and m["content"].strip() for m in session.messages)
    size = sum(len(m["content"]) + len(own_reasoning(m)) + len(json.dumps(m.get("tool_calls") or ""))
               for m in session.messages)
    return failed <= most_failed and not beside and size <= max_chars


def whole_row(session: Session) -> SessionRow:
    """The session as it was, with thinking on."""
    out = []
    for m in session.messages:
        calls = [ToolCall(id=c["id"], function=Function(**{k: c["function"][k] for k in ("name", "arguments")}))
                 for c in m.get("tool_calls") or []]
        switch = THINKING_SWITCH if m["role"] == "system" else ""
        out.append(Message(role=m["role"], content=switch + m["content"], tool_calls=calls or None,
                           tool_call_id=m.get("tool_call_id"), reasoning_content=own_reasoning(m) or None))
    return SessionRow(messages=out, tools=session.tools, task=session.task, repo=session.task.split(".")[0],
                      model=session.model, thinking=True)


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
    parser.add_argument("--advice", type=Path, help="the advice these sessions were held with (agent.py --advice), not for the rows")
    parser.add_argument("--coach", type=Path, help="the words their clean checks ended in (agent.py --coach), not for the rows")
    parser.add_argument("--early", type=Path, help="the words an early result ended in (agent.py --early), not for the rows")
    parser.add_argument("--whole", type=int, metavar="FAILED", help="rows show sessions just as they were. Sessions with "
                        "more than FAILED failed calls are left out. Only with --own and without private words")
    parser.add_argument("--per-task", type=int, default=10**9, help="so many drawn sessions of one task at most")
    parser.add_argument("--max-checks", type=int, default=4, help="leave out sessions that needed more checks")
    parser.add_argument("--max-row-chars", type=int, default=37_000, help="about 2.5 characters per token")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.whole is not None and (not args.own or args.advice or args.coach or args.early):
        parser.error("--whole needs --own and sessions that were held without private words")
    paths = [p for folder in args.sessions for p in sorted(folder.glob("*/session_*.json"))]
    sessions = [Session.model_validate_json(p.read_text()) for p in paths]
    left_out = set(args.leave_out.read_text().split()) if args.leave_out else set()
    good = [s for s in sessions if s.verdict and s.verdict.solved and s.ending == "finished"
            and s.checks <= args.max_checks and not s.task.endswith(args.exclude_rules) and s.task not in left_out]
    if args.advice:
        good = [without_advice(s, advice_for(args.advice, s.task)) for s in good]
        good = [cut for s in good if (cut := without_quotes(s, advice_for(args.advice, s.task)))]
    for words in (advice_for(file, "") for file in (args.coach, args.early) if file):
        good = [cut for s in good if (cut := without_quotes(without_words(s, words), words))]
    if args.whole is not None:
        good = [s for s in good if fits_whole(s, args.max_row_chars, args.whole)]
    random.Random(0).shuffle(good)
    rows, kept = [], Counter()
    for s in good:
        if kept[s.task] >= args.per_task:
            continue
        row = whole_row(s) if args.whole is not None else row_for(s, args.max_row_chars, args.own)
        if row is not None:
            rows.append(row)
            kept[s.task] += 1
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    print(f"{len(rows)} rows ({sum(r.thinking for r in rows)} with thinking) of {len(kept)} tasks from {len(sessions)} "
          f"sessions, {len(good)} of them usable, the others too long or more than --per-task")


if __name__ == "__main__":
    main()
