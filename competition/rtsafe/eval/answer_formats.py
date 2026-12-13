"""Many ways to ask for a change to given files, each with a reader for the answers: whole files or edits, the paths in
different places, as fenced blocks, tags or JSON. Training data is asked in a format drawn per task, so the model
answers in its own words, follows the format that the prompt names, and an answer that breaks it does not count.

The wording is never that of the evals' own prompts (repo_files_eval.py and kernel_eval.py)."""

import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass

from competition.rtsafe.eval.repo_files_eval import (
    DIVIDER,
    REPLACE,
    SEARCH,
    Answer,
    Edit,
    apply_edits,
    parse_edits,
    resolve_path,
)
from competition.rtsafe.eval.repo_tasks import RepoTask

Files = dict[str, str]
MAX_WHOLE_CHARS = 12_000  # longer files are only asked for as edits
SEEDS_PER_PROMPT = 2  # this many seeds in a row share a prompt, so the server's prefix cache holds it

ROLES = (
    "You are an experienced C++ developer. You fix and extend code in {project}.",
    "You help with {project}, a C++ code base. The user shows you a task and the files it concerns.",
    "Act as a C++ engineer on {project}. Change only what the task needs and keep the public API.",
    "The user works on {project} and needs a change to the C++ files below. Keep unrelated code as it is.",
    "You write careful C++ for {project}. Solve the task with a small change that keeps the existing behavior.",
)
ALONE = ("Write nothing else.", "Give no other text.", "Reply with that alone, without comments around it.")
EXPLAINED = ("Work out what is wrong first, in your answer, then give the change.",
             "Start with your analysis of the code, then give the change.",
             "Explain the cause and what you change before you give the change.")
ALONE_SHARE, EXPLAINED_SHARE = 0.15, 0.35  # of the prompts. The others leave open what stands around the change


class FormatError(ValueError):
    """The answer is not in the format the prompt asked for."""


@dataclass(frozen=True)
class Format:
    name: str
    request: str
    read: Callable[[str, Files], Files | list[Edit]]  # (the answer, the files shown) to whole new files or edits
    whole: bool
    one_file: bool = False  # the answer names no path, so it fits prompts with one file only


PATH = r"([\w./+-]+\.\w+)"
BLOCK = r"```[\w+-]*\n(.*?)^```[ \t]*$"
MARKED = rf"{SEARCH}\n(.*?)^{DIVIDER}\n(.*?)^{REPLACE}"


def _files(pattern: str) -> Callable[[str, Files], Files]:
    """Whole files, found by a pattern with the groups path and text."""
    found = re.compile(pattern, re.S | re.M)
    return lambda reply, files: dict(found.findall(reply))


def _edits(pattern: str, mark: str) -> Callable[[str, Files], list[Edit]]:
    """Edits, found by a pattern with the groups path, old and new text. Each mark must belong to an edit."""
    found = re.compile(pattern, re.S | re.M)

    def read(reply: str, files: Files) -> list[Edit]:
        edits = [Edit(path=p, search=old, replace=new) for p, old, new in found.findall(reply)]
        if len(edits) != reply.count(mark):
            raise FormatError(f"{reply.count(mark)} edits begun, {len(edits)} of them in the asked form")
        return edits

    return read


def _longest_block(reply: str, files: Files) -> Files:
    blocks = re.findall(f"^{BLOCK}", reply, re.S | re.M)
    return {next(iter(files)): max(blocks, key=len)} if blocks else {}


def _json_block(reply: str) -> object:
    block = re.search(r"^```json\n(.*?)^```", reply, re.S | re.M)
    if block is None:
        raise FormatError("no json code block")
    return json.loads(block.group(1), strict=False)


def _json_edits(reply: str, files: Files) -> list[Edit]:
    edits = _json_block(reply)
    return [Edit(path=e["file"], search=e["old"], replace=e["new"])
            for e in (edits if isinstance(edits, list) else [edits])]  # a single edit often comes without the list


FORMATS = (
    Format("block", "Answer with the full new file in a single C++ code block.", _longest_block, whole=True,
           one_file=True),
    Format("heading", "Give every changed file in full. Put its path in a heading like `### path/to/file`, followed by "
           "a code block with the file's whole text.", _files(rf"^#{{2,6}} +`?{PATH}`?[ \t]*\n+{BLOCK}"), whole=True),
    Format("bold path", "Return each file you touch completely: the path in bold, then the whole file in a code "
           "block.", _files(rf"^\*\*`?{PATH}`?:?\*\*:?[ \t]*\n+{BLOCK}"), whole=True),
    Format("info string", "Return the complete text of each changed file in its own code block whose first line is "
           "```cpp:<path>.", _files(rf"^```cpp:{PATH}[ \t]*\n(.*?)^```[ \t]*$"), whole=True),
    Format("file tag", 'Wrap the complete new text of each changed file in <file path="..."> and </file>. Use no code '
           "fences.", _files(rf'^<file path="{PATH}">\n(.*?)^</file>'), whole=True),
    Format("json files", 'Answer with one JSON object in a json code block: {"files": [{"path": "...", "content": '
           '"..."}]}. content is the whole new text of a changed file.',
           lambda reply, files: {f["path"]: f["content"] for f in _json_block(reply)["files"]}, whole=True),
    Format("search replace", "Describe the change as search and replace blocks instead of whole files. Each block names "
           f"its file on the line before the fence and looks like this:\n\npath/to/file\n```\n{SEARCH}\nlines as they "
           f"are now\n{DIVIDER}\nlines as they should be\n{REPLACE}\n```\n\nCopy the lines to search for exactly. They "
           "must be unique in the file, so add neighboring lines where needed.",
           _edits(rf"^[*`]*{PATH}[*`:]*[ \t]*\n```[\w+-]*\n{MARKED}", SEARCH), whole=False),
    Format("path in fence", "Do not repeat whole files. Give each change as a code block of its own, with the file's path as "
           f"the first line inside the block:\n\n```cpp\npath/to/file\n{SEARCH}\nthe current lines\n{DIVIDER}\nthe new "
           f"lines\n{REPLACE}\n```\n\nThe current lines must match the file exactly and appear in it once.",
           _edits(rf"^```[\w+-]*\n{PATH}[ \t]*\n{MARKED}", SEARCH), whole=False),
    Format("edit tag", 'List the changes as tags: <edit path="...">, inside it <old> with the exact current lines and '
           "<new> with their replacement, then </edit>. The old lines must occur only once in the file. Use no code "
           "fences.", _edits(rf'<edit path="{PATH}">\s*<old>\n?(.*?)</old>\s*<new>\n?(.*?)</new>\s*</edit>', "<edit "),
           whole=False),
    Format("json edits", 'Answer with a json code block that holds a list of edits: {"file": "...", "old": "...", '
           '"new": "..."}. old is text copied exactly from the file that occurs in it once, new replaces it.',
           _json_edits, whole=False),
)


def drawn_prompt(task: RepoTask, seed: int, shown: Files | None = None) -> tuple[Format, list[dict[str, str]]]:
    """A format that fits the task's files and the messages that ask for it, drawn by task and seed. shown leaves files
    out of the prompt and does not change the draw."""
    rng = random.Random(f"{task.id}/{seed // SEEDS_PER_PROMPT}")
    short = sum(map(len, task.files.values())) <= MAX_WHOLE_CHARS
    fmt = rng.choice([f for f in FORMATS if (short or not f.whole) and not (f.one_file and len(task.files) > 1)])
    role, around = rng.choice(ROLES).format(project=task.repo.replace("_", " ")), rng.random()
    request = fmt.request
    if around < ALONE_SHARE:
        request = f"{request} {rng.choice(ALONE)}"
    elif around < ALONE_SHARE + EXPLAINED_SHARE:
        request = f"{rng.choice(EXPLAINED)} {request}"
    files = "\n\n".join(f"{path}\n```cpp\n{text.rstrip()}\n```"
                        for path, text in (task.files if shown is None else shown).items())
    issue = task.issue.strip()
    if rng.random() < 0.5:
        return fmt, [{"role": "system", "content": f"{role}\n\n{request}"},
                     {"role": "user", "content": f"{files}\n\n{issue}"}]
    return fmt, [{"role": "system", "content": role}, {"role": "user", "content": f"{issue}\n\n{files}\n\n{request}"}]


def read_answer(fmt: Format, reply: str, files: Files) -> tuple[Files, list[str], list[str]]:
    """(the files after the answer, why it does not count, the paths it names that the prompt did not give). Edits apply
    all or nothing."""
    try:
        found = fmt.read(reply, files)
    except (FormatError, json.JSONDecodeError, KeyError, TypeError) as error:  # the model's text, in any shape
        return files, [f"{fmt.name}: {error}"], []
    if isinstance(found, list):
        new, errors, skipped = apply_edits(files, found)
        return (files if errors else new), errors, skipped
    paths = {path: resolve_path(path, files) for path in found}
    new = files | {paths[p]: text if text.endswith("\n") else f"{text}\n" for p, text in found.items() if paths[p]}
    skipped = [p for p, known in paths.items() if known is None]
    return new, [f"{fmt.name}: no file in the asked form"] if len(skipped) == len(paths) else [], skipped


def changed_files(task: RepoTask, answer: Answer) -> Files:
    """The task's files after an answer given as edits or in a drawn format."""
    if answer.format == "drawn":
        return read_answer(drawn_prompt(task, answer.seed)[0], answer.reply, task.files)[0]
    return apply_edits(task.files, parse_edits(answer.reply))[0]


def stated_edits(task: RepoTask, answer: Answer) -> list[Edit]:
    """The edits of an answer that counts, none if it gives whole files."""
    if answer.format == "drawn":
        found = drawn_prompt(task, answer.seed)[0].read(answer.reply, task.files)
        return found if isinstance(found, list) else []
    return parse_edits(answer.reply)
