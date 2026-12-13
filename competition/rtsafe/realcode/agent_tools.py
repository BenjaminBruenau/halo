"""The tools of the coding agent (agent.py) as a model sees them. Every agent harness gives its tools other names and
arguments, so a model trained on one set of names learns that harness. Training sessions therefore draw the names per
session, and the fixed set is for evals."""

import random
from dataclasses import dataclass, field
from typing import Literal

MAX_VIEW_LINES = 250
MAX_MATCHES = 60

# Names that harnesses give the same tool or argument.
SEARCH_NAMES = ("search_code", "grep", "find_in_files", "search_files", "code_search")
READ_NAMES = ("read_file", "open_file", "view_file", "cat_file", "get_file")
REPLACE_NAMES = ("str_replace", "replace_in_file", "edit_file", "apply_edit", "update_file")
CHECK_NAMES = ("run_tests", "build_and_test", "check", "execute_tests", "compile_and_test")
FINISH_NAMES = ("finish", "done", "complete_task", "task_done", None, None)  # None: a plain reply ends the work
PATH_ARGS = ("path", "file_path", "filename", "file")
LINE_ARGS = (("start_line", "end_line"), ("line_start", "line_end"), ("from_line", "to_line"))
EDIT_ARGS = (("old_string", "new_string"), ("old_str", "new_str"), ("search", "replace"), ("target", "replacement"),
             ("before", "after"))
SUMMARY_ARGS = ("summary", "message", "result")
PATTERN_ARGS = ("pattern", "query", "expression")

Job = Literal["search", "view", "edit", "check", "finish"]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: dict[str, tuple[Literal["string", "integer"], str]] = field(default_factory=dict)
    optional: tuple[str, ...] = ()

    def declaration(self) -> dict[str, str | dict]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": {
                "type": "object", "properties": {k: {"type": kind, "description": d} for k, (kind, d) in
                                                 self.params.items()},
                "required": [k for k in self.params if k not in self.optional]}}}


@dataclass(frozen=True)
class Toolbox:
    """The names one session's tools and their arguments go by."""

    search: str
    view: str
    edit: str
    check: str
    finish: str | None  # None: a plain reply ends the work
    pattern: str
    path: str
    lines: tuple[str, str]
    old_new: tuple[str, str]
    summary: str

    @property
    def jobs(self) -> dict[str, Job]:
        names: dict[str, Job] = {self.search: "search", self.view: "view", self.edit: "edit", self.check: "check"}
        return names | ({self.finish: "finish"} if self.finish else {})

    def declarations(self, measures: bool) -> list[dict[str, str | dict]]:
        """measures: the check measures the real-time loops. One that only runs the tests must not claim it, or its clean
        answer reads as proof that the code is real-time safe."""
        check = "Build the repository as it is now and run its tests."
        if measures:
            check = ("Build the repository as it is now, run its tests and measure the real-time loops. Before your "
                     "first change it shows what is wrong.")
        path = {self.path: ("string", "Path from the repository's root.")}
        old, new = self.old_new
        tools = [
            Tool(self.search, f"Find lines that match a regular expression, at most {MAX_MATCHES}.",
                 {self.pattern: ("string", "The regular expression."),
                  self.path: ("string", "A file or folder to search in. The whole repository if left out.")},
                 (self.path,)),
            Tool(self.view, f"Show a file, at most {MAX_VIEW_LINES} lines, each with its number and a tab in front, or "
                 "list a folder.",
                 path | {self.lines[0]: ("integer", "First line to show."),
                         self.lines[1]: ("integer", "Last line to show.")}, self.lines),
            Tool(self.edit, "Replace one piece of text in a file.",
                 path | {old: ("string", "The exact text to replace, indentation included. It must occur once."),
                         new: ("string", "The text to put in its place.")}),
            Tool(self.check, check),
        ]
        if self.finish:
            tools.append(Tool(self.finish, "End the work. Run the check on your last change first.",
                              {self.summary: ("string", "What was wrong and what you changed, in a few words.")}))
        return [t.declaration() for t in tools]


FIXED_TOOLS = Toolbox("search", "view", "edit", "test", "submit", "regex", "path", ("start", "end"), ("old", "new"),
                      "note")


def draw_tools(rng: random.Random) -> Toolbox:
    return Toolbox(
        search=rng.choice(SEARCH_NAMES), view=rng.choice(READ_NAMES), edit=rng.choice(REPLACE_NAMES),
        check=rng.choice(CHECK_NAMES), finish=rng.choice(FINISH_NAMES), pattern=rng.choice(PATTERN_ARGS),
        path=rng.choice(PATH_ARGS), lines=rng.choice(LINE_ARGS), old_new=rng.choice(EDIT_ARGS),
        summary=rng.choice(SUMMARY_ARGS))
