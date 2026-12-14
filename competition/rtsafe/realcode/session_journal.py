"""What an agent's session got so far, on disk as it comes: every reply of the model and every result of a check, one per
line. A session that broke off goes on where it stopped when the same command runs again, so no reply is paid for twice
and no build runs twice. Its file goes away when the session is complete."""

import json
from collections import deque
from collections.abc import Callable
from pathlib import Path

type Entry = str | list["Entry"] | dict[str, "Entry"] | int | float | None


class Journal:
    def __init__(self, path: Path, start: Entry):
        """start: what the session begins with. A journal of another beginning, such as older instructions, is an error."""
        self.path = path
        self.past: deque[Entry] = deque(map(json.loads, path.read_text().splitlines()) if path.exists() else ())
        if self.once(lambda: start) != start:
            raise ValueError(f"{path} belongs to a session with other instructions or tools, move it away to start again")

    def once(self, get: Callable[[], Entry]) -> Entry:
        """The next entry: the one on disk, or what get returns, which is on disk before the session goes on."""
        if self.past:
            return self.past.popleft()
        entry = get()
        with self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        return entry
