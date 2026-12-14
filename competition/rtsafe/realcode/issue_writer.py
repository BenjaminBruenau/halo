"""User-style bug reports for real-code tasks that have no issue of their own (mutation tasks, and history changes that
link no issue). A paid model sees only <task>/evidence.md (issue_evidence.py: compiler errors or failed checks with
their test code), never the library's code, the reference or the task's metadata. A report that names a test, points
at a line of a non-test file or uses an identifier that only the reference's changed lines hold gets one retry with
the reasons, then the task keeps no report. Each task's attempts are saved in <task>/report.json as they finish, so a
rerun skips tasks already done. The accepted text goes to <task>/report.md.

In Halo's image, with the paid endpoint's env file (docker --env-file), from the repository root:
    python -m competition.rtsafe.realcode.issue_writer --budget <budget json> --ledger <ledger.jsonl> \
        --stop-at-usd <usd> --model <deployment> <task dir>...
"""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

from competition.rtsafe.datagen.budget import Budget, BudgetConfig, BudgetExhausted
from competition.rtsafe.realcode.issue_evidence import is_test_file

ATTEMPTS = 3
MAX_TOKENS = 2048
TIMEOUT_SECONDS = 600
MIN_WORDS, MAX_WORDS = 40, 300
MAX_CODE_LINES = 15
SYSTEM = """You write bug reports for a C++ library, the way a user of the library writes them on its issue tracker.
You get what the user saw: the compiler errors of a build, or the failed checks of the project's tests, with the test
code around each one. You do not get the library's code and you do not know the cause.

Write the report in Markdown: a title line of plain words after "# ", then 3 to 8 sentences.
- Say what the user called and with which inputs, what they expected and what happened instead. Use the numbers from
  the output where they matter.
- If the build fails because the test code calls a function or constructor that does not exist, write a feature
  request: what the missing function or constructor should take and do, as the test code uses it.
- If the build fails inside the library's own files, say what fails to build and quote each distinct error message.
- Use only facts and names from what you got. Do not invent values, sizes, calls or setup that the output and the
  test code do not show. A short code snippet of at most 10 lines is fine if it uses only calls from the test code. If
  you got no test code, write no code.
- Do not name tests, test files, test macros or test frameworks. Do not guess at the cause or the fix, and do not point
  at a line of the library.
- Plain words. No greeting and no sign-off."""
IDENTIFIER = re.compile(r"\b[A-Za-z_]\w*\b")
# Names a report's code may use without the evidence showing them: C++ keywords and common standard names.
COMMON_NAMES = {
    "auto", "bool", "char", "const", "double", "else", "false", "float", "for", "if", "int", "long", "nullptr", "return",
    "short", "signed", "size_t", "static_cast", "std", "true", "unsigned", "void", "vector", "string", "array",
    "expected", "got", "Eigen", "VectorXd", "MatrixXd", "Zero",
}
LINE_REFERENCE = re.compile(r"\bline\s+\d+|\b[\w/.-]+\.(?:h|hh|hpp|hxx|c|cc|cpp|cxx):\d+", re.I)


class Attempt(BaseModel):
    text: str
    finish_reason: str
    problems: list[str]


class Report(BaseModel):
    model: str
    attempts: list[Attempt]
    accepted: bool


def gold_only_identifiers(task: Path, evidence: str) -> set[str]:
    """Identifiers on the reference's added lines that the evidence never shows: a report can only know them from
    the fix or from the library's code, so they must not appear in it."""
    added = [line[1:] for line in (task / "reference.diff").read_text().splitlines() if line.startswith("+")]
    shown = set(IDENTIFIER.findall(evidence))
    return {
        name
        for line in added
        if not line.startswith("++")
        for name in IDENTIFIER.findall(line)
        if name not in shown and ("_" in name or any(c.isupper() for c in name[1:]) or len(name) >= 8)
    }


def problems_of(text: str, task: Path, evidence: str, tests: list[str]) -> list[str]:
    found = []
    words = len(text.split())
    if not text.startswith("# "):
        found.append('the report must start with a title line that begins with "# "')
    if not MIN_WORDS <= words <= MAX_WORDS:
        found.append(f"the report has {words} words, it must have {MIN_WORDS} to {MAX_WORDS}")
    code_lines = sum(len(block.splitlines()) for block in re.findall(r"```.*?```", text, re.S))
    if code_lines > MAX_CODE_LINES:
        found.append(f"the code in the report has {code_lines} lines, at most {MAX_CODE_LINES} are allowed")
    for ref in LINE_REFERENCE.findall(text):
        path = ref.split(":")[0]
        if not is_test_file(path) and not (ref in evidence and "The build fails" in evidence):
            found.append(f"the report points at a line of the library ({ref})")
    if text.startswith('# "'):
        found.append("the title must be plain words, not a quote")
    code = " ".join(re.findall(r"```.*?```|`[^`\n]+`", text, re.S))
    code = re.sub(r"//[^\n]*", "", re.sub(r"```\w*", "", code))
    invented = sorted({n for n in IDENTIFIER.findall(code) if n not in evidence and n not in COMMON_NAMES})
    if invented:
        found.append(
            f"the report's code uses names that the output and the test code do not show: {', '.join(invented)}"
        )
    for name in tests:
        if name in text or name.split(".")[-1] in text:
            found.append(f"the report names the test {name}")
    leaked = sorted(n for n in gold_only_identifiers(task, evidence) if re.search(rf"\b{re.escape(n)}\b", text))
    if leaked:
        found.append(f"the report uses names the evidence does not show: {', '.join(leaked)}")
    return found


def failed_test_names(evidence: str) -> list[str]:
    m = re.search(r"these tests fail: (.*)\.\n", evidence)
    return [n.strip() for n in m.group(1).split(",")] if m and m.group(1) != "some tests" else []


def write_report(task: Path, budget: Budget, model: str) -> str:
    saved = task / "report.json"
    if saved.exists():
        return "done before"
    evidence = (task / "evidence.md").read_text()
    tests = failed_test_names(evidence)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"What the user saw:\n\n{evidence}"},
    ]
    attempts: list[Attempt] = []
    for _ in range(ATTEMPTS):
        response = budget.chat(model, messages, MAX_TOKENS, 0.6, 0.95, f"issue-report/{task.name}")
        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        problems = problems_of(text, task, evidence, tests)
        if choice.finish_reason != "stop":
            problems.append(f"the reply was cut off ({choice.finish_reason})")
        attempts.append(Attempt(text=text, finish_reason=choice.finish_reason, problems=problems))
        if not problems:
            break
        messages += [
            {"role": "assistant", "content": text},
            {"role": "user", "content": "Rewrite the report. Problems: " + "; ".join(problems) + "."},
        ]
    report = Report(model=model, attempts=attempts, accepted=not attempts[-1].problems)
    if report.accepted:
        (task / "report.md").write_text(attempts[-1].text + "\n")
    saved.write_text(report.model_dump_json(indent=2) + "\n")
    return "accepted" if report.accepted else "rejected"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budget", type=Path, required=True, help="the paid endpoint's budget file")
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--stop-at-usd", type=float, required=True)
    parser.add_argument("--model", required=True, help="the deployment name, priced in the budget file")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("tasks", type=Path, nargs="+")
    args = parser.parse_args()
    config = BudgetConfig.model_validate_json(args.budget.read_text())
    config = config.model_copy(update={"stop_at_usd": min(args.stop_at_usd, config.stop_at_usd)})
    budget = Budget(config, args.ledger, OpenAI(max_retries=5, timeout=TIMEOUT_SECONDS))
    tasks = [t for t in args.tasks if (t / "evidence.md").exists()]

    def one(task: Path) -> str:
        try:
            return write_report(task, budget, args.model)
        except BudgetExhausted as stop:  # the run ends cleanly at the stop, a rerun with a higher stop resumes it
            return f"stopped: {stop}"

    with ThreadPoolExecutor(args.workers) as pool:
        outcomes = list(pool.map(one, tasks))
    kinds = [o.split(":")[0] for o in outcomes]
    counts = {k: kinds.count(k) for k in dict.fromkeys(kinds)}
    print(f"{len(tasks)} tasks, spent {budget.spent:.4f} USD in the ledger: {counts}")  # noqa: T201


if __name__ == "__main__":
    main()
