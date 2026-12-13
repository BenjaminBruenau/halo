"""Real-code eval with the files given, asking: one model call per real task, condition and seed, against an
OpenAI-compatible server. Answers that exist are skipped. It runs in Halo's image, which has the openai package, and
repo_files_score scores the answers.

From the repository root, with tasks exported by competition.rtsafe.eval.repo_tasks on the host:
    python -m competition.rtsafe.eval.repo_files_ask --tasks <tasks.jsonl> --model <served name> --out <dir> \\
        [--format edits]
endpoint.py names the options for a paid endpoint.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from competition.rtsafe.eval.answer_formats import drawn_prompt, read_answer
from competition.rtsafe.eval.endpoint import Endpoint, add_endpoint_options, endpoint
from competition.rtsafe.eval.repo_files_eval import (
    EDIT_MAX_TOKENS,
    MAX_TOKENS,
    Answer,
    answer_diff,
    build_messages,
    files_diff,
)
from competition.rtsafe.eval.repo_tasks import RepoTask, load_exported


def ask(args: argparse.Namespace, model: Endpoint) -> None:
    tasks = load_exported(args.tasks)
    jobs = [(t, c, int(s)) for t in tasks for c in args.conditions.split(",") for s in args.seeds.split(",")
            if not (args.out / f"{t.id}/{c}/seed_{s}.json").exists()]
    if not jobs:
        return
    max_tokens = args.max_tokens or (MAX_TOKENS if args.format == "files" else EDIT_MAX_TOKENS)

    def one(job: tuple[RepoTask, str, int]) -> None:
        task, condition, seed = job
        drawn, messages = drawn_prompt(task, seed) if args.format == "drawn" else (
            None, build_messages(task, condition, args.format))
        reply, reasoning, finish_reason, tokens = model.ask(messages, seed, f"{task.id}/{condition}", max_tokens)
        if drawn:
            new, errors, skipped = read_answer(drawn, reply, task.files)
            changed, diff = files_diff(task, new)
        else:
            changed, diff, errors, skipped = answer_diff(task, reply, args.format)
        answer = Answer(task=task.id, condition=condition, seed=seed, reply=reply, reasoning=reasoning,
                        finish_reason=finish_reason, completion_tokens=tokens, changed=changed, diff=diff,
                        format=args.format, edit_errors=errors, skipped_paths=skipped)
        out = args.out / answer.path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(answer.model_dump_json(indent=1))
        print(f"{task.id} {condition} seed {seed}: changed {len(changed)} files, {tokens} tokens"
              + (f", edits failed: {'; '.join(errors)}" if errors else ""), flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, jobs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True, help="tasks exported by repo_tasks, JSON lines")
    parser.add_argument("--out", type=Path, required=True)
    add_endpoint_options(parser)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--conditions", default="C0,C1")
    parser.add_argument("--format", choices=("files", "edits", "drawn"), default="files",
                        help="whole new files, SEARCH/REPLACE edits that name only the changed lines, or a format "
                             "drawn per task and seed, for training data (conditions do not apply)")
    parser.add_argument("--max-tokens", type=int, help="new tokens per answer (default: the format's limit)")
    parser.add_argument("--workers", type=int, default=8, help="requests in flight. Each one holds a long prompt")
    args = parser.parse_args()
    ask(args, endpoint(parser, args))


if __name__ == "__main__":
    main()
