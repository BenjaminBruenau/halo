"""Real-code eval with the files given, asking: one model call per real task, condition and seed, against an
OpenAI-compatible server. Answers that exist are skipped. It runs in Halo's image, which has the openai package, and
repo_files_score scores the answers.

From the repository root, with tasks exported by competition.rtsafe.eval.repo_tasks on the host:
    python -m competition.rtsafe.eval.repo_files_ask --tasks <tasks.jsonl> --model <served name> --out <dir> \\
        [--format edits]
A paid endpoint (OPENAI_BASE_URL and OPENAI_API_KEY, from an env file) goes through datagen/budget.py's ledger and
hard stop instead of a local server:
    ... --budget <budget json> --ledger <ledger.jsonl> --stop-at-usd <usd> [--extra-body '{"reasoning_effort": "low"}']
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from competition.rtsafe.datagen.budget import Budget, BudgetConfig
from competition.rtsafe.eval.client import SAMPLING, TIMEOUT_SECONDS, Completion, chat, request_seed
from competition.rtsafe.eval.repo_files_eval import EDIT_MAX_TOKENS, MAX_TOKENS, Answer, answer_diff, build_messages
from competition.rtsafe.eval.repo_tasks import RepoTask, load_exported


def paid_budget(args: argparse.Namespace) -> Budget:
    config = BudgetConfig.model_validate_json(args.budget.read_text())
    config = config.model_copy(update={"stop_at_usd": min(args.stop_at_usd, config.stop_at_usd)})
    return Budget(config, args.ledger, OpenAI(max_retries=5, timeout=TIMEOUT_SECONDS))


def ask(args: argparse.Namespace) -> None:
    tasks = load_exported(args.tasks)
    jobs = [(t, c, int(s)) for t in tasks for c in args.conditions.split(",") for s in args.seeds.split(",")
            if not (args.out / f"{t.id}/{c}/seed_{s}.json").exists()]
    if not jobs:
        return
    max_tokens = args.max_tokens or (MAX_TOKENS if args.format == "files" else EDIT_MAX_TOKENS)
    budget = paid_budget(args) if args.budget else None

    def complete(messages: list[dict[str, str]], seed: int, key: str) -> Completion:
        if budget is None:
            return chat(args.server_url, args.model, messages, request_seed(seed, key), max_tokens, args.thinking)
        # Paid endpoints get Gemma's temperature and top_p but no top_k, which they refuse.
        response = budget.chat(args.model, messages, max_tokens, SAMPLING["temperature"], SAMPLING["top_p"],
                               f"{key}/seed_{seed}", args.extra_body)
        choice = response.choices[0]
        return Completion(choice.message.content or "", "", choice.finish_reason, response.usage.completion_tokens)

    def one(job: tuple[RepoTask, str, int]) -> None:
        task, condition, seed = job
        reply, reasoning, finish_reason, tokens = complete(build_messages(task, condition, args.format), seed,
                                                           f"{task.id}/{condition}")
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
    parser.add_argument("--model", required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--conditions", default="C0,C1")
    parser.add_argument("--format", choices=("files", "edits"), default="files",
                        help="whole new files, or SEARCH/REPLACE edits that name only the changed lines")
    parser.add_argument("--max-tokens", type=int, help="new tokens per answer (default: the format's limit)")
    parser.add_argument("--thinking", action="store_true",
                        help="let Gemma 4 reason first (serve with --reasoning-parser gemma4, raise --max-tokens)")
    parser.add_argument("--server-url", default=os.environ.get("VLLM_SERVER_URL"))
    parser.add_argument("--workers", type=int, default=8, help="requests in flight. Each one holds a long prompt")
    parser.add_argument("--budget", type=Path, help="a paid endpoint's budget file (prices by model, cap)")
    parser.add_argument("--ledger", type=Path, help="the paid endpoint's ledger, JSON lines")
    parser.add_argument("--stop-at-usd", type=float, help="no paid request may start that could end above this")
    parser.add_argument("--extra-body", type=json.loads, help="JSON of request options the OpenAI API does not name")
    args = parser.parse_args()
    if args.budget and (args.ledger is None or args.stop_at_usd is None):
        parser.error("a paid endpoint needs --ledger and --stop-at-usd")
    if not args.budget and not args.server_url:
        parser.error("set VLLM_SERVER_URL or pass --server-url")
    ask(args)


if __name__ == "__main__":
    main()
