"""The model an ask goes to: a local server, or a paid endpoint behind datagen/budget.py's ledger and hard stop. The
scripts that can use either share these options:

    VLLM_SERVER_URL=... <script> --model <served name> [--thinking]
    <script> --model <served name> --budget <budget json> --ledger <ledger.jsonl> --stop-at-usd <usd> \\
        [--extra-body '{"reasoning_effort": "low"}']      (OPENAI_BASE_URL and OPENAI_API_KEY from an env file)
"""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI
from openai.types.chat import ChatCompletion

from competition.rtsafe.datagen.budget import Budget, BudgetConfig
from competition.rtsafe.eval.client import SAMPLING, TIMEOUT_SECONDS, Completion, chat, request, request_seed


@dataclass(frozen=True)
class Endpoint:
    model: str
    server_url: str | None
    thinking: bool
    budget: Budget | None  # None for a local server
    extra_body: dict[str, object]

    def respond(self, messages: list[dict], seed: int, key: str, max_tokens: int,
                tools: list[dict] | None = None) -> ChatCompletion:
        if self.budget is None:
            return request(self.server_url, self.model, messages, request_seed(seed, key), max_tokens, self.thinking,
                           tools)
        # Paid endpoints get Gemma's temperature and top_p but no top_k, which they refuse.
        return self.budget.chat(self.model, messages, max_tokens, SAMPLING["temperature"], SAMPLING["top_p"],
                                f"{key}/seed_{seed}", self.extra_body | ({"tools": tools} if tools else {}))

    def ask(self, messages: list[dict[str, str]], seed: int, key: str, max_tokens: int) -> Completion:
        """One answer. A paid model's reasoning is left out: training rows hold only the reasoning of the model they
        train."""
        if self.budget is None:
            return chat(self.server_url, self.model, messages, request_seed(seed, key), max_tokens, self.thinking)
        response = self.respond(messages, seed, key, max_tokens)
        choice = response.choices[0]
        return Completion(choice.message.content or "", "", choice.finish_reason, response.usage.completion_tokens)


def add_endpoint_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True)
    parser.add_argument("--thinking", action="store_true",
                        help="let Gemma 4 reason first (serve with --reasoning-parser gemma4, raise --max-tokens)")
    parser.add_argument("--server-url", default=os.environ.get("VLLM_SERVER_URL"))
    parser.add_argument("--budget", type=Path, help="a paid endpoint's budget file (prices by model, cap)")
    parser.add_argument("--ledger", type=Path, help="the paid endpoint's ledger, JSON lines")
    parser.add_argument("--stop-at-usd", type=float, help="no paid request may start that could end above this")
    parser.add_argument("--extra-body", type=json.loads, default={},
                        help="JSON of request options the OpenAI API does not name")


def endpoint(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Endpoint:
    budget = None
    if args.budget:
        if args.ledger is None or args.stop_at_usd is None:
            parser.error("a paid endpoint needs --ledger and --stop-at-usd")
        config = BudgetConfig.model_validate_json(args.budget.read_text())
        config = config.model_copy(update={"stop_at_usd": min(args.stop_at_usd, config.stop_at_usd)})
        budget = Budget(config, args.ledger, OpenAI(max_retries=5, timeout=TIMEOUT_SECONDS))
    elif not args.server_url:
        parser.error("set VLLM_SERVER_URL or pass --server-url")
    return Endpoint(args.model, args.server_url, args.thinking, budget, args.extra_body)
