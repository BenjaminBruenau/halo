"""Spending on a paid OpenAI-compatible endpoint (the task generator's Azure AI Foundry models), with a hard stop.

Every response's token counts and price go into a JSON-lines ledger, which survives restarts: a new process starts
from the total already spent. Before a request is sent, its worst case (the whole prompt uncached, every allowed output
token) is reserved, so requests in flight can never push the total past stop_at_usd. The openai client retries server
errors itself. A request refused for the deployment's per-minute token limit waits for the next minute (chat()). A
failed attempt is normally not billed, so the ledger records responses only, and Azure's cost view stays the
reference."""

import json
import random
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from openai import OpenAI, RateLimitError
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

# A conservative character count per token for the reservation, so the estimate stays above the real prompt.
CHARS_PER_TOKEN = 3
# A deployment's token limit renews every 60 s (Azure's x-ratelimit-renewalperiod-tokens). The openai client's own
# backoff spans only about 15 s over its retries when Azure sends no Retry-After header, so chat() waits a whole
# period after a rate-limit refusal, with jitter so that waiting workers do not all come back at once.
RATE_LIMIT_PERIOD_SECONDS = 60
RATE_LIMIT_ATTEMPTS = 10

Reply = TypeVar("Reply")


class Price(BaseModel):
    """US dollars per million tokens."""

    input: float
    cached: float
    output: float


class BudgetConfig(BaseModel):
    cap_usd: float      # what the user allows in total
    stop_at_usd: float  # no request may start that could end above this
    prices: dict[str, Price]  # by served model name


class LedgerEntry(BaseModel):
    time: str
    model: str
    purpose: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int  # reasoning tokens included: they are billed as output
    usd: float


class BudgetExhausted(RuntimeError):
    pass


def cached_tokens(usage: CompletionUsage) -> int:
    details = usage.prompt_tokens_details
    return 0 if details is None or details.cached_tokens is None else details.cached_tokens


def cost(price: Price, usage: CompletionUsage) -> float:
    cached = cached_tokens(usage)
    uncached = usage.prompt_tokens - cached
    return (uncached * price.input + cached * price.cached + usage.completion_tokens * price.output) / 1e6


class Budget:
    """Thread-safe: generator workers share one instance."""

    def __init__(self, config: BudgetConfig, ledger: Path, client: OpenAI | None = None) -> None:
        """client is the one chat() asks. run() takes a request to any provider."""
        if config.stop_at_usd > config.cap_usd:
            raise ValueError(f"stop_at_usd {config.stop_at_usd} exceeds cap_usd {config.cap_usd}")
        self.config = config
        self.ledger = ledger
        self.client = client
        self._lock = threading.Lock()
        self._reserved = 0.0
        lines = ledger.read_text().splitlines() if ledger.exists() else []
        self.spent = sum(LedgerEntry.model_validate_json(line).usd for line in lines)

    def chat(self, model: str, messages: list[dict[str, str]], max_tokens: int, temperature: float, top_p: float,
             purpose: str, extra_body: dict[str, object] | None = None) -> ChatCompletion:
        """One paid completion. extra_body carries options the OpenAI API does not name, such as a model's thinking
        switch."""
        def send() -> ChatCompletion:
            for attempt in range(1, RATE_LIMIT_ATTEMPTS + 1):
                try:
                    return self.client.chat.completions.create(
                        model=model, messages=messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                        extra_body=extra_body)
                except RateLimitError:
                    if attempt == RATE_LIMIT_ATTEMPTS:
                        raise
                    time.sleep(RATE_LIMIT_PERIOD_SECONDS * (1 + random.random() / 2))

        return self.run(model, purpose, len(json.dumps(messages)), max_tokens, send, lambda response: response.usage)

    def run(self, model: str, purpose: str, prompt_chars: int, max_tokens: int, send: Callable[[], Reply],
            usage_of: Callable[[Reply], CompletionUsage]) -> Reply:
        """Send one paid request and put its price into the ledger. Raises BudgetExhausted before sending when its worst
        case could cross stop_at_usd."""
        price = self.config.prices[model]
        prompt_estimate = prompt_chars // CHARS_PER_TOKEN
        worst = cost(price, CompletionUsage(prompt_tokens=prompt_estimate, completion_tokens=max_tokens,
                                            total_tokens=prompt_estimate + max_tokens))
        with self._lock:
            if self.spent + self._reserved + worst > self.config.stop_at_usd:
                raise BudgetExhausted(f"spent {self.spent:.4f} USD, reserved {self._reserved:.4f} USD, next request "
                                      f"up to {worst:.4f} USD, stop at {self.config.stop_at_usd} USD")
            self._reserved += worst
        try:
            response = send()
        finally:
            with self._lock:
                self._reserved -= worst
        usage = usage_of(response)
        entry = LedgerEntry(time=datetime.now().isoformat(timespec="seconds"), model=model, purpose=purpose,
                            prompt_tokens=usage.prompt_tokens, cached_tokens=cached_tokens(usage),
                            completion_tokens=usage.completion_tokens, usd=cost(price, usage))
        with self._lock:
            self.spent += entry.usd
            with self.ledger.open("a") as f:
                f.write(entry.model_dump_json() + "\n")
        return response
