"""The model client the evals share: one chat completion with Gemma 4's sampling against an OpenAI-compatible server,
such as Halo's vLLM image, through the openai package (a Halo dependency, so the judged image has it)."""

import hashlib
from functools import cache
from typing import NamedTuple

from openai import OpenAI

# Gemma 4's recommended sampling. The judges change only the model and the seed. top_k is not an OpenAI parameter:
# vLLM reads it from the extra body fields.
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
MAX_TOKENS = 8192
TIMEOUT_SECONDS = 1800


class Completion(NamedTuple):
    reply: str
    reasoning: str  # what the model thought before the reply, empty without thinking
    finish_reason: str
    tokens: int  # new tokens, reasoning included


@cache
def _client(server_url: str) -> OpenAI:
    # A local vLLM server needs no key. No retries: a failed request fails the eval loudly.
    return OpenAI(base_url=server_url, api_key="EMPTY", timeout=TIMEOUT_SECONDS, max_retries=0)


def chat(server_url: str, model: str, messages: list[dict[str, str]], seed: int,
         max_tokens: int = MAX_TOKENS, thinking: bool = False) -> Completion:
    """One answer. With thinking, Gemma 4 reasons before it replies, and the server needs vLLM's reasoning parser
    (--reasoning-parser gemma4), or the reasoning stays in the reply."""
    response = _client(server_url).chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, seed=seed, temperature=SAMPLING["temperature"],
        top_p=SAMPLING["top_p"],
        extra_body={"top_k": SAMPLING["top_k"], "chat_template_kwargs": {"enable_thinking": thinking}})
    choice = response.choices[0]
    # vLLM returns the reasoning in a field the OpenAI API does not have.
    reasoning = choice.message.model_extra.get("reasoning") or ""
    return Completion(choice.message.content or "", reasoning, choice.finish_reason, response.usage.completion_tokens)


def request_seed(seed: int, key: str) -> int:
    """A per-request sampling seed derived from the run's seed and a key such as task id and round."""
    return int.from_bytes(hashlib.sha256(f"{seed}/{key}".encode()).digest()[:4], "big") >> 1
