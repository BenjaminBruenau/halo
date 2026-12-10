"""The model client the evals share: one chat completion with Gemma 4's sampling against an OpenAI-compatible server,
such as Halo's vLLM image, through the openai package (a Halo dependency, so the judged image has it)."""

import hashlib
from functools import cache

from openai import OpenAI

# Gemma 4's recommended sampling. The judges change only the model and the seed. top_k is not an OpenAI parameter:
# vLLM reads it from the extra body fields.
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
MAX_TOKENS = 8192
TIMEOUT_SECONDS = 1800


@cache
def _client(server_url: str) -> OpenAI:
    # A local vLLM server needs no key. No retries: a failed request fails the eval loudly.
    return OpenAI(base_url=server_url, api_key="EMPTY", timeout=TIMEOUT_SECONDS, max_retries=0)


def chat(server_url: str, model: str, messages: list[dict[str, str]], seed: int,
         max_tokens: int = MAX_TOKENS) -> tuple[str, str, int]:
    """Returns (reply text, finish reason, new tokens)."""
    response = _client(server_url).chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, seed=seed, temperature=SAMPLING["temperature"],
        top_p=SAMPLING["top_p"], extra_body={"top_k": SAMPLING["top_k"]})
    choice = response.choices[0]
    return choice.message.content or "", choice.finish_reason, response.usage.completion_tokens


def request_seed(seed: int, key: str) -> int:
    """A per-request sampling seed derived from the run's seed and a key such as task id and round."""
    return int.from_bytes(hashlib.sha256(f"{seed}/{key}".encode()).digest()[:4], "big") >> 1
