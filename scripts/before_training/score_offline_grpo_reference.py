#!/usr/bin/env python
"""Write the KL reference's per-token log-probs into an offline-GRPO dataset, scored by a vLLM server that serves the
run's base model, for a PEFT run with ``supplied_reference_logps``.

The rows are rendered, tokenized and cut with the training run's own functions, so pass the values its config holds. The
server must serve the exact base weights: not a quantized copy, not another revision."""

import argparse
import asyncio
from functools import partial

import aiohttp
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
from halo.data.turn_markers import resolve_eos_token_ids
from halo.log import configure_cli_logging, info_logger
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from scripts.training.grpo.offline import render_offline_grpo_row

logger = info_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="JSONL with 'prompt', 'completions' and 'rewards' per row.")
    parser.add_argument("--output", required=True, help=f"JSONL written with '{REF_PER_TOKEN_LOGPS_COLUMN}' added.")
    parser.add_argument("--model_name_or_path", required=True, help="The training run's base model.")
    parser.add_argument("--max_prompt_length", type=int, required=True)
    parser.add_argument("--max_completion_length", type=int, required=True)
    parser.add_argument("--tools_field", default=None)
    parser.add_argument("--reasoning_effort_field", default=None)
    parser.add_argument("--server", default="http://localhost:8000/v1", help="The vLLM server's OpenAI-style URL.")
    parser.add_argument("--served_name", required=True, help="The base model's name on the server.")
    parser.add_argument("--concurrency", type=int, default=32, help="Requests in flight.")
    return parser.parse_args()


def completion_scores(prompt_logprobs: list[dict | None], completion_ids: list[int]) -> list[float]:
    """The completion's own log-probs from vLLM's ``prompt_logprobs`` of the whole row, one entry per token, each a map
    from token id to its scores."""
    entries = prompt_logprobs[len(prompt_logprobs) - len(completion_ids) :]
    return [entry[str(token)]["logprob"] for entry, token in zip(entries, completion_ids, strict=True)]


async def score_row(session, limit, url: str, served_name: str, prompt_ids: list[int], completion_ids: list[int]):
    # vLLM scores a prompt while it reads it; the one token it must also write is thrown away.
    request = {"model": served_name, "prompt": prompt_ids + completion_ids, "max_tokens": 1, "prompt_logprobs": 0}
    async with limit, session.post(url, json=request) as response:
        response.raise_for_status()
        (choice,) = (await response.json())["choices"]
    return completion_scores(choice["prompt_logprobs"], completion_ids)


async def score_rows(args: argparse.Namespace, rows: dict[str, list]) -> list[list[float]]:
    limit = asyncio.Semaphore(args.concurrency)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:
        score = partial(score_row, session, limit, f"{args.server}/completions", args.served_name)
        return await asyncio.gather(*map(score, rows["prompt_input_ids"], rows["completion_input_ids"]))


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    dataset = load_dataset("json", data_files=args.input, split="train")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    rendered = dataset.map(
        partial(
            render_offline_grpo_row,
            tokenizer=tokenizer,
            tools_field=args.tools_field,
            reasoning_effort_field=args.reasoning_effort_field,
        )
    )
    rows = tokenize_offline_grpo_rows(
        rendered[:],
        list(range(len(rendered))),
        processing_class=tokenizer,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        advantage_method="z_norm",  # the advantages are not written
        best_completion_emphasis=0.0,
        eos_token_ids=resolve_eos_token_ids(
            tokenizer,
            AutoConfig.from_pretrained(args.model_name_or_path),
            GenerationConfig.from_pretrained(args.model_name_or_path),
        ),
    )
    scores = asyncio.run(score_rows(args, rows))
    grouped: list[list[list[float]]] = [[] for _ in range(len(dataset))]
    for group, values in zip(rows["group_id"], scores, strict=True):
        grouped[group].append(values)
    dataset.add_column(REF_PER_TOKEN_LOGPS_COLUMN, grouped).to_json(args.output)
    logger.info(f"Scored {sum(map(len, scores))} tokens of {len(scores)} completions into {args.output}")


if __name__ == "__main__":
    main()
