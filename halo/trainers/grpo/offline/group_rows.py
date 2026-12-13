"""Offline GRPO's dataset rows: each stored ``(prompt, completions, rewards)`` group becomes one tokenized training
row per completion, carrying its group-relative advantage and which of its tokens train (all but the tool and user
turns of a multi-turn completion). An image run's rows also carry the group's images, its rendered prompt and a hash
of those images."""

import hashlib
import logging
import math
from collections.abc import Iterator
from functools import partial
from typing import Any

from datasets import Features, Sequence, Value
from datasets import Image as ImageFeature
from PIL import Image

from halo.data.chat_render import lacks_emitted_bos
from halo.data.collators.offline_grpo import (
    ASSISTANT_SPANS_COLUMN,
    COMPLETION_LOSS_MASK_COLUMN,
    IMAGE_DIGEST_COLUMN,
    PROMPT_TEXT_COLUMN,
    REF_PER_TOKEN_LOGPS_COLUMN,
)
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import (
    assistant_spans,
    assistant_token_masks,
    render_prompt_completions,
    tokenize_completions_alone,
    tokenize_prompt_completions,
)
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_detection import VLM_RAW_IMAGE_COLUMNS
from halo.data.vlm_render import (
    encode_conversation_images,
    extract_conversation_images,
    render_vlm_text,
    run_vlm_processor,
)
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.introspection.context_window import is_bounded_length
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.objective.advantages import compute_group_advantages

logger = logging.getLogger(__name__)

_IMAGES_COLUMN = VLM_RAW_IMAGE_COLUMNS[0]
# Pinned: a writer batch whose groups hold no image would infer ``images`` as ``List(null)`` and refuse the image rows
# after it.
OFFLINE_GRPO_VLM_FEATURES = Features(
    {
        "prompt_input_ids": Sequence(Value("int64")),
        "completion_input_ids": Sequence(Value("int64")),
        COMPLETION_LOSS_MASK_COLUMN: Sequence(Value("int64")),
        "group_id": Value("int64"),
        "group_size": Value("int64"),
        "advantage": Value("float64"),
        _IMAGES_COLUMN: Sequence(ImageFeature()),
        IMAGE_DIGEST_COLUMN: Value("string"),
        PROMPT_TEXT_COLUMN: Value("string"),
    }
)


def _scored_groups(
    batch: dict[str, list],
    indices: list[int],
    *,
    advantage_method: str,
    best_completion_emphasis: float | str,
    drop_degenerate_groups: bool,
) -> Iterator[tuple[int, int, list[float]]]:
    """``(position in batch, group index, advantages)`` of each group the map keeps."""
    for position, (completions_list, rewards_list, idx) in enumerate(
        zip(batch["completions"], batch["rewards"], indices, strict=True)
    ):
        if len(completions_list) != len(rewards_list):
            raise ValueError(
                f"Offline GRPO row {idx}: {len(completions_list)} completions but "
                f"{len(rewards_list)} rewards — each completion needs exactly one reward "
                f"(silent zip truncation would train on mispaired advantages and record a "
                f"wrong group_size)."
            )
        # Dropped at tokenization rather than in the loss, which also skips those rows' forwards and holds
        # across every mode, PP's metadata denominators included.
        if drop_degenerate_groups and (len(rewards_list) < 2 or max(rewards_list) == min(rewards_list)):
            continue
        yield position, idx, compute_group_advantages(rewards_list, advantage_method, best_completion_emphasis)


def _loss_masks(masks: list[list[int]], idx: int, allow_masked_turns: bool) -> list[list[int]]:
    """``masks``, refused where a tool or user turn is masked out and the run cannot leave tokens out of the loss."""
    if not allow_masked_turns and any(0 in mask for mask in masks):
        raise ValueError(
            f"Offline GRPO row {idx}: a completion holds tool or user turns, which train masked out, and pipeline "
            f"parallelism trains every completion token. Train multi-turn completions without pipeline parallelism."
        )
    return masks


def _supplied_scores(scores: list[list[float]], completion_ids_list: list[list[int]], idx: int) -> list[list[float]]:
    """A group's supplied reference scores, refused unless they hold one finite log-prob per completion token."""
    lengths, tokens = [len(values) for values in scores], [len(ids) for ids in completion_ids_list]
    if lengths != tokens:
        raise ValueError(
            f"Offline GRPO row {idx}: {REF_PER_TOKEN_LOGPS_COLUMN} holds {lengths} values for completions of {tokens} "
            f"tokens. Score the token ids this run trains: the same tokenizer, chat template, max_prompt_length and "
            f"max_completion_length, the closing EOS included."
        )
    if not all(math.isfinite(value) for values in scores for value in values):
        raise ValueError(f"Offline GRPO row {idx}: {REF_PER_TOKEN_LOGPS_COLUMN} holds a value that is not finite.")
    return scores


def _append_group(
    columns: dict[str, list],
    idx: int,
    prompt_ids: list[int],
    completion_ids_list: list[list[int]],
    loss_masks: list[list[int]],
    advantages: list[float],
    reference_scores: list[list[float]] | None = None,
    **shared: Any,
) -> None:
    """One row per completion; ``reference_scores`` are each completion's own, ``shared`` the group's other columns,
    copied to each row."""
    # Raised here, inside the coordinated map, so every rank aborts: the collator is the one
    # rank that drew the row, and a raise there strands its peers in the next collective.
    if completion_ids_list and not prompt_ids:
        raise ValueError(
            f"Offline GRPO row {idx}: the prompt tokenizes to no tokens, so its completions "
            f"would train against no context. Fix or drop the row."
        )
    for completion_ids, loss_mask, advantage in zip(completion_ids_list, loss_masks, advantages, strict=True):
        columns["prompt_input_ids"].append(prompt_ids)
        columns["completion_input_ids"].append(completion_ids)
        columns[COMPLETION_LOSS_MASK_COLUMN].append(loss_mask)
        columns["group_id"].append(idx)
        columns["group_size"].append(len(completion_ids_list))
        columns["advantage"].append(advantage)
        for name, value in shared.items():
            columns[name].append(value)
    if reference_scores is not None:
        columns[REF_PER_TOKEN_LOGPS_COLUMN].extend(reference_scores)


def tokenize_offline_grpo_rows(
    batch: dict[str, list],
    indices: list[int],
    *,
    processing_class: Any,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    advantage_method: str,
    best_completion_emphasis: float | str,
    eos_token_ids: frozenset[int] = frozenset(),
    drop_degenerate_groups: bool = False,
    allow_masked_turns: bool = True,
    supplied_reference_logps: bool = False,
) -> dict[str, list]:
    """Rows rendered from messages carry each completion's assistant spans. Rows given as text carry no turns, so every
    completion token trains. The dataset's own reference scores reach the rows only with ``supplied_reference_logps``."""
    tokenizer = resolve_tokenizer(processing_class)
    columns = {
        name: []
        for name in (
            "prompt_input_ids",
            "completion_input_ids",
            COMPLETION_LOSS_MASK_COLUMN,
            "group_id",
            "group_size",
            "advantage",
            *([REF_PER_TOKEN_LOGPS_COLUMN] if supplied_reference_logps else []),
        )
    }
    for position, idx, advantages_list in _scored_groups(
        batch,
        indices,
        advantage_method=advantage_method,
        best_completion_emphasis=best_completion_emphasis,
        drop_degenerate_groups=drop_degenerate_groups,
    ):
        prompt_ids, completion_ids_list = tokenize_prompt_completions(
            batch["prompt"][position],
            batch["completions"][position],
            tokenizer,
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
            truncation_mode="keep_end",
            joint_boundary=False,
            eos_token_ids=eos_token_ids,
        )
        if ASSISTANT_SPANS_COLUMN in batch:
            masks = assistant_token_masks(
                batch["completions"][position],
                batch[ASSISTANT_SPANS_COLUMN][position],
                completion_ids_list,
                tokenizer,
                max_completion_length=max_completion_length,
            )
        else:
            masks = [[1] * len(ids) for ids in completion_ids_list]
        _append_group(
            columns,
            idx,
            prompt_ids,
            completion_ids_list,
            _loss_masks(masks, idx, allow_masked_turns),
            advantages_list,
            _supplied_scores(batch[REF_PER_TOKEN_LOGPS_COLUMN][position], completion_ids_list, idx)
            if supplied_reference_logps
            else None,
        )
    return columns


def _image_digest(images: list[Image.Image]) -> str:
    """Over each image's mode, size, pixels and palette, so two groups with the same token ids but other images differ."""
    digest = hashlib.sha256()
    for image in images:
        digest.update(f"{image.mode}:{image.size[0]}x{image.size[1]}:".encode())
        digest.update(image.tobytes())
        # A palette image's bytes are indexes into its palette, so two palettes over the same indexes look alike.
        if (palette := image.getpalette()) is not None:
            digest.update(bytes(palette))
    return digest.hexdigest()


def tokenize_offline_grpo_vlm_rows(
    batch: dict[str, list],
    indices: list[int],
    *,
    processing_class: Any,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    advantage_method: str,
    best_completion_emphasis: float | str,
    eos_token_ids: frozenset[int] = frozenset(),
    drop_degenerate_groups: bool = False,
    allow_masked_turns: bool = True,
) -> dict[str, list]:
    """An image run's groups: the prompt expanded by the processor once per group, so the budget counts its image
    tokens. A group whose expanded prompt is over ``max_prompt_length`` is dropped, as cutting it would cut through the
    placeholders. Images may sit only in the prompt, which every completion of the group shares."""
    tokenizer = resolve_tokenizer(processing_class)
    images_column = next((column for column in VLM_RAW_IMAGE_COLUMNS if column in batch), None)
    columns = {name: [] for name in OFFLINE_GRPO_VLM_FEATURES}
    for position, idx, advantages_list in _scored_groups(
        batch,
        indices,
        advantage_method=advantage_method,
        best_completion_emphasis=best_completion_emphasis,
        drop_degenerate_groups=drop_degenerate_groups,
    ):
        history, images = build_vlm_history(
            batch["prompt"][position], batch[images_column][position] if images_column else None
        )
        pixels = [image.pixels for image in images]
        completions = []
        for completion in batch["completions"][position]:
            completion_history, completion_images = extract_conversation_images(completion)
            if completion_images:
                raise ValueError(
                    f"Offline GRPO row {idx}: a completion carries an image. Images belong in the prompt, which every "
                    f"completion of the group shares."
                )
            completions.append(("completions", completion_history))
        render = partial(render_vlm_text, processing_class)
        prompt_text, completion_texts = render_prompt_completions(render, history, completions)
        prompt_ids = run_vlm_processor(processing_class, [prompt_text], [pixels])["input_ids"][0].tolist()
        if lacks_emitted_bos(prompt_ids, tokenizer):
            prompt_ids = [tokenizer.bos_token_id, *prompt_ids]
        if is_bounded_length(max_prompt_length) and len(prompt_ids) > max_prompt_length:
            continue
        completion_ids_list = tokenize_completions_alone(
            completion_texts, tokenizer, max_completion_length=max_completion_length, eos_token_ids=eos_token_ids
        )
        spans = [
            assistant_spans(render, history, messages, prompt_text, text)
            for (_, messages), text in zip(completions, completion_texts, strict=True)
        ]
        masks = assistant_token_masks(
            completion_texts, spans, completion_ids_list, tokenizer, max_completion_length=max_completion_length
        )
        _append_group(
            columns,
            idx,
            prompt_ids,
            completion_ids_list,
            _loss_masks(masks, idx, allow_masked_turns),
            advantages_list,
            **{
                _IMAGES_COLUMN: encode_conversation_images(images),
                IMAGE_DIGEST_COLUMN: _image_digest(pixels),
                PROMPT_TEXT_COLUMN: prompt_text,
            },
        )
    return columns


def tokenize_offline_splits(
    train_dataset,
    eval_dataset,
    args,
    processing_class,
    model_config,
    generation_config,
    *,
    is_vlm: bool = False,
    allow_masked_turns: bool = True,
):
    num_proc = resolve_map_num_proc(args.dataset_num_proc)
    # In fn_kwargs, not closed over: the map fn must stay picklable, and the cache key fingerprints fn_kwargs.
    tokenize_kwargs = {
        "processing_class": processing_class,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "advantage_method": args.advantage_method,
        "best_completion_emphasis": args.best_completion_emphasis,
        "eos_token_ids": resolve_eos_token_ids(resolve_tokenizer(processing_class), model_config, generation_config),
        "drop_degenerate_groups": args.drop_degenerate_groups,
        "allow_masked_turns": allow_masked_turns,
    }
    if args.supplied_reference_logps:
        tokenize_kwargs["supplied_reference_logps"] = True
    # The image map stores prompt ids its processor expanded, so its pixel bounds key the cache: the processor's own
    # fingerprint covers its tokenizer and template only.
    tokenize_rows, map_kwargs = (
        (
            tokenize_offline_grpo_vlm_rows,
            {
                "features": OFFLINE_GRPO_VLM_FEATURES,
                "cache_key_extras": {"image_processor": processing_class.image_processor.to_json_string()},
                # Read undecoded, each image can be stored as its source file.
                "decode_images": False,
            },
        )
        if is_vlm
        else (tokenize_offline_grpo_rows, {})
    )

    def tokenize_split(dataset, split: str):
        num_groups_in = len(dataset)
        tokenized = coordinated_map(
            dataset,
            tokenize_rows,
            num_proc=num_proc,
            remove_columns=dataset.column_names,
            desc=f"Tokenizing and expanding {split} dataset",
            batched=True,
            batch_size=32,
            with_indices=True,
            fn_kwargs=tokenize_kwargs,
            **map_kwargs,
        )
        if is_vlm:
            verify_vlm_group_drop(args, tokenized, num_groups_in, split)
        else:
            verify_degenerate_drop(args, tokenized, num_groups_in, split)
        return tokenized

    train_dataset = tokenize_split(train_dataset, "training")
    if eval_dataset is not None:
        eval_dataset = tokenize_split(eval_dataset, "evaluation")
    return train_dataset, eval_dataset


def verify_degenerate_drop(args, dataset, num_groups_in: int, what: str) -> None:
    """Refuse an all-degenerate dataset, which would otherwise surface steps later as an opaque dataloader error and
    reads the same as a mis-scored dataset."""
    if not args.drop_degenerate_groups:
        return
    num_groups_kept = len(set(dataset["group_id"])) if len(dataset) else 0
    if is_global_main_process():
        logger.info(
            f"drop_degenerate_groups: kept {num_groups_kept}/{num_groups_in} {what} groups "
            f"(dropped groups scored all-alike or held < 2 completions)"
        )
    if num_groups_kept == 0:
        raise ValueError(
            f"drop_degenerate_groups removed every {what} group: all groups scored all-alike "
            f"rewards or held fewer than two completions. Such data carries no group-relative "
            f"signal — fix the rewards (or disable drop_degenerate_groups to train on "
            f"zero-advantage rows anyway)."
        )


def verify_vlm_group_drop(args, dataset, num_groups_in: int, what: str) -> None:
    """COLLECTIVE. Log the groups an image run's map dropped, and refuse on every rank a split it emptied on any: a
    presharded corpus counts per rank."""
    reasons = [f"a prompt over max_prompt_length={args.max_prompt_length} once its images expand"]
    if args.drop_degenerate_groups:
        reasons.append("rewards all alike or fewer than two completions")
    num_groups_kept = len(set(dataset["group_id"])) if len(dataset) else 0
    if is_global_main_process():
        logger.info(f"Kept {num_groups_kept}/{num_groups_in} {what} groups (dropped: {'; '.join(reasons)})")
    reject_across_ranks(
        f"Every {what} group was dropped at tokenization on at least one rank ({'; '.join(reasons)}). Raise "
        f"max_prompt_length, lower max_pixels, or fix the rewards."
        if num_groups_in and not num_groups_kept
        else None,
        f"Tokenizing the {what} split",
        ValueError,
    )
