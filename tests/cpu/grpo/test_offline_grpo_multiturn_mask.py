"""Offline GRPO trains only the assistant turns of a multi-turn completion: its tool and user turns are context the
model read, not text it wrote. A completion that is one assistant message trains every token, as a text row does."""

import pytest
import torch

from halo.data.collators.offline_grpo import (
    ASSISTANT_SPANS_COLUMN,
    COMPLETION_LOSS_MASK_COLUMN,
    OfflineGRPOCPDataCollatorWithPadding,
    OfflineGRPODataCollatorWithPadding,
)
from halo.data.pipeline.prompt_completion import assistant_spans, assistant_token_masks, render_prompt_completions
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from scripts.training.grpo.offline import render_offline_grpo_row
from tests.common.tiny_models import word_level_tokenizer

# Every turn renders as ``<role> : <content> |``: a turn only appends to the render before it.
CHAT_TEMPLATE = "{% for message in messages %}{{ message['role'] }} : {{ message['content'] }} | {% endfor %}"
WORDS = ("system", "user", "assistant", "tool", ":", "|", *"fix the loop edit run test failed done".split())
PROMPT = [{"role": "user", "content": "fix the loop"}]
# Token counts of the rendered turns below: ``assistant : edit loop |`` is 5 tokens.
FIRST_ASSISTANT = {"role": "assistant", "content": "edit loop"}
LAST_ASSISTANT = {"role": "assistant", "content": "done"}
FIRST_TOKENS, LAST_TOKENS = 5, 4
MIDDLE_CONTENT = "test failed"
MIDDLE_TOKENS = 5


def _tokenizer():
    tokenizer = word_level_tokenizer(WORDS)
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


def _trajectory(middle_role: str) -> list[dict[str, str]]:
    return [FIRST_ASSISTANT, {"role": middle_role, "content": MIDDLE_CONTENT}, LAST_ASSISTANT]


def _rendered_batch(tokenizer, completions: list[list[dict[str, str]]]) -> dict[str, list]:
    row = render_offline_grpo_row(
        {"prompt": PROMPT, "completions": completions, "rewards": [float(i) for i in range(len(completions))]},
        tokenizer,
        tools_field=None,
        reasoning_effort_field=None,
    )
    return {key: [value] for key, value in row.items()}


def _tokenize(tokenizer, batch, **overrides) -> dict[str, list]:
    kwargs = {
        "processing_class": tokenizer,
        "max_prompt_length": None,
        "max_completion_length": None,
        "advantage_method": "z_norm",
        "best_completion_emphasis": 0.0,
    } | overrides
    return tokenize_offline_grpo_rows(batch, [0], **kwargs)


def test_single_assistant_messages_train_every_token_and_tokenize_as_their_text():
    tokenizer = _tokenizer()
    rendered = _rendered_batch(tokenizer, [[FIRST_ASSISTANT], [LAST_ASSISTANT]])
    assert rendered[ASSISTANT_SPANS_COLUMN] == [[[[0, len(text)]] for text in rendered["completions"][0]]]
    as_text = {key: value for key, value in rendered.items() if key != ASSISTANT_SPANS_COLUMN}

    out, out_text = _tokenize(tokenizer, rendered), _tokenize(tokenizer, as_text)

    assert out == out_text
    assert out[COMPLETION_LOSS_MASK_COLUMN] == [[1] * len(ids) for ids in out["completion_input_ids"]]


@pytest.mark.parametrize("middle_role", ["tool", "user"])
def test_only_the_assistant_turns_of_a_trajectory_train(middle_role):
    tokenizer = _tokenizer()
    out = _tokenize(tokenizer, _rendered_batch(tokenizer, [_trajectory(middle_role), [LAST_ASSISTANT]]))

    trajectory_ids, trajectory_mask = out["completion_input_ids"][0], out[COMPLETION_LOSS_MASK_COLUMN][0]
    # The closing EOS follows an assistant turn, so it trains.
    assert trajectory_mask == [1] * FIRST_TOKENS + [0] * MIDDLE_TOKENS + [1] * LAST_TOKENS + [1]
    assert len(trajectory_ids) == len(trajectory_mask)
    assert trajectory_ids[-1] == tokenizer.eos_token_id
    assert out[COMPLETION_LOSS_MASK_COLUMN][1] == [1] * len(out["completion_input_ids"][1])


def test_a_completion_cut_at_the_budget_keeps_its_mask_aligned():
    tokenizer = _tokenizer()
    budget = FIRST_TOKENS + 2
    out = _tokenize(
        tokenizer, _rendered_batch(tokenizer, [_trajectory("tool"), [LAST_ASSISTANT]]), max_completion_length=budget
    )
    assert out[COMPLETION_LOSS_MASK_COLUMN][0] == [1] * FIRST_TOKENS + [0] * 2
    assert len(out["completion_input_ids"][0]) == budget


def test_a_trajectory_ending_on_a_tool_turn_does_not_train_its_eos():
    tokenizer = _tokenizer()
    completion = [FIRST_ASSISTANT, {"role": "tool", "content": MIDDLE_CONTENT}]
    out = _tokenize(tokenizer, _rendered_batch(tokenizer, [completion, [LAST_ASSISTANT]]))
    assert out[COMPLETION_LOSS_MASK_COLUMN][0] == [1] * FIRST_TOKENS + [0] * MIDDLE_TOKENS + [0]


def test_pipeline_parallelism_refuses_a_masked_turn_and_keeps_single_turn_rows():
    tokenizer = _tokenizer()
    with pytest.raises(ValueError, match="pipeline parallelism"):
        _tokenize(
            tokenizer, _rendered_batch(tokenizer, [_trajectory("tool"), [LAST_ASSISTANT]]), allow_masked_turns=False
        )
    out = _tokenize(
        tokenizer, _rendered_batch(tokenizer, [[FIRST_ASSISTANT], [LAST_ASSISTANT]]), allow_masked_turns=False
    )
    assert out[COMPLETION_LOSS_MASK_COLUMN] == [[1] * len(ids) for ids in out["completion_input_ids"]]


def _past_turns_dropped(messages: list[dict[str, str]]) -> str:
    """A template that empties every assistant turn but the last, as templates that drop past reasoning do."""
    last = len(messages) - 1
    return "".join(
        f"{m['role']} : {'' if m['role'] == 'assistant' and i != last else m['content']} | "
        for i, m in enumerate(messages)
    )


def test_a_template_that_rewrites_earlier_turns_is_refused():
    completion = _trajectory("tool")
    prompt_text, (text,) = render_prompt_completions(_past_turns_dropped, PROMPT, [("completions", completion)])
    with pytest.raises(ValueError, match="changes the turns before"):
        assistant_spans(_past_turns_dropped, PROMPT, completion, prompt_text, text)


def test_a_completion_without_an_assistant_turn_is_refused():
    with pytest.raises(ValueError, match="at least one assistant turn"):
        assistant_spans(_past_turns_dropped, PROMPT, [{"role": "tool", "content": "done"}], "", "tool : done | ")


def test_masked_turns_need_a_fast_tokenizer():
    class SlowTokenizer:
        is_fast = False

    text = "assistant : done | tool : done | "
    with pytest.raises(ValueError, match="fast tokenizer"):
        assistant_token_masks([text], [[[0, 18]]], [[1, 2, 3]], SlowTokenizer(), max_completion_length=None)


def _feature(completion: list[int], mask: list[int]) -> dict:
    return {
        "prompt_input_ids": [7, 8],
        "completion_input_ids": completion,
        COMPLETION_LOSS_MASK_COLUMN: mask,
        "group_id": 0,
        "group_size": 2,
        "advantage": 1.0,
    }


def test_the_collator_attends_to_masked_turns_and_leaves_them_out_of_the_loss():
    batch = OfflineGRPODataCollatorWithPadding(pad_token_id=0)(
        [_feature([21, 22, 23, 24], [1, 0, 0, 1]), _feature([25, 26], [1, 1])]
    )
    assert batch["completion_attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]
    assert batch[COMPLETION_LOSS_MASK_COLUMN].tolist() == [[1, 0, 0, 1], [1, 1, 0, 0]]


def test_the_cp_collator_ignores_the_labels_of_masked_turns():
    batch = OfflineGRPOCPDataCollatorWithPadding(pad_token_id=0, cp_size=1)(
        [_feature([21, 22, 23, 24], [1, 0, 0, 1]), _feature([25, 26], [1, 1])]
    )
    ignore = LABEL_IGNORE_INDEX
    assert batch["input_ids"][0].tolist() == [7, 8, 21, 22, 23, 24]
    assert batch["labels"].tolist() == [
        [ignore, ignore, 21, ignore, ignore, 24],
        [ignore, ignore, 25, 26, ignore, ignore],
    ]
    assert torch.equal(batch["attention_mask"][0], torch.ones(6, dtype=batch["attention_mask"].dtype))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
