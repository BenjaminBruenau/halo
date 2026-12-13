"""A PEFT run with supplied reference scores trains on the same loss as one that forwards its base at every step, and
refuses scores it could not have produced itself."""

import pytest
import torch
from accelerate import PartialState
from datasets import Dataset
from peft import LoraConfig
from transformers import LlamaConfig, LlamaForCausalLM

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_dataset

PartialState(cpu=True)

GROUPS, COMPLETIONS = 5, 2


def _config(tmp_path, **overrides) -> OfflineGRPOConfig:
    return OfflineGRPOConfig(
        **{
            "output_dir": str(tmp_path),
            "kl_beta": 0.2,
            "use_cpu": True,
            "bf16": False,
            "use_liger_kernel": False,
            "report_to": "none",
            "max_prompt_length": 16,
            "max_completion_length": 16,
            "dataset_num_proc": 1,
            "remove_unused_columns": False,
        }
        | overrides
    )


def _policy(seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    )


def _trainer(tmp_path, train: Dataset, evaluation: Dataset | None = None, *, peft: bool = True, **overrides):
    trainer = OfflineGRPOTrainer(
        model=_policy(),
        args=_config(tmp_path, **overrides),
        train_dataset=train,
        eval_dataset=evaluation,
        processing_class=make_offline_tokenizer(),
        parallelism_config=ParallelismConfig(),
        peft_config=LoraConfig(target_modules=["q_proj", "v_proj"], init_lora_weights=False) if peft else None,
    )
    return trainer


def _scored(trainer: OfflineGRPOTrainer, dataset: Dataset, shift: float = 0.0) -> Dataset:
    """``dataset`` with the base model's scores of its completions, as a separate scoring run would add them."""
    rows = [trainer.data_collator([row]) for row in trainer.train_dataset]
    scores = [(trainer._live_reference_logps(*trainer._joined_rows(row))[0] + shift).tolist() for row in rows]
    grouped = [scores[start : start + COMPLETIONS] for start in range(0, len(scores), COMPLETIONS)]
    return dataset.add_column(REF_PER_TOKEN_LOGPS_COLUMN, grouped)


@pytest.mark.parametrize("chunked", [False, True])
def test_supplied_scores_give_the_loss_and_gradients_of_live_ones(tmp_path, monkeypatch, chunked):
    dataset = offline_grpo_dataset(GROUPS)
    live = _trainer(tmp_path, dataset, use_chunked_grpo_logprobs=chunked)
    scored = _scored(live, dataset)
    supplied = _trainer(tmp_path, scored, scored, use_chunked_grpo_logprobs=chunked, supplied_reference_logps=True)
    supplied.model.load_state_dict(live.model.state_dict())
    monkeypatch.setattr(supplied, "_live_reference_logps", lambda *_: pytest.fail("the base model was forwarded"))

    losses = {}
    for name, trainer in (("live", live), ("supplied", supplied)):
        batch = trainer.data_collator([trainer.train_dataset[index] for index in range(4)])
        losses[name] = trainer.compute_loss(trainer.model, batch)
        losses[name].backward()

    torch.testing.assert_close(losses["supplied"], losses["live"], rtol=1e-5, atol=1e-6)
    gradients = {
        name: [p.grad for p in trainer.model.parameters() if p.grad is not None]
        for name, trainer in (("live", live), ("supplied", supplied))
    }
    assert gradients["live"]
    for ours, theirs in zip(gradients["supplied"], gradients["live"], strict=True):
        torch.testing.assert_close(ours, theirs, rtol=1e-4, atol=1e-6)


def test_the_scores_change_the_loss(tmp_path):
    """The comparison above would pass on a loss that ignored them."""
    dataset = offline_grpo_dataset(GROUPS)
    live = _trainer(tmp_path, dataset)
    batches = []
    for shift in (0.0, -1.0):
        trainer = _trainer(
            tmp_path, _scored(live, dataset, shift), supplied_reference_logps=True, supplied_reference_tolerance=2.0
        )
        trainer.model.load_state_dict(live.model.state_dict())
        batches.append(trainer.compute_loss(trainer.model, trainer.data_collator(list(trainer.train_dataset))))
    assert abs(batches[0] - batches[1]) > 1e-3


def test_scores_past_the_tolerance_stop_the_run(tmp_path):
    dataset = offline_grpo_dataset(GROUPS)
    live = _trainer(tmp_path, dataset)
    with pytest.raises(ValueError, match="differ from this run's base model by 0.5000 nats"):
        _trainer(tmp_path, _scored(live, dataset, shift=-0.5), supplied_reference_logps=True)


def test_scores_of_other_weights_stop_the_run(tmp_path):
    """The tiny random policies all score near uniform, so their difference is small and the tolerance smaller."""
    dataset = offline_grpo_dataset(GROUPS)
    other = _trainer(tmp_path, dataset)
    other.model.load_state_dict({name: 3 * value for name, value in other.model.state_dict().items()})
    with pytest.raises(ValueError, match="differ from this run's base model"):
        _trainer(tmp_path, _scored(other, dataset), supplied_reference_logps=True, supplied_reference_tolerance=1e-3)


def test_scores_of_other_token_ids_are_refused_at_tokenization(tmp_path):
    dataset = offline_grpo_dataset(GROUPS)
    scored = _scored(_trainer(tmp_path, dataset), dataset)
    with pytest.raises(ValueError, match="values for completions"):
        _trainer(tmp_path, scored, supplied_reference_logps=True, max_completion_length=2)


def test_a_score_that_is_not_finite_is_refused(tmp_path):
    dataset = offline_grpo_dataset(GROUPS)
    scored = _scored(_trainer(tmp_path, dataset), dataset, shift=float("-inf"))
    with pytest.raises(ValueError, match="not finite"):
        _trainer(tmp_path, scored, supplied_reference_logps=True)


def test_every_split_needs_the_scores(tmp_path):
    dataset = offline_grpo_dataset(GROUPS)
    scored = _scored(_trainer(tmp_path, dataset), dataset)
    with pytest.raises(ValueError, match="these splits lack: training"):
        _trainer(tmp_path, dataset, supplied_reference_logps=True)
    with pytest.raises(ValueError, match="these splits lack: evaluation"):
        _trainer(tmp_path, scored, dataset, supplied_reference_logps=True)


def test_full_fine_tuning_refuses_the_setting(tmp_path):
    with pytest.raises(ValueError, match="needs a PEFT policy"):
        _trainer(tmp_path, offline_grpo_dataset(GROUPS), peft=False, supplied_reference_logps=True)


def test_the_setting_without_a_kl_term_is_refused(tmp_path):
    with pytest.raises(ValueError, match="kl_beta: 0 switches off"):
        _config(tmp_path, kl_beta=0.0, supplied_reference_logps=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
