"""Write the text tower of a multimodal checkpoint (Gemma 4 E4B, 12B or 31B) as a text-only checkpoint.

Halo turns the fused loss off for a multimodal wrapper, because the wrapper's own forward runs the head, so the
full logits plane of the 262k-token vocabulary is built. Halo also refuses `text_only_model` for Gemma 4, since
transformers maps its multimodal type to no text-only class. A text-only checkpoint (`model_type` of the text
tower) loads as the tower's `*ForCausalLM`, which takes the fused loss. After training,
`scripts/after_training/reattach_vision_tower.py` puts the other towers back so vLLM can serve the model.

    python -m competition.rtsafe.train.text_tower --input_dir <multimodal checkpoint> --output_dir <new folder>
"""

import argparse
import shutil
from pathlib import Path

from transformers import AutoConfig
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

from halo.checkpoint.format import DEFAULT_MAX_SHARD_SIZE
from halo.checkpoint.reading import iter_checkpoint_tensors
from halo.checkpoint.writing import StreamingShardWriter
from halo.models.moe.family_specs import composite_text_layout, find_moe_family_spec

# The tokenizer and the chat template travel with the weights. The image processor stays behind with the towers.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")


def write_text_tower(input_dir: Path, output_dir: Path) -> int:
    """Writes the text-only checkpoint and returns the number of tensors in it."""
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists. Pick a new folder, the writer replaces weight files in place.")
    composite = AutoConfig.from_pretrained(input_dir)
    text = composite.get_text_config()
    if text is composite:
        raise ValueError(f"{input_dir} holds a text-only model already (model_type={composite.model_type!r}).")
    text.architectures = [MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[text.model_type]]
    text.dtype = composite.dtype
    layout = composite_text_layout(find_moe_family_spec(composite.model_type))
    own_prefix = {layout.composite_tower: layout.tower, layout.composite_head: layout.head}

    output_dir.mkdir(parents=True)
    text.save_pretrained(output_dir)
    for name in TOKENIZER_FILES:
        shutil.copy2(input_dir / name, output_dir / name)
    written = 0
    with StreamingShardWriter(str(output_dir), DEFAULT_MAX_SHARD_SIZE, enabled=True) as writer:
        for key, tensor in iter_checkpoint_tensors(
            str(input_dir), predicate=lambda key: key.startswith(tuple(own_prefix))
        ):
            composite_prefix = next(prefix for prefix in own_prefix if key.startswith(prefix))
            writer.add(own_prefix[composite_prefix] + key[len(composite_prefix) :], tensor)
            written += 1
        writer.close_as_hf_checkpoint()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    count = write_text_tower(args.input_dir, args.output_dir)
    print(f"wrote {count} tensors of the text tower to {args.output_dir}")


if __name__ == "__main__":
    main()
