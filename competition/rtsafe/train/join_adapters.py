"""One LoRA adapter out of several that were trained one after the other, each on the weights with the earlier ones merged
in (modal_sft.py --start). The result sits on the untouched model, so nobody needs the merged weights in between.

    python -m competition.rtsafe.train.join_adapters --adapters <first> <second> --out <folder>

Every adapter adds scale * B @ A to a weight. With the same scale the sum of two is the product of the stacked matrices,
so the tensors are copied as they are and only the rank grows.
"""

import argparse
from pathlib import Path

import torch
from peft import LoraConfig
from safetensors.torch import load_file, save_file

WEIGHTS = "adapter_model.safetensors"


def joined(adapters: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if any(a.keys() != adapters[0].keys() for a in adapters):
        raise ValueError("the adapters train different layers")
    # lora_A is rank x inputs, lora_B is outputs x rank
    return {name: torch.cat([a[name] for a in adapters], dim=0 if ".lora_A." in name else 1).contiguous()
            for name in adapters[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapters", type=Path, nargs="+", required=True, help="in the order of their training")
    parser.add_argument("--base", default="google/gemma-4-31B-it", help="the untouched model, named in the result")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configs = [LoraConfig.from_pretrained(folder) for folder in args.adapters]
    if len({(c.lora_alpha / c.r, c.use_rslora, c.use_dora, c.bias) for c in configs}) > 1:
        raise ValueError("the adapters have different scales or kinds")
    config = configs[0]
    config.r, config.lora_alpha = sum(c.r for c in configs), sum(c.lora_alpha for c in configs)
    config.base_model_name_or_path = args.base
    args.out.mkdir(parents=True)
    config.save_pretrained(args.out)
    save_file(joined([load_file(folder / WEIGHTS) for folder in args.adapters]), args.out / WEIGHTS,
              metadata={"format": "pt"})
    print(f"rank {config.r}, alpha {config.lora_alpha}, on {args.base}: {args.out}")


if __name__ == "__main__":
    main()
