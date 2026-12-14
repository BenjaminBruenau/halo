"""SFT or offline GRPO of Gemma 4 31B on full weights on one or two Modal B200s (180 GB each), for rows that do not fit
on an 80 GB card: whole agent sessions of up to 40,000 tokens. Each card holds a full copy of the model and trains its own
rows.

Once: `uv tool install modal`, `modal setup` and a Modal secret huggingface-secret with HF_TOKEN. Then, from the
repository root:

    modal run --detach competition/rtsafe/train/modal_sft.py --rows mix.jsonl --name <run> \
      [--method grpo/offline] [--start <run>/adapter/checkpoint-<step>] [--epochs 1] [--max-length 32768] [--gpus 2]
    modal volume get rtsafe-runs /runs/<run> <local folder>                           # the adapter and the log

The first run fetches the weights and cuts out the text tower, on a CPU. With --start a run begins from an adapter of an
earlier one: it is merged into the weights, and the new adapter is trained on top of them. With --detach a run goes on
when this machine is switched off. Modal may take the cards away and start the run again: it then goes on from its newest
checkpoint, so save often (--extra "--save_strategy=steps --save_steps=10"). The container runs this checkout, mounted
over the image's copy. Files stay on the volume rtsafe-runs between the calls.
"""

import shutil
import subprocess
from pathlib import Path

import modal

MODEL = "google/gemma-4-31B-it"
DATA = Path("/mnt/rtsafe")
FULL, TEXT = DATA / "models/gemma-4-31B-it", DATA / "models/gemma-4-31B-it-text"
# Per method: the config, the rows file that it names and the option for the longest row (SFT) or completion (GRPO).
METHODS = {
    "sft": ("competition/rtsafe/configs/sft-gemma4-31b-rtsafe-lora.yaml", "sft-train.jsonl", "max_length"),
    "grpo/offline": ("competition/rtsafe/configs/offline-grpo-gemma4-31b-rtsafe-lora.yaml", "grpo-train.jsonl",
                     "max_completion_length"),
}
STEP_ROWS = 8       # rows per optimizer step, over all cards
GPU_MEMORY = 131072  # MiB of main memory per card

app = modal.App("rtsafe-sft")
volume = modal.Volume.from_name("rtsafe-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.1")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace",
        "HALO_IN_CONTAINER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/tmp/hf",
        "HALO_DATA_ROOT": "/tmp/halo",
    })
    .add_local_dir(".", "/workspace", ignore=[".git", "**/__pycache__", "**/.*_cache", "**/.env*"])
)


def start_weights(start: str) -> Path:
    return DATA / "models" / start.replace("/", "-") if start else TEXT


@app.function(image=image, volumes={str(DATA): volume}, secrets=[modal.Secret.from_name("huggingface-secret")], cpu=8,
              memory=65536, timeout=2 * 3600)
def prepare(start: str) -> None:
    """The multimodal checkpoint, its text tower, which takes the fused loss, and the weights that the run starts from."""
    steps = [
        (FULL, ["hf", "download", MODEL, "--local-dir"]),
        (TEXT, ["python", "-m", "competition.rtsafe.train.text_tower", "--input_dir", str(FULL), "--output_dir"]),
    ]
    if start:
        steps.append((start_weights(start), ["python", "scripts/after_training/merge_peft_adapters.py", "--streaming",
                                             "--adapter_dir", str(DATA / "runs" / start), "--output_dir"]))
    for folder, command in steps:
        if not folder.exists():
            # A folder gets its name when it is complete, so a run that was cut off never leaves half a model behind.
            part = folder.with_name(f"{folder.name}.part")
            shutil.rmtree(part, ignore_errors=True)
            subprocess.run([*command, str(part)], cwd="/workspace", check=True)
            part.rename(folder)
            volume.commit()


@app.function(image=image, gpu="B200", volumes={str(DATA): volume}, cpu=8, memory=GPU_MEMORY, timeout=9000)
def train(method: str, rows: str, name: str, start: str, epochs: float, max_length: int, gpus: int,
          extra: list[str]) -> int:
    config_file, rows_file, length_option = METHODS[method]
    run = DATA / "runs" / name
    config = Path("/workspace", config_file).read_text()
    if config.count(f"- {rows_file}\n") != 1:
        raise ValueError(f"{config_file} does not name its rows file as expected")
    launcher = ["-a", "launcher-configs/accelerate/multigpu_dp_config.yaml"] if gpus > 1 else []
    command = ["halo", "launch", method, str(run / "config.yaml"), "--nproc", str(gpus), *launcher, "--",
               f"--model_name_or_path={start_weights(start)}",
               f"--output_dir={run}/adapter", f"--num_train_epochs={epochs}", f"--{length_option}={max_length}",
               f"--gradient_accumulation_steps={STEP_ROWS // gpus}", *extra]
    inputs = {"rows.jsonl": rows, "command.txt": " ".join(command),
              "config.yaml": config.replace(f"- {rows_file}\n", f"- {run}/rows.jsonl\n")}
    run.mkdir(parents=True, exist_ok=True)
    for file, text in inputs.items():
        path = run / file
        if path.exists() and path.read_text() != text:
            raise ValueError(f"{run} holds another run, choose another --name")
        path.write_text(text)
    if any(run.glob("adapter/checkpoint-*")):
        command.append("--resume_from_checkpoint=true")
    else:
        shutil.rmtree(run / "adapter", ignore_errors=True)  # left by a start that was cut off before its first checkpoint
    with (run / "train.log").open("a") as log:
        process = subprocess.Popen(command, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
    volume.commit()
    return process.wait()


@app.function(image=image, timeout=5 * 3600)
def prepare_and_train(method: str, rows: str, name: str, start: str, epochs: float, max_length: int, gpus: int,
                      extra: list[str]) -> int:
    """Both steps without the caller's machine: the download runs on a CPU, the GPU starts after it."""
    prepare.remote(start)
    on_gpus = train.with_options(gpu=f"B200:{gpus}", memory=GPU_MEMORY * gpus)
    return on_gpus.remote(method, rows, name, start, epochs, max_length, gpus, extra)


@app.local_entrypoint()
def main(rows: str, name: str, method: str = "sft", start: str = "", epochs: float = 1.0, max_length: int = 32768,
         gpus: int = 1, extra: str = "") -> None:
    """extra: more options for the trainer, separated by spaces."""
    if code := prepare_and_train.remote(method, Path(rows).read_text(), name, start, epochs, max_length, gpus,
                                        extra.split()):
        raise SystemExit(code)
