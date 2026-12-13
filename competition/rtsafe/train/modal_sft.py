"""SFT of Gemma 4 31B on full weights on one or two Modal B200s (180 GB each), for rows that do not fit on an 80 GB card:
whole agent sessions of up to 40,000 tokens. Each card holds a full copy of the model and trains its own rows.

Once: `uv tool install modal`, `modal setup` and a Modal secret huggingface-secret with HF_TOKEN. Then, from the
repository root:

    modal run --detach competition/rtsafe/train/modal_sft.py --rows mix.jsonl --name <run> \
      [--epochs 1] [--max-length 32768] [--gpus 2]
    modal volume get rtsafe-runs /runs/<run> <local folder>                           # the adapter and the log

The first run fetches the weights and cuts out the text tower, on a CPU. With --detach a run goes on when this machine
is switched off. The container runs this checkout, mounted over the image's copy. Files stay on the volume rtsafe-runs
between the calls.
"""

import shutil
import subprocess
from pathlib import Path

import modal

MODEL = "google/gemma-4-31B-it"
DATA = Path("/mnt/rtsafe")
FULL, TEXT = DATA / "models/gemma-4-31B-it", DATA / "models/gemma-4-31B-it-text"
CONFIG = "competition/rtsafe/configs/sft-gemma4-31b-rtsafe-lora.yaml"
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


@app.function(image=image, volumes={str(DATA): volume}, secrets=[modal.Secret.from_name("huggingface-secret")], cpu=8,
              memory=65536, timeout=2 * 3600)
def prepare() -> None:
    """The multimodal checkpoint and its text tower, which takes the fused loss."""
    for folder, command in (
        (FULL, ["hf", "download", MODEL, "--local-dir"]),
        (TEXT, ["python", "-m", "competition.rtsafe.train.text_tower", "--input_dir", str(FULL), "--output_dir"]),
    ):
        if not folder.exists():
            # A folder gets its name when it is complete, so a run that was cut off never leaves half a model behind.
            part = folder.with_name(f"{folder.name}.part")
            shutil.rmtree(part, ignore_errors=True)
            subprocess.run([*command, str(part)], cwd="/workspace", check=True)
            part.rename(folder)
            volume.commit()


@app.function(image=image, gpu="B200", volumes={str(DATA): volume}, cpu=8, memory=GPU_MEMORY, timeout=9000)
def train(rows: str, name: str, epochs: float, max_length: int, gpus: int, extra: list[str]) -> int:
    run = DATA / "runs" / name
    run.mkdir(parents=True)
    (run / "rows.jsonl").write_text(rows)
    config = Path("/workspace", CONFIG).read_text()
    if config.count("- sft-train.jsonl\n") != 1:
        raise ValueError(f"{CONFIG} does not name its rows file as expected")
    (run / "config.yaml").write_text(config.replace("- sft-train.jsonl\n", f"- {run}/rows.jsonl\n"))
    launcher = ["-a", "launcher-configs/accelerate/multigpu_dp_config.yaml"] if gpus > 1 else []
    command = ["halo", "launch", "sft", str(run / "config.yaml"), "--nproc", str(gpus), *launcher, "--",
               f"--model_name_or_path={TEXT}",
               f"--output_dir={run}/adapter", f"--num_train_epochs={epochs}", f"--max_length={max_length}",
               f"--gradient_accumulation_steps={STEP_ROWS // gpus}", *extra]
    with (run / "train.log").open("w") as log:
        process = subprocess.Popen(command, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
    volume.commit()
    return process.wait()


@app.function(image=image, timeout=5 * 3600)
def prepare_and_train(rows: str, name: str, epochs: float, max_length: int, gpus: int, extra: list[str]) -> int:
    """Both steps without the caller's machine: the download runs on a CPU, the GPU starts after it."""
    prepare.remote()
    on_gpus = train.with_options(gpu=f"B200:{gpus}", memory=GPU_MEMORY * gpus)
    return on_gpus.remote(rows, name, epochs, max_length, gpus, extra)


@app.local_entrypoint()
def main(rows: str, name: str, epochs: float = 1.0, max_length: int = 32768, gpus: int = 1, extra: str = "") -> None:
    """extra: more options for the trainer, separated by spaces."""
    if code := prepare_and_train.remote(Path(rows).read_text(), name, epochs, max_length, gpus, extra.split()):
        raise SystemExit(code)
