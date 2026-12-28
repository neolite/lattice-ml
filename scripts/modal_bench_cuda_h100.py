#!/usr/bin/env python3
"""Quick H200 profiler for lattice-cuda-run (INKLING_CUDA_PROFILE=1, short vs 1.36k prompt)."""
from __future__ import annotations
import modal

app = modal.App("lattice-cuda-h200-prof")
vol = modal.Volume.from_name("inkling-distill-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.28.0")
    .env({"HF_HOME": "/vol/hf_cache", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(
        "/Users/rafkat/.gemini/antigravity/scratch/inkling-metal/dist/cuda/inkling_cuda_run_sm89",
        "/app/lattice-cuda-run",
    )
)


@app.function(image=image, gpu="H100", timeout=300, volumes={"/vol": vol})
def prof_h100():
    import os, shutil, subprocess
    from pathlib import Path
    from huggingface_hub import snapshot_download

    bin_path = "/app/lattice-cuda-run"
    os.chmod(bin_path, 0o755)
    maj = Path("/tmp/maj_base")
    snapshot_download(
        repo_id="ufadev/Inkling-2-Mini-VQ4D-v3-W3-Ultra",
        allow_patterns=["packed/ne/*", "packed/head/*", "packed/experts/codebook.safetensors", "tokenizer.json", "extras.safetensors", "config.json"],
        local_dir=str(maj),
    )

    work = Path("/tmp/bench_prof")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    os.symlink(Path("/vol/v3_w3_ultra/vq4d"), work / "vq4d")
    os.symlink(Path("/vol/v3_w3_ultra/lora"), work / "lora")
    os.symlink(maj / "packed", work / "packed")
    for fn in ("tokenizer.json", "extras.safetensors", "config.json"):
        if (maj / fn).exists():
            os.symlink(maj / fn, work / fn)

    env = os.environ.copy()
    env["INKLING_VQ4D"] = "1"
    env["INKLING_CUDA_PROFILE"] = "1"

    print("=== TEST 1: Short prompt (26 tok) ===", flush=True)
    p = subprocess.run(
        [bin_path, str(work), "Explain Apple Silicon Unified Memory in 2 sentences.", "256", "2", "32"],
        env=env, capture_output=True, text=True, timeout=180,
    )
    print(p.stderr, flush=True)

    print("=== TEST 2: 1.36k prompt + INKLING_CTX=131072 (128K ctx!) ===", flush=True)
    env["INKLING_CTX"] = "131072"
    para = (
        "Apple Silicon Unified Memory allows the CPU, GPU, and Neural Engine to share a single "
        "high-bandwidth physical memory pool without copying tensors across a PCIe bus. "
        "In a looped Mixture-of-Experts transformer, each token visits 48 layer passes across "
        "24 physical weight layers while activating 8 of 128 experts per pass. "
    )
    prompt_1k = (para * 18) + "Summarize the key architectural bottleneck in 3 concise paragraphs."
    p2 = subprocess.run(
        [bin_path, str(work), prompt_1k, "256", "2", "32"],
        env=env, capture_output=True, text=True, timeout=180,
    )
    print(p2.stderr, flush=True)


@app.local_entrypoint()
def main():
    prof_h100.remote()
