#!/usr/bin/env python3
"""
modal_bench_cuda_h100.py — Real apples-to-apples H100 benchmark of our zero-SDK Linux CUDA binary
(`inkling_cuda_run_sm89`, PTX 8.0 JIT'd natively on H100 via libcuda.so.1) on nano-inkling's exact
protocol: ~1,000-token prompt + 256 generated tokens (E2E wall-clock prefill + decode).
"""
from __future__ import annotations

import modal

app = modal.App("lattice-cuda-h100-bench")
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


@app.function(image=image, gpu="H100", timeout=600, volumes={"/vol": vol})
def bench_h100() -> dict:
    import os
    import shutil
    import subprocess
    import time
    from pathlib import Path
    from huggingface_hub import snapshot_download

    bin_path = "/app/lattice-cuda-run"
    os.chmod(bin_path, 0o755)

    # Ensure non-expert stack (packed/ne, packed/head, packed/experts/codebook.safetensors, tokenizer.json, extras.safetensors) is present
    maj = Path("/tmp/maj_base")
    snapshot_download(
        repo_id="ufadev/Inkling-2-Mini-VQ4D-u8",
        allow_patterns=["packed/ne/*", "packed/head/*", "packed/experts/codebook.safetensors", "tokenizer.json", "extras.safetensors", "config.json"],
        local_dir=str(maj),
    )

    results = {}
    for label, vq_root in [
        ("v3-W3-Ultra", Path("/vol/v3_w3_ultra")),
        ("v2-Compact", Path("/vol/v2_compact")),
    ]:
        work = Path(f"/tmp/bench_{label}")
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        os.symlink(vq_root / "vq4d", work / "vq4d")
        os.symlink(vq_root / "lora", work / "lora")
        os.symlink(maj / "packed", work / "packed")
        for fn in ("tokenizer.json", "extras.safetensors", "config.json"):
            if (maj / fn).exists():
                os.symlink(maj / fn, work / fn)

        # ~1,000-token technical prompt (matches nano-inkling 1k prompt + 256 decode protocol)
        para = (
            "Apple Silicon Unified Memory allows the CPU, GPU, and Neural Engine to share a single "
            "high-bandwidth physical memory pool without copying tensors across a PCIe bus. "
            "In a looped Mixture-of-Experts transformer, each token visits 48 layer passes across "
            "24 physical weight layers while activating 8 of 128 experts per pass. "
        )
        prompt_1k = (para * 18) + "Summarize the key architectural bottleneck in 3 concise paragraphs."

        env = os.environ.copy()
        env["INKLING_VQ4D"] = "1"
        t0 = time.perf_counter()
        # Run 2 repeats (repeat 1 warms CUDA graphs, repeat 2 measures steady-state E2E)
        p = subprocess.run(
            [bin_path, str(work), prompt_1k, "256", "2", "8"],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        dt = time.perf_counter() - t0
        print(f"=== {label} (rc={p.returncode}, wall={dt:.2f}s) ===", flush=True)
        print(p.stderr, flush=True)
        print("OUT_PREVIEW:", p.stdout[:240], flush=True)
        results[label] = {
            "rc": p.returncode,
            "stderr": p.stderr,
            "out_preview": p.stdout[:240],
        }
    return results


@app.local_entrypoint()
def main():
    bench_h100.remote()
