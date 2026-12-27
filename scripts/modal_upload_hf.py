#!/usr/bin/env python3
"""
modal_upload_hf.py — Fast datacenter upload of self-contained Inkling-2-Mini-VQ4D-u8
(clean NVFP4 -> VQ4D-u8 24 layers + 600-step r=32 recovery LoRA + Majorana non-expert stack)
directly from Modal Volume `inkling-distill-vol` to Hugging Face Hub.

Usage:
    uvx --from 'modal[api-proxy-support]' modal run scripts/modal_upload_hf.py \
        --repo-id ufadev/Inkling-2-Mini-VQ4D-u8
"""

from __future__ import annotations

import modal

app = modal.App("inkling-vq4d-hf-upload")
vol = modal.Volume.from_name("inkling-distill-vol", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub", "hf_transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

MODEL_CARD = """---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
language:
  - en
  - ru
  - multilingual
pipeline_tag: text-generation
tags:
  - inkling-2-mini
  - moe
  - looped-transformer
  - vq4d
  - vector-quantization
  - 2-bit
  - lora
  - apple-silicon
  - metal
  - cuda
  - lattice-ml
library_name: lattice-ml
---

# Inkling-2-Mini-VQ4D-u8 (+ Recovery LoRA)

<p>
  <img src="https://img.shields.io/badge/Engine-lattice--ml-F7A41D" alt="lattice-ml"/>
  <img src="https://img.shields.io/badge/Quant-VQ4D--u8_2.125_bpw-2EA043" alt="VQ4D-u8 2.125 bpw"/>
  <img src="https://img.shields.io/badge/M1_Pro_16GB-24.66_tok%2Fs-0071E3?logo=apple&logoColor=white" alt="24.66 tok/s on M1 Pro"/>
  <img src="https://img.shields.io/badge/Wired_RAM-7.23_GiB-6E40C9" alt="7.23 GiB Wired RAM"/>
  <img src="https://img.shields.io/badge/LoRA_Merge-0%25_Overhead-F7A41D" alt="0% LoRA Overhead"/>
  <img src="https://img.shields.io/badge/Context-64K_%2F_128K_(K4V2)-0969DA" alt="64K/128K Context"/>
</p>

Self-contained **2.125 bpw 4D Vector Quantized (`VQ4D-u8` AoSoA16)** build of **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (26.4B Looped MoE, 24 layers × 128 experts, 48-visit looped schedule) designed for **[lattice-ml](https://github.com/neolite/lattice-ml)**.

> **Compatibility:** Custom `VQ4D-u8` format — runs with **[`lattice-ml`](https://github.com/neolite/lattice-ml)** (not compatible with `llama.cpp`, `Ollama`, `vLLM`, or `LM Studio`).
> - **Apple Silicon (M1–M5, macOS 15+, 16+ GB RAM):** ✅ **Production ready** — download standalone `2.7 MB` [`lattice-macos-arm64`](https://github.com/neolite/lattice-ml/releases/latest) (zero dependencies, CLI + OpenAI/Anthropic server, `64K–128K` ctx).
> - **NVIDIA CUDA (`sm_89` / RTX 4060+ 8 GB, Linux / WSL2):** ✅ **Zero-SDK prebuilt binaries** ([`lattice-cuda-run-linux-sm89`](https://github.com/neolite/lattice-ml/releases/latest) & [`lattice-cuda-serve-linux-sm89`](https://github.com/neolite/lattice-ml/releases/latest), no CUDA Toolkit required).
> - **8 GB Macs / CPU-only / AMD / Intel GPUs:** ❌ Not supported (`~7.23 GiB` wired RAM / VRAM required).

### Highlights
- **Direct `NVFP4/MXFP8 → VQ4D-u8` quantization:** All 9,216 expert matrices quantized in a single pass directly from upstream `thinkingmachines/Inkling-2-Mini` weights (no double-quantization through 1.72 bpw trellis).
- **2 KB SRAM LUT + AoSoA16 layout:** Universal 256-centroid 4D Gaussian FP16 codebook fits 100% in GPU `threadgroup` / shared SRAM (`SQNR = 10.151 dB`, `matvec cos = 0.9505`), paired with exact orthogonal block-FWHT (`H_768` / `H_384` + `SU/SV` signs).
- **Zero-Overhead Recovery LoRA (`lora/`):** Bundled `r=32` KL-distilled recovery LoRA (600 steps on 1× H100 against the 3-pass teacher, `q/k/v/o_proj`, `51 MiB`) that `inkling-metal` **merges directly into `Q8_0` attention weights on load** — **0% inference slowdown**.
- **Fits in 16 GB Macs & 8 GB GPUs:** Full 24/24 layers resident in **`7.23 GiB` wired RAM** (`0.00 ms` SSD reads), plus `--kv-k4v2` (`6.375 KB/tok` = `+0.41 GiB` for 64K ctx, `+0.83 GiB` for 128K ctx).

---

## Verified Benchmarks (Apple M1 Pro 16 GB, `MacBookPro18,3`)

Greedy decode (`temp=0`, `--effort 0`, `--spec 1`), real wall-clock `wall_decode`:

| Engine / Model | Wired RAM | `wall_decode` | Notes |
| :--- | :---: | :---: | :--- |
| **`inkling-metal` (`VQ4D-u8` + `lora/`, 3-pass)** | **`7.23 GiB`** | **`24.61 tok/s`** (`40.6 ms/tok`) | **This repo** — direct NVFP4→VQ4D-u8 + zero-overhead merged LoRA |
| `inkling-metal` (`VQ4D-u8` + `--loop-passes 2` + LoRA) | `7.21 GiB` | **`27.57 tok/s`** (`36.3 ms/tok`) | 2-pass core schedule (36 visits) |
| `inkling-metal` (`Majorana-1` FP32, 1.72 bpw trellis) | `5.57 GiB` | `14.71 tok/s` (`68.0 ms/tok`) | ALU-bound trellis baseline |
| `inkling-metal` (`oQ2.5e-mtp`, `--spec 6`) | `9.64 GiB` | `12.12 tok/s` (`82.5 ms/tok`) | MLX 2.5-bit + 1-CB DSpark |
| `Ollama 0.33.3` (`UD-Q2_K_XL.gguf`) | `~9.5 GiB` | `10.51 tok/s` | GGUF baseline |
| Fermion `Neutrino-2` | `4.84 GiB` | `10.10 tok/s` | Closed `.metallib` baseline |
| `llama.cpp 1.1.0` (`UD-Q2_K_XL.gguf`, Metal) | `~9.5 GiB` | `3.88 tok/s` | GGUF baseline |

---

## Quality Metrics

### 30-Task Automated Eval (`temp=0`, `max_tokens=256`, M1 Pro 16 GB via HTTP)
Reproducible with [`scripts/bench_quality_30.py`](https://github.com/neolite/lattice-ml/blob/main/scripts/bench_quality_30.py) (10 math + 10 subprocess unit-tested Python + 10 reasoning/factual/Russian):

| Variant | Math | Python (`assert` tests) | Reason / RU | **Total** | **E2E HTTP Speed** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`lattice` (`VQ4D-u8` + `lora/`)** | **`10/10`** | **`7/10`** | **`10/10`** | **`27/30 (90.0%)`** | **`22.45 tok/s`** |
| `Majorana-1` native (`1.72 bpw` trellis) | `10/10` | `4/10` | `10/10` | `24/30 (80.0%)` | `13.74 tok/s` |
| `lattice` (`VQ4D-u8`, no LoRA) | `10/10` | `3/10` | `10/10` | `23/30 (76.7%)` | `24.05 tok/s` |

- **Weight-level (all 9,216 expert matrices, 24 layers × 128 experts × 3 projections):**
  - Mean SQNR: **`10.151 dB`** (`min 10.135`, `max 10.167`, uniform across `L00–L19` NVFP4 & `L20–L23` MXFP8)
  - Mean matvec cosine similarity: **`0.9505`**
- **Model-level pilot (direct NVFP4→VQ4D-u8 vs ModelOpt teacher):**
  - Teacher-forced Top-1 agreement: **`95.83%`** (`100%` code, `95.83%` chat, `91.67%` math)
  - Mean KL-divergence (teacher → VQ4D): **`0.0693`**
- **Recovery LoRA (`lora/`, 600 steps KL distillation on 1× H100):**
  - Dropped student→teacher KL on UltraChat SFT by **~3×** (`0.625 → ~0.18–0.21`), doubled Python unit-test pass rate (`3/10 → 7/10`), and merges into `Q8_0` attention at load time with **0 runtime dispatches**.

---

## Repository Layout (`~7.1 GiB` Total)

| Path | Size | Description |
| :--- | :---: | :--- |
| `vq4d/L00..23.vq4d` | `6.05 GiB` | 24 layers of AoSoA16 `VQ4D-u8` expert weights + per-128 FP16 RMS scales |
| `vq4d/L00..23.signs` | `3.8 MiB` | Packed `SU`/`SV` FWHT sign bits (`165,888 B/layer`) |
| `vq4d/codebook_vq4d.bin` | `2 KiB` | 256-centroid 4D FP16 codebook |
| `lora/` | `51 MiB` | `adapter_config.json` + `adapter_model.safetensors` (`r=32`, `alpha=32`) |
| `packed/ne/`, `packed/head/`, `packed/experts/codebook.safetensors` | `~1.0 GiB` | Non-expert attention, embeddings, and LM head (`SyzygyResearch/Majorana-1`) |
| `tokenizer.json`, `config.json`, `extras.safetensors` | `~44 MiB` | o200k BPE tokenizer, chat template, and layer norms/controllers |

---

## Quick Start (`lattice-ml`)

### macOS Apple Silicon (M1–M5, 16+ GB RAM — Zero Dependencies!)
```sh
# 1. Download standalone `lattice` binary (2.7 MB, no Zig / Python / Homebrew needed)
curl -fL https://github.com/neolite/lattice-ml/releases/latest/download/lattice-macos-arm64 -o lattice
chmod +x lattice

# 2. Download this self-contained model bundle (~7.1 GiB)
hf download ufadev/Inkling-2-Mini-VQ4D-u8 --local-dir models/Inkling-2-Mini-VQ4D-u8

# 3. Start local OpenAI-compatible chat server (64K context, 24.66 tok/s on M1 Pro)
./lattice serve models/Inkling-2-Mini-VQ4D-u8 \\
  --lora models/Inkling-2-Mini-VQ4D-u8/lora \\
  --port 8089 --ctx 65536 --kv-k4v2
```

### NVIDIA CUDA (`sm_89` / RTX 4060+ 8 GB, Linux / WSL2 — Zero CUDA SDK!)
```sh
curl -fL https://github.com/neolite/lattice-ml/releases/latest/download/lattice-cuda-run-linux-sm89 -o lattice-cuda-run
chmod +x lattice-cuda-run
./lattice-cuda-run models/Inkling-2-Mini-VQ4D-u8 "Explain CUDA in 2 sentences." 64
```

### Test the OpenAI API
```sh
curl --noproxy '*' http://127.0.0.1:8089/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{
    "model": "Inkling-2-Mini-VQ4D-u8",
    "messages": [{"role": "user", "content": "Explain Apple Silicon Unified Memory in 2 sentences."}],
    "max_tokens": 160
  }'
```

### Single CLI Prompt
```sh
./lattice run models/Inkling-2-Mini-VQ4D-u8 \\
  --lora models/Inkling-2-Mini-VQ4D-u8/lora \\
  --prompt "Write a Python function is_prime(n) in O(sqrt(n)) and explain it briefly." \\
  --effort 0 --tokens 160 --ctx 4096 --kv-k4v2
```

---

## Credits
- **Inference engine (`lattice-ml`, MIT):** [neolite/lattice-ml](https://github.com/neolite/lattice-ml)
- **Base model:** [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **Non-expert packed stack:** [SyzygyResearch/Majorana-1](https://huggingface.co/SyzygyResearch/Majorana-1)
"""


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-write")],
)
def upload_bundle(
    repo_id: str = "ufadev/Inkling-2-Mini-VQ4D-u8",
    vq4d_src: str = "/vol/vq4d_loop3_fixed/vq4d",
    lora_src: str = "/vol/vq4d_loop3_recovery/lora",
    private: bool = False,
    card_only: bool = False,
) -> dict:
    import os
    import shutil
    import time
    from pathlib import Path
    from huggingface_hub import HfApi, snapshot_download

    t0 = time.time()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not found in Modal secret 'hf-write'")

    api = HfApi(token=token)
    who = api.whoami()
    print(f"[hf] Logged in as: {who.get('name')} | target repo: {repo_id}", flush=True)

    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=private)

    if card_only:
        readme = Path("/tmp/README.md")
        readme.write_text(MODEL_CARD, encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(readme),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Update model card with benchmarks, quality metrics, and quickstart",
        )
        elapsed = round(time.time() - t0, 1)
        url = f"https://huggingface.co/{repo_id}"
        print(f"[hf] Updated README.md in {elapsed}s -> {url}", flush=True)
        return {"url": url, "elapsed_s": elapsed, "card_only": True}

    stage = Path("/tmp/hf_stage")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    # 1. Pull only the non-expert stack + codebook.safetensors from SyzygyResearch/Majorana-1 (~1.0 GiB)
    print("[hf] Fetching non-expert stack from SyzygyResearch/Majorana-1...", flush=True)
    snapshot_download(
        repo_id="SyzygyResearch/Majorana-1",
        local_dir=str(stage),
        ignore_patterns=["packed/experts/L*.safetensors", "README.md", ".gitattributes"],
    )

    # 2. Verify clean direct NVFP4 -> VQ4D-u8 weights (6.05 GiB) + 600-step recovery LoRA (51 MiB)
    vq_path = Path(vq4d_src)
    lora_path = Path(lora_src)
    assert (vq_path / "L23.vq4d").exists(), f"Missing {vq_path / 'L23.vq4d'}"
    assert (lora_path / "adapter_model.safetensors").exists(), f"Missing {lora_path / 'adapter_model.safetensors'}"

    (stage / "README.md").write_text(MODEL_CARD, encoding="utf-8")

    print(f"[hf] [1/3] Uploading non-expert stack + README.md -> https://huggingface.co/{repo_id} ...", flush=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(stage),
        commit_message="Add Majorana non-expert stack, tokenizer, and model card",
    )
    print("[hf] [2/3] Uploading recovery LoRA (51 MiB) -> lora/ ...", flush=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(lora_path),
        path_in_repo="lora",
        commit_message="Add 600-step KL-distilled r=32 VQ4D recovery LoRA",
    )
    print("[hf] [3/3] Uploading 24-layer VQ4D-u8 weights (6.05 GiB) -> vq4d/ ...", flush=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(vq_path),
        path_in_repo="vq4d",
        commit_message="Add 24-layer direct NVFP4 -> VQ4D-u8 AoSoA16 expert weights (2.125 bpw)",
    )

    elapsed = round(time.time() - t0, 1)
    url = f"https://huggingface.co/{repo_id}"
    print(f"[hf] DONE in {elapsed}s -> {url}", flush=True)
    return {"url": url, "elapsed_s": elapsed}


@app.local_entrypoint()
def main(
    repo_id: str = "ufadev/Inkling-2-Mini-VQ4D-u8",
    private: bool = False,
    card_only: bool = False,
) -> None:
    res = upload_bundle.remote(repo_id=repo_id, private=private, card_only=card_only)
    print("RESULT:", res)
