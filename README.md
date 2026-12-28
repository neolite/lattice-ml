# lattice-ml

![CI](https://github.com/neolite/lattice-ml/actions/workflows/ci.yml/badge.svg)
![Zig 0.17](https://img.shields.io/badge/Zig-0.17-F7A41D?logo=zig&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-M1--M5-000000?logo=apple&logoColor=white)
![Metal](https://img.shields.io/badge/Backend-Raw_Metal_+_CUDA_SM89/SM120-0071E3)
![Dependencies](https://img.shields.io/badge/External_Deps-Zero-2EA043)
![License: MIT](https://img.shields.io/badge/License-MIT-blue)

**Minimal, zero-dependency Hybrid Lattice Vector Quantization (`VQ4D-u8` / `VQ4D-9b-sgn` / `VQ4D-10b-sgn` / `VQ8D-u8`) inference engine in Zig + raw Metal & zero-SDK CUDA.**

Runs **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B Looped MoE)** at **`25.29 tok/s`** on an **Apple M1 Pro 16 GB** (`1.2 MB` standalone binary, `0.00 ms` SSD) — **2.50× faster than Fermion Neutrino-2 (`10.10 tok/s`)** and **2.41× faster than Ollama (`10.51 tok/s`)**, and **`5.02 ms/tok` (`161.9 GB/s`) MoE** on an **NVIDIA RTX 4060 8 GB** (PTX 8.0 forward-compatible with **RTX 5080 / 5090 `sm_120`**).

- **Zero external dependencies:** No Python, no PyTorch, no MLX, no `llama.cpp`, no CUDA Toolkit (`nvcc`) required at runtime. Single `1.2 MB` macOS binary (`lattice`) and `1.4 MB` Windows/Linux zero-SDK CUDA binary (`nvcuda.dll` / `libcuda.so.1`).
- **v0.2 Hybrid SRAM Codebooks (`VQ2H`):** Per-layer automatic dispatch between `VQ4D-u8` (`2.125 bpw`, `2 KB` LUT), `VQ4D-9b-sgn` (`2.375 bpw`, `11.64 dB`, `2 KB` LUT), `VQ4D-10b-sgn` (`2.625 bpw`, `13.08 dB`, `4 KB` LUT), and `VQ8D-u8` (`1.125 bpw`, `4 KB` LUT) — all `half4` in GPU SRAM with exact orthogonal block-FWHT (`H_768` / `H_384`).
- **Zero-Overhead Recovery LoRA:** Merges `r=32` KL-distilled attention LoRA projections directly into `Q8_0` weights at load time (`0` extra runtime dispatches).
- **64K / 128K Context in 16 GB RAM:** `--kv-k4v2` compresses global KV cache to `6.375 KB/tok` (`5.1×` smaller than FP16 — only `+0.41 GiB` for 64K ctx, `+0.83 GiB` for 128K ctx).

---

## Pre-Quantized Models (Hugging Face & ModelScope AI)

All bundles are **self-contained** (include `vq4d/` weights, `lora/` KL-distilled recovery adapter, `packed/` non-expert stack, and `tokenizer.json`):

| Variant | Format (Core / Outer) | Total Size | Best For | Hugging Face | ModelScope AI |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`v3 W3-Ultra`** *(Near-Lossless BF16 Parity)* | Core `VQ4D-12b-sgn` (**`16.06 dB`**) + Outer `VQ4D-10b-sgn` (**`13.10 dB`**) + Mixed KL-LoRA (`+ lora_abliterated/`) | **`~9.0 GiB`** | **16+ GB Apple Silicon** & **12–24 GB NVIDIA GPU** (`+0.26` PPL vs BF16!) | [`ufadev/Inkling-2-Mini-VQ4D-v3-W3-Ultra`](https://huggingface.co/ufadev/Inkling-2-Mini-VQ4D-v3-W3-Ultra) | [`ufadev/Inkling-2-Mini-VQ4D-v3-W3-Ultra`](https://www.modelscope.ai/models/ufadev/Inkling-2-Mini-VQ4D-v3-W3-Ultra) |
| **`v3 W3`** *(Flagship 8.3 GiB)* | Core `VQ4D-12b-sgn` (`3.125 bpw`, **`16.06 dB`**) + Outer `VQ4D-u8` (`10.20 dB`) + Mixed KL-LoRA | **`~8.32 GiB`** | **16+ GB Apple Silicon (M1–M5)** & **RTX 5080 / 4090** | [`ufadev/Inkling-2-Mini-VQ4D-v3-W3`](https://huggingface.co/ufadev/Inkling-2-Mini-VQ4D-v3-W3) | [`ufadev/Inkling-2-Mini-VQ4D-v3-W3`](https://www.modelscope.ai/models/ufadev/Inkling-2-Mini-VQ4D-v3-W3) |
| **`v0.2 Mobile-Pro`** *(iPhone 15 Pro Max / 8 GB Mac)* | 6 sensitive layers `VQ4D-u8` (`10.2 dB`) + `VQ8D-11b-sgn`/`VQ8D-u8` + `r=64` Mixed KL-LoRA | **`~5.1 GiB`** | **iPhone 15 Pro Max (8 GB)**, **8 GB Mac**, **RTX 4060 8 GB** | [`ufadev/Inkling-2-Mini-VQ4D-v2-Mobile`](https://huggingface.co/ufadev/Inkling-2-Mini-VQ4D-v2-Mobile) | [`ufadev/Inkling-2-Mini-VQ4D-v2-Mobile`](https://www.modelscope.ai/models/ufadev/Inkling-2-Mini-VQ4D-v2-Mobile) |
| **`v0.2 Compact`** *(Recommended for 8 GB VRAM)* | Core `VQ4D-9b-sgn` (`11.64 dB`) + Outer `VQ8D-u8` (`1.125 bpw`) + Mixed KL-LoRA (`+ lora_abliterated/`) | **`~5.84 GiB`** | **RTX 4060 8 GB Windows** (100% in VRAM even with 600 MB DWM!) & 8–16 GB Mac | [`ufadev/Inkling-2-Mini-VQ4D-v2-Compact`](https://huggingface.co/ufadev/Inkling-2-Mini-VQ4D-v2-Compact) | [`ufadev/Inkling-2-Mini-VQ4D-v2-Compact`](https://www.modelscope.ai/models/ufadev/Inkling-2-Mini-VQ4D-v2-Compact) |
| **`v0.2 Quality`** *(Highest Accuracy)* | Core `VQ4D-10b-sgn` (`13.08 dB`) + Outer `VQ4D-u8` (`10.20 dB`) + 400-step KL-LoRA | **`~7.62 GiB`** | **16+ GB Apple Silicon** & **RTX 5080 / 4090 (16–24 GB VRAM)** | [`ufadev/Inkling-2-Mini-VQ4D-v2-Quality`](https://huggingface.co/ufadev/Inkling-2-Mini-VQ4D-v2-Quality) | [`ufadev/Inkling-2-Mini-VQ4D-v2-Quality`](https://www.modelscope.ai/models/ufadev/Inkling-2-Mini-VQ4D-v2-Quality) |
| **`v0.1 VQ4D-u8`** *(Baseline)* | Uniform `VQ4D-u8` (`2.125 bpw`, `10.15 dB`) + 600-step KL-LoRA | `~7.10 GiB` | 16 GB Apple Silicon (`25.29 tok/s`, `27/30` 90.0%) | [`ufadev/Inkling-2-Mini-VQ4D-u8`](https://huggingface.co/ufadev/Inkling-2-Mini-VQ4D-u8) | — |

---

## How to Download Weights

### Option 1 — Hugging Face (Fast Multi-Thread Xet)

```sh
# macOS / Linux:
HF_XET_HIGH_PERFORMANCE=1 hf download ufadev/Inkling-2-Mini-VQ4D-v2-Compact \
  --local-dir models/Inkling-2-Mini-VQ4D-v2-Compact

# Or v0.2 Quality (for 16+ GB Mac / RTX 5080):
HF_XET_HIGH_PERFORMANCE=1 hf download ufadev/Inkling-2-Mini-VQ4D-v2-Quality \
  --local-dir models/Inkling-2-Mini-VQ4D-v2-Quality
```

```powershell
# Windows PowerShell (add $env:HF_ENDPOINT="https://hf-mirror.com" if HF is throttled):
$env:HF_XET_HIGH_PERFORMANCE="1"
hf download ufadev/Inkling-2-Mini-VQ4D-v2-Compact --local-dir models\Inkling-2-Mini-VQ4D-v2-Compact
```

### Option 2 — ModelScope AI (`modelscope.ai`)

```sh
# macOS / Linux:
MODELSCOPE_ENDPOINT=https://www.modelscope.ai \
  modelscope download --model ufadev/Inkling-2-Mini-VQ4D-v2-Compact \
  --local_dir models/Inkling-2-Mini-VQ4D-v2-Compact
```

```powershell
# Windows PowerShell:
$env:MODELSCOPE_ENDPOINT="https://www.modelscope.ai"
modelscope download --model ufadev/Inkling-2-Mini-VQ4D-v2-Compact --local_dir models\Inkling-2-Mini-VQ4D-v2-Compact
```

---

## Quick Start

### 1. macOS (Apple Silicon M1–M5, 16+ GB RAM)

**Prebuilt Standalone Binary (`1.2 MB`, zero dependencies, no Zig required):**

```sh
# Download standalone binary
curl -fL https://github.com/neolite/lattice-ml/releases/latest/download/lattice-macos-arm64 -o lattice
chmod +x lattice
xattr -d com.apple.quarantine ./lattice 2>/dev/null || true

# Start OpenAI + Anthropic compatible HTTP chat server (64K ctx via --kv-k4v2)
./lattice serve models/Inkling-2-Mini-VQ4D-v2-Quality \
  --lora models/Inkling-2-Mini-VQ4D-v2-Quality/lora \
  --port 8089 --ctx 65536 --kv-k4v2

# Or run a single CLI prompt:
./lattice run models/Inkling-2-Mini-VQ4D-v2-Quality \
  --lora models/Inkling-2-Mini-VQ4D-v2-Quality/lora \
  --prompt "Hi! Explain Apple Silicon Unified Memory in 2 sentences." \
  --tokens 128 --ctx 4096 --kv-k4v2
```

**Or build from source (requires Xcode CLT + Zig 0.17+):**

```sh
git clone https://github.com/neolite/lattice-ml.git
cd lattice-ml
make && make test
```

### 2. Windows NVIDIA CUDA (RTX 4060 8 GB / RTX 4090 / RTX 5080 / 5090)

Zero CUDA Toolkit required — loads `nvcuda.dll` directly with embedded **PTX 8.0** (automatically JIT-compiled by the NVIDIA driver to native `sm_89` Ada or `sm_120` Blackwell SASS at startup):

```powershell
# Download standalone zero-SDK Windows CUDA runner (1.4 MB, supports v0.1 & v0.2 Compact/Quality)
curl.exe -L -o lattice-cuda-run-win-sm89.exe https://github.com/neolite/lattice-ml/releases/latest/download/lattice-cuda-run-win-sm89.exe

# Run 26B Inkling-2-Mini 100% resident in RTX 4060 8 GB VRAM (no PCIe spill!):
.\lattice-cuda-run-win-sm89.exe models\Inkling-2-Mini-VQ4D-v2-Compact "Hi! Explain Apple Silicon Unified Memory in 2 sentences." 64

# Optional: 48-visit CUDA Graph MoE microbenchmark (5.02 ms/tok = 161.9 GB/s on RTX 4060)
curl.exe -L -o bench-vq4d-cuda-win-sm89.exe https://github.com/neolite/lattice-ml/releases/latest/download/bench-vq4d-cuda-win-sm89.exe
.\bench-vq4d-cuda-win-sm89.exe
```

### 3. Linux / WSL2 NVIDIA CUDA

```sh
curl -fL https://github.com/neolite/lattice-ml/releases/latest/download/lattice-cuda-run-linux-sm89 -o lattice-cuda-run
curl -fL https://github.com/neolite/lattice-ml/releases/latest/download/lattice-cuda-serve-linux-sm89 -o lattice-cuda-serve
chmod +x lattice-cuda-run lattice-cuda-serve

./lattice-cuda-run models/Inkling-2-Mini-VQ4D-u8 "Explain CUDA in 2 sentences." 64
./lattice-cuda-serve models/Inkling-2-Mini-VQ4D-u8 8089 1
```

---

## Verified Benchmarks

### Apple M1 Pro 16 GB (`MacBookPro18,3`, greedy `temp=0`, `--effort 0`)

| Engine / Model | Wired RAM | `wall_decode` | Notes |
| :--- | :---: | :---: | :--- |
| **`lattice` (`VQ4D-u8` + `lora/`, 3-pass)** | **`7.23 GiB`** | **`25.29 tok/s`** (`39.5 ms/tok`) | Direct NVFP4→VQ4D-u8 + zero-overhead merged LoRA |
| **`lattice` (`VQ4D-u8`, 2-pass + LoRA)** | **`7.21 GiB`** | **`27.57 tok/s`** (`36.3 ms/tok`) | `--loop-passes 2` (36 visits) |
| `Ollama 0.33.3` (`UD-Q2_K_XL.gguf`) | `~9.5 GiB` | `10.51 tok/s` | GGUF baseline (~2.5 bpw) |
| Fermion `Neutrino-2` (`~1.2 bpw`) | `4.84 GiB` | `10.10 tok/s` | Closed `.metallib` baseline |
| `llama.cpp 1.1.0` (`UD-Q2_K_XL.gguf`, Metal) | `~9.5 GiB` | `3.88 tok/s` | GGUF baseline |

### NVIDIA RTX 4060 8 GB (Windows 11, zero-SDK `nvcuda.dll`)

- **`bench-vq4d-cuda-win-sm89.exe` (48-visit MoE CUDA Graph):** **`5.02 ms/tok`** (`161.9 GB/s` sustained GDDR6).
- **Note on 8 GB VRAM + Windows DWM:** Windows Desktop Window Manager reserves ~600 MB VRAM. `v0.1` (`7.23 GiB`) + DWM spills slightly into Shared GPU Memory over PCIe (`~16 tok/s`); use **`v0.2 Compact` (`~5.84 GiB`)** for 100% VRAM residency with ~1.5 GiB headroom!

---

## Verified Quality Benchmarks vs Original BF16 (5× NVIDIA H100)

Apples-to-apples deterministic evaluation (`batch=1`, zero-padding) against unmodified **`thinkingmachines/Inkling-2-Mini` (BF16, ~52 GiB)** using official HuggingFace datasets. Reproducible via [`scripts/modal_bench_verified.py`](scripts/modal_bench_verified.py) — full JSON report in [`benchmarks/verified_h100_results.json`](benchmarks/verified_h100_results.json):

| Model | Size | Core / Outer SQNR | WikiText-2 PPL (Δ) | KL vs BF16 | Top-1 / Top-5 | MMLU (300Q) | ARC-C (200Q) | GSM8K PPL | HumanEval PPL (164Q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BF16` Baseline** | `~52 GiB` | `BF16` | **`8.2841`** (`+0.00`) | `0.0000` | `100.0% / 100.0%` | `79.0%` (237/300) | `66.5%` (133/200) | `2.4231` | `1.3974` |
| **`v3-W3-Ultra`** *(Near-Lossless)* | **`~9.0 GiB`** | **`16.06 / 13.10 dB`** | **`8.5450`** (**`+0.26`**) | **`0.0453`** | **`90.4% / 99.6%`** | `78.0%` (234/300) | `63.5%` (127/200) | **`2.3715`** | **`1.3971`** |
| **`v3-W3-Ultra` + `lora_abliterated/`** | `~9.0 GiB` | `16.06 / 13.10 dB` | `8.5666` (`+0.28`) | `0.0484` | `90.0% / 99.6%` | `78.0%` (234/300) | **`64.0%`** (128/200) | **`2.3876`** | **`1.3987`** |
| **`v3-W3`** | `8.32 GiB` | `16.06 / 10.20 dB` | `8.8805` (`+0.60`) | `0.0749` | `88.2% / 99.2%` | **`79.7%`** (239/300) | **`64.0%`** (128/200) | **`2.3943`** | `1.4010` |
| **`v2-Quality`** | `7.62 GiB` | `13.08 / 10.20 dB` | `8.9737` (`+0.69`) | `0.0859` | `87.1% / 99.0%` | `78.3%` (235/300) | `64.0%` (128/200) | `2.4999` | `1.4077` |
| **`v2-Compact`** *(8 GB VRAM)* | `5.84 GiB` | `11.64 / 4.94 dB` | `11.2085` (`+2.92`) | `0.2841` | `77.5% / 95.4%` | `73.7%` (221/300) | `53.0%` (106/200) | **`2.2993`** | `1.4368` |
| **`v2-Compact` + `lora_abliterated/`** | `5.84 GiB` | `11.64 / 4.94 dB` | `11.2121` (`+2.93`) | `0.2872` | `77.1% / 95.2%` | `74.0%` (222/300) | `52.0%` (104/200) | **`2.3153`** | `1.4378` |
| **`v2-Mobile-Pro`** *(iPhone / 8 GB)* | **`~5.1 GiB`** | `7.67 / 6.72 dB` | `11.3603` (`+3.08`) | `0.2912` | `76.0% / 95.1%` | `69.7%` (209/300) | `58.5%` (117/200) | **`2.2941`** | `1.4452` |

- **`v3-W3` (`6.2×` smaller than BF16)** matches or beats BF16 on **MMLU (`79.7%` vs `79.0%`)**, **GSM8K (`2.394` vs `2.423`)**, and **HumanEval (`1.401` vs `1.397`, +0.26%)**, with **`99.15%` Top-5** agreement on WikiText-2.

### End-to-End Local HTTP Suite (30-Task Automated Check)

Reproducible via [`scripts/bench_quality_30.py`](scripts/bench_quality_30.py) (`temp=0`, `max_tokens=256`, 10 math + 10 subprocess unit-tested Python + 10 reasoning/factual/Russian tasks via HTTP `/v1/chat/completions`):

| Variant | Math | Python (`assert` tests) | Reason / RU | **Total** | **E2E HTTP Speed** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`lattice` (`VQ4D-u8` + Recovery LoRA)** | **`10/10`** | **`7/10`** | **`10/10`** | **`27/30 (90.0%)`** | **`22.45 tok/s`** |
| `Majorana-1` native (`1.72 bpw` trellis) | `10/10` | `4/10` | `10/10` | `24/30 (80.0%)` | `13.74 tok/s` |
| `lattice` (`VQ4D-u8`, no LoRA) | `10/10` | `3/10` | `10/10` | `23/30 (76.7%)` | `24.05 tok/s` |

---

## OpenAI / Anthropic HTTP API & Troubleshooting

```sh
curl --noproxy '*' http://127.0.0.1:8089/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Inkling-2-Mini-VQ4D","messages":[{"role":"user","content":"Explain Unified Memory in 2 sentences."}],"max_tokens":160}'
```

- **macOS Gatekeeper warning:** run `xattr -d com.apple.quarantine ./lattice`.
- **Proxy intercepting localhost:** pass `--noproxy '*'` to `curl` when calling `127.0.0.1:8089`.
- **Slow decode (`< 5 tok/s`) on 16 GB Mac:** ensure at least `8 GiB` free SSD space and close heavy browsers so macOS doesn't swap wired memory.

---

## Architecture

```text
lattice-ml/
├── Makefile                        # Single-command zero-dependency build (`make && make test`)
├── src/
│   ├── main.zig                    # Unified CLI: `lattice run` | `lattice serve`
│   ├── engine.zig                  # 48-visit Inkling Looped MoE engine + LoRA Q8 merge
│   ├── schedule.zig                # 48-visit prelude / looped-core x3 / coda walk
│   ├── weights/majorana_packed.zig # VQ4D-u8 (v0.1) + VQ2H (v0.2 hybrid) AoSoA16 loader
│   ├── tokenizer.zig               # Pure Zig o200k byte-level BPE tokenizer
│   ├── safetensors.zig             # Cross-platform zero-copy safetensors reader
│   ├── http_server.zig             # OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`
│   ├── metal_compute.{h,m}         # Minimal Objective-C Metal host wrapper
│   ├── kernels/lattice.metal       # Embedded MSL shaders (VQ4D-u8, VQ4D-9b/10b, VQ8D-u8, FWHT, K4V2)
│   └── cuda/                       # Zero-SDK CUDA Driver API + SM 8.9 PTX 8.0 kernels
├── dist/cuda/                      # Prebuilt zero-SDK CUDA SM 8.9 binaries
└── scripts/                        # quantize_vq4d.py, eval_quality.py, bench_quality_30.py, modal_train_vq4d_lora.py
```

## License

MIT
