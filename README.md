# lattice-ml

![CI](https://github.com/neolite/lattice-ml/actions/workflows/ci.yml/badge.svg)
![Zig 0.17](https://img.shields.io/badge/Zig-0.17-F7A41D?logo=zig&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-M1--M5-000000?logo=apple&logoColor=white)
![Metal](https://img.shields.io/badge/Backend-Raw_Metal_+_CUDA_SM89-0071E3)
![Dependencies](https://img.shields.io/badge/External_Deps-Zero-2EA043)
![License: MIT](https://img.shields.io/badge/License-MIT-blue)

**Minimal, zero-dependency Lattice Vector Quantization (`VQ4D-u8`, `2.125 bpw`) inference engine in Zig + raw Metal & zero-SDK CUDA.**

Runs **[Inkling 2 Mini](https://huggingface.co/ufadev/Inkling-2-Mini-VQ4D-u8) (26.4B Looped MoE)** at **`24.61 tok/s`** on an **Apple M1 Pro 16 GB** (`7.23 GiB` wired RAM, `0.00 ms` SSD) — **2.44× faster than Fermion Neutrino-2 (`10.10 tok/s`)** and **2.34× faster than Ollama (`10.51 tok/s`)**, with **64K–128K context** (`--kv-k4v2`) and **zero-overhead merged LoRA** (`--lora`).

- **Zero external dependencies:** No Python, no PyTorch, no MLX, no `llama.cpp`, no `dav1d`, no CUDA Toolkit (`nvcc`) required at runtime. Single standalone binary (`lattice`).
- **2 KB SRAM Codebook (`VQ4D-u8` AoSoA16):** Universal 256-centroid 4D Gaussian FP16 codebook sits 100% in GPU `threadgroup` / shared memory (`SQNR = 10.151 dB`, `2.125 bpw`) with exact orthogonal block-FWHT (`H_768` / `H_384`).
- **Zero-Overhead Recovery LoRA:** Merges `r=32` attention LoRA projections directly into `Q8_0` weights at load time (`0` extra runtime dispatches).
- **64K / 128K Context in 16 GB RAM:** `--kv-k4v2` compresses global KV cache to `6.375 KB/tok` (`5.1×` smaller than FP16 — only `+0.41 GiB` for 64K ctx, `+0.83 GiB` for 128K ctx).
- **Pre-quantized weights ready on Hugging Face:** [`ufadev/Inkling-2-Mini-VQ4D-u8`](https://huggingface.co/ufadev/Inkling-2-Mini-VQ4D-u8) (`~7.1 GiB`, includes 24-layer `vq4d/` + 600-step recovery `lora/`).

---

## Verified Benchmarks (Apple M1 Pro 16 GB, `MacBookPro18,3`)

Greedy decode (`temp=0`, `--effort 0`), real wall-clock `wall_decode`:

| Engine / Model | Wired RAM | `wall_decode` | Notes |
| :--- | :---: | :---: | :--- |
| **`lattice` (`VQ4D-u8` + `lora/`, 3-pass)** | **`7.23 GiB`** | **`24.61 tok/s`** (`40.6 ms/tok`) | Direct NVFP4→VQ4D-u8 + zero-overhead merged LoRA |
| **`lattice` (`VQ4D-u8`, 2-pass + LoRA)** | **`7.21 GiB`** | **`27.57 tok/s`** (`36.3 ms/tok`) | `--loop-passes 2` (36 visits) |
| `Ollama 0.33.3` (`UD-Q2_K_XL.gguf`) | `~9.5 GiB` | `10.51 tok/s` | GGUF baseline (~2.5 bpw, different format) |
| Fermion `Neutrino-2` (`~1.2 bpw`) | `4.84 GiB` | `10.10 tok/s` | Closed `.metallib` baseline |
| `llama.cpp 1.1.0` (`UD-Q2_K_XL.gguf`, Metal) | `~9.5 GiB` | `3.88 tok/s` | GGUF baseline |

---

## Quality Evaluation (30-Task Automated Suite + Weight Metrics)

Reproducible via [`scripts/bench_quality_30.py`](scripts/bench_quality_30.py) (`temp=0`, `max_tokens=256`, 10 math + 10 subprocess unit-tested Python + 10 reasoning/factual/Russian tasks, all run on the same M1 Pro 16 GB via HTTP `/v1/chat/completions`):

| Variant | Math | Python (`assert` tests) | Reason / RU | **Total** | **E2E HTTP Speed** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`lattice` (`VQ4D-u8` + Recovery LoRA)** | **`10/10`** | **`7/10`** | **`10/10`** | **`27/30 (90.0%)`** | **`22.45 tok/s`** |
| `Majorana-1` native (`1.72 bpw` trellis) | `10/10` | `4/10` | `10/10` | `24/30 (80.0%)` | `13.74 tok/s` |
| `lattice` (`VQ4D-u8`, no LoRA) | `10/10` | `3/10` | `10/10` | `23/30 (76.7%)` | `24.05 tok/s` |

*Note: All remaining 3 misses on `VQ4D-u8 + LoRA` (`c01, c04, c09`) hit the `max_tokens=256` budget during `<|content_thinking|>` rather than producing wrong code. The 600-step KL-distilled recovery LoRA (51 MiB, merged into `Q8_0` attention at 0% runtime cost) more than doubled Python pass rate (`3/10 → 7/10`) and beat native `Majorana-1` on both accuracy (`27/30` vs `24/30`) and speed (`+63%` E2E).*

- **Weight-level across all 9,216 expert matrices (`NVFP4/MXFP8 → VQ4D-u8`):** mean `SQNR = 10.151 dB` (`min 10.135`, `max 10.167`), mean `matvec cos = 0.9505`.
- **Teacher-forced pilot vs original ModelOpt NVFP4/MXFP8 teacher:** `95.83%` top-1 agreement (`100%` code, `95.83%` chat, `91.67%` math), mean `KL = 0.0693`.

---

## Scope, Trade-offs & Roadmap

- **Current scope (`v0.1.0`):** Reference zero-dependency `VQ4D-u8` engine focused on **Inkling 2 Mini (26.4B Looped MoE)** on Apple Silicon M1–M5 (16+ GB) and NVIDIA CUDA SM 8.9 (RTX 4060+ 8 GB, Linux/WSL2). Not a drop-in replacement for `llama.cpp` or `MLX` across arbitrary GGUF/HF architectures.
- **Honest trade-offs:** `VQ4D-u8` (`2.125 bpw`) trades a small amount of quantization precision vs 4-bit/8-bit weights in exchange for fitting a 26B model comfortably in 16 GB unified memory / 8 GB VRAM at `24.6 tok/s`. Using the bundled `lora/` recovery adapter is strongly recommended.
- **Roadmap (`v0.2`):**
  - 8D $E_8$ / `1024`-entry `int8` SRAM codebook (`1.375–1.625 bpw`) to shrink total footprint from `7.2 GiB` → `~4.8 GiB` and push M1 Pro past `28–30 tok/s`.
  - Full WikiText-2 PPL / GSM8K-100 / HumanEval-164 evals.
  - Extend `VQ4D-u8` quantization + kernels to Qwen3 / Llama MoE models.

## OpenAI / Anthropic HTTP API & Troubleshooting

```sh
curl --noproxy '*' http://127.0.0.1:8089/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Inkling-2-Mini-VQ4D-u8","messages":[{"role":"user","content":"Explain Unified Memory in 2 sentences."}],"max_tokens":160}'
```

- **macOS Gatekeeper warning on downloaded binary:** run `xattr -d com.apple.quarantine ./lattice` if macOS blocks the unsigned release binary.
- **Slow decode (`< 5 tok/s`) on 16 GB Mac:** check Activity Monitor / `df -h` — ensure at least `8 GiB` free SSD space and close heavy browsers so macOS doesn't swap wired memory.
- **Proxy intercepting localhost:** pass `--noproxy '*'` to `curl` when calling `127.0.0.1:8089`.

---

## Quick Start

### macOS (Apple Silicon M1–M5, 16+ GB RAM)

**Option A — Prebuilt Standalone Binary (zero dependencies, no Zig required):**

```sh
# 1. Download standalone `lattice` binary (2.7 MB, Apple system frameworks only)
curl -fL https://github.com/neolite/lattice-ml/releases/latest/download/lattice-macos-arm64 -o lattice
chmod +x lattice

# 2. Download pre-quantized VQ4D-u8 + recovery LoRA bundle (~7.1 GiB)
hf download ufadev/Inkling-2-Mini-VQ4D-u8 --local-dir models/Inkling-2-Mini-VQ4D-u8

# 3. Start OpenAI-compatible HTTP chat server (64K ctx, 24.66 tok/s on M1 Pro)
./lattice serve models/Inkling-2-Mini-VQ4D-u8 \
  --lora models/Inkling-2-Mini-VQ4D-u8/lora \
  --port 8089 --ctx 65536 --kv-k4v2

# Or run a single CLI prompt:
./lattice run models/Inkling-2-Mini-VQ4D-u8 \
  --lora models/Inkling-2-Mini-VQ4D-u8/lora \
  --prompt "Explain Apple Silicon Unified Memory in 2 sentences." \
  --tokens 128 --ctx 4096 --kv-k4v2
```

**Option B — Build from Source (requires Xcode CLT + Zig 0.17+):**

```sh
git clone https://github.com/neolite/lattice-ml.git
cd lattice-ml
make
```

### NVIDIA CUDA (`sm_89` / RTX 4060+ 8 GB, Linux / WSL2 / Windows)

Prebuilt zero-SDK binaries load `libcuda.so.1` / `nvcuda.dll` directly with embedded SM 8.9 PTX 8.0 (no CUDA Toolkit required):

```sh
# Linux / WSL2 full CLI & OpenAI HTTP server:
hf download ufadev/Inkling-2-Mini-VQ4D-u8 --local-dir models/Inkling-2-Mini-VQ4D-u8
./dist/cuda/lattice_cuda_run_sm89 models/Inkling-2-Mini-VQ4D-u8 "Explain CUDA in 2 sentences." 64
./dist/cuda/lattice_cuda_serve_sm89 models/Inkling-2-Mini-VQ4D-u8 8089 1

# Windows RTX 4060 48-visit VQ4D-u8 CUDA Graph benchmark:
.\dist\cuda\bench_vq4d_cuda_sm89.exe
```

---

## Quantizing Your Own Weights & Training Recovery LoRA

- **Direct `NVFP4/MXFP8/BF16 → VQ4D-u8` quantizer:** [`scripts/quantize_vq4d.py`](scripts/quantize_vq4d.py) (`--self-test` verifies `SQNR = 10.15 dB`, `2.125 bpw`, streams 1 layer at a time in `< 2 GiB` VRAM).
- **All-in-one Modal H100 quantizer + KL recovery LoRA trainer:** [`scripts/modal_train_vq4d_lora.py`](scripts/modal_train_vq4d_lora.py).
- **Quality evaluation harness (SQNR, matvec cosine, teacher-forced top-1, KL-div):** [`scripts/eval_quality.py`](scripts/eval_quality.py).

---

## Architecture

```text
lattice-ml/
├── Makefile                        # Single-command zero-dependency build (`make`)
├── src/
│   ├── main.zig                    # Unified CLI: `lattice run` | `lattice serve`
│   ├── engine.zig                  # 48-visit Inkling Looped MoE VQ4D-u8 engine + LoRA Q8 merge
│   ├── vq4d_weights.zig            # Direct VQ4D-u8 AoSoA16 loader + non-expert Q8/Q4 stack
│   ├── tokenizer.zig               # Pure Zig o200k byte-level BPE tokenizer
│   ├── safetensors.zig             # Zero-copy safetensors reader
│   ├── http_server.zig             # OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`
│   ├── metal_runtime.{h,m}         # Minimal Objective-C Metal host wrapper
│   ├── kernels/lattice.metal       # Embedded MSL shaders (VQ4D-u8, FWHT, K4V2, QSA, Q8/Q4)
│   └── cuda/                       # Zero-SDK CUDA Driver API + SM 8.9 PTX VQ4D-u8 kernels
├── dist/cuda/                      # Prebuilt zero-SDK CUDA SM 8.9 binaries (Linux/WSL2 + Windows)
└── scripts/                        # quantize_vq4d.py, eval_quality.py, modal_train_vq4d_lora.py
```

## License

MIT
