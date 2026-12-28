#!/usr/bin/env python3
"""
modal_bench_verified.py — Fast, 100% deterministic verified quality benchmark on Modal H100
comparing original BF16 thinkingmachines/Inkling-2-Mini against all Lattice VQ models in parallel (~6 min total):
  - BF16 Baseline (thinkingmachines/Inkling-2-Mini)
  - v3-W3         (~8.32 GiB: Core VQ4D-12b-sgn mode=5 + Outer VQ4D-u8 + KL-LoRA)
  - v2-Quality    (~7.62 GiB: Core VQ4D-10b-sgn mode=2 + Outer VQ4D-u8 + KL-LoRA)
  - v2-Compact    (~5.84 GiB: Core VQ4D-9b-sgn  mode=1 + Outer VQ8D-u8 + KL-LoRA)
  - v2-Mobile     (~4.40 GiB: Core VQ8D-11b-sgn mode=4 + Outer VQ8D-u8 + KL-LoRA)

5 Verified Standard Benchmarks (zero-padding batch=1, official HuggingFace datasets):
  1. WikiText-2 Test PPL (16,352 tokens) + KL-div & Top-1/Top-5 vs BF16
  2. MMLU Test (300 stratified questions across all 57 subjects, 0-shot log-prob A/B/C/D)
  3. ARC-Challenge Test (200 questions, standard lm-eval-harness acc_norm)
  4. GSM8K Test (100 problems, teacher-forced CoT + answer NLL / PPL)
  5. HumanEval (all 164 problems, teacher-forced canonical Python solution NLL / PPL)

Usage:
  uvx --from 'modal[api-proxy-support]' modal run --detach scripts/modal_bench_verified.py
"""
from __future__ import annotations

import json
import modal

app = modal.App("lattice-verified-bench-v2")
vol = modal.Volume.from_name("inkling-distill-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch",
        "numpy",
        "peft",
        "datasets",
        "accelerate",
        "safetensors",
        "huggingface_hub>=0.28.0",
        "pillow",
        "git+https://github.com/huggingface/transformers.git",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_XET_HIGH_PERFORMANCE": "1",
    })
    .add_local_file("scripts/quantize_vq4d.py", "/app/quantize_vq4d.py")
)

MODELS = [
    ("BF16", None, None),
    ("v3-W3", "/vol/v3_w3_hybrid", "ufadev/Inkling-2-Mini-VQ4D-v3-W3"),
    ("v2-Quality", "/vol/v2_quality", "ufadev/Inkling-2-Mini-VQ4D-v2-Quality"),
    ("v2-Compact", "/vol/v2_compact", "ufadev/Inkling-2-Mini-VQ4D-v2-Compact"),
    ("v2-Mobile", "/vol/v2_mobile_qad", "ufadev/Inkling-2-Mini-VQ4D-v2-Mobile"),
]


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def eval_one_model(
    name: str,
    vol_dir: str | None,
    hf_repo: str | None,
    n_wt_chunks: int = 32,
    n_mmlu: int = 300,
    n_arc: int = 200,
    n_gsm: int = 100,
    n_he: int = 164,
) -> dict:
    import inspect
    import math
    import struct
    import sys
    import time
    from pathlib import Path

    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/app")
    import quantize_vq4d as qv

    t0_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    model_id = "thinkingmachines/Inkling-2-Mini"
    bench_dir = Path("/vol/bench_verified")
    bench_dir.mkdir(parents=True, exist_ok=True)
    teacher_wt_path = bench_dir / f"bf16_wt2_c{n_wt_chunks}.pt"

    print(f"[{name}] GPU: {torch.cuda.get_device_name(0)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    try:
        from transformers import Inkling2LoopForConditionalGeneration
        model_cls = Inkling2LoopForConditionalGeneration
    except ImportError:
        model_cls = AutoModelForCausalLM

    model = model_cls.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    model.eval()

    # ------------------------------------------------------------------
    # Dequantize VQ2H (modes 0..5) + merge KL-LoRA if quantized
    # ------------------------------------------------------------------
    core_sqnr_db = None
    outer_sqnr_db = None
    has_lora = False

    if vol_dir is not None or hf_repo is not None:
        src_dir = Path(vol_dir) if vol_dir else None
        if src_dir is None or not (src_dir / "vq4d" / "L00.vq4d").exists():
            print(f"[{name}] Downloading {hf_repo} (vq4d/ + lora/)...", flush=True)
            dl = snapshot_download(
                repo_id=hf_repo,
                allow_patterns=["vq4d/*", "lora/*"],
                local_dir=f"/tmp/model_{name}",
            )
            src_dir = Path(dl)

        vq_dir = src_dir / "vq4d"
        lora_dir = src_dir / "lora"
        q_v1 = qv.TorchVQ4DQuantizer("cuda")
        h12_fwd = torch.tensor(
            (qv.MAJORANA_H12 * (1.0 / math.sqrt(12.0))).astype(np.float32),
            dtype=torch.float32, device=device,
        )

        def unpack_signs(bits_u8: np.ndarray) -> torch.Tensor:
            b = torch.tensor(bits_u8, dtype=torch.int32, device=device)[:, None]
            shifts = torch.arange(7, -1, -1, dtype=torch.int32, device=device)
            return ((((b >> shifts[None, :]) & 1).float() * 2.0) - 1.0).reshape(-1)

        def fwht_inverse(y_hat: torch.Tensor, su: torch.Tensor, sv: torch.Tensor, block_out: int, block_in: int) -> torch.Tensor:
            M, K = y_hat.shape
            sub_in = block_in // 12
            sub_out = block_out // 12
            y_hat = y_hat.reshape(M, K // block_in, 12, sub_in)
            y_hat = q_v1._fwht_pow2_last(y_hat)
            y_hat = torch.matmul(h12_fwd, y_hat).reshape(M, K)
            y_hat = y_hat.T.reshape(K, M // block_out, 12, sub_out)
            y_hat = q_v1._fwht_pow2_last(y_hat)
            y_hat = torch.matmul(h12_fwd, y_hat).reshape(K, M).T
            return (y_hat * su[None, :]) * sv[:, None]

        def dequant_proj(w_ao_np, h_ao_np, s_ao_np, lut_t, mode, M, K, su_b, sv_b, block_out, block_in):
            w_u32 = torch.tensor(w_ao_np, dtype=torch.int64, device=device).permute(0, 2, 1).reshape(M, -1)
            s_f32 = torch.tensor(s_ao_np, dtype=torch.float16, device=device).permute(0, 2, 1).reshape(M, K // 128).float()
            lo = torch.stack([
                w_u32 & 0xFF,
                (w_u32 >> 8) & 0xFF,
                (w_u32 >> 16) & 0xFF,
                (w_u32 >> 24) & 0xFF,
            ], dim=2)

            if mode == 0:
                idx = lo.reshape(M, K // 4)
                w_q = lut_t[idx].reshape(M, K // 128, 128)
            elif mode == 1:
                h_u32 = torch.tensor(h_ao_np, dtype=torch.int64, device=device).permute(0, 2, 1).reshape(M, K // 128)
                shifts = torch.arange(32, dtype=torch.int64, device=device)
                sgn_bits = ((h_u32[:, :, None] >> shifts[None, None, :]) & 1).reshape(M, K // 4)
                idx = lo.reshape(M, K // 4)
                w_q = lut_t[idx] * torch.where(sgn_bits == 1, -1.0, 1.0)[:, :, None]
                w_q = w_q.reshape(M, K // 128, 128)
            elif mode == 2:
                h_u32 = torch.tensor(h_ao_np, dtype=torch.int64, device=device).permute(0, 2, 1).reshape(M, (K // 128) * 2)
                shifts = torch.arange(0, 32, 2, dtype=torch.int64, device=device)
                pairs = ((h_u32[:, :, None] >> shifts[None, None, :]) & 3).reshape(M, K // 4)
                hi1 = pairs & 1
                sgn_bits = (pairs >> 1) & 1
                idx = lo.reshape(M, K // 4) | (hi1 << 8)
                w_q = lut_t[idx] * torch.where(sgn_bits == 1, -1.0, 1.0)[:, :, None]
                w_q = w_q.reshape(M, K // 128, 128)
            elif mode == 3:
                idx = lo.reshape(M, K // 8)
                w_q = lut_t[idx].reshape(M, K // 128, 128)
            elif mode == 4:
                h_u32 = torch.tensor(h_ao_np, dtype=torch.int64, device=device).permute(0, 2, 1).reshape(M, (K // 128) * 2)
                shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=device)
                nibs = ((h_u32[:, :, None] >> shifts[None, None, :]) & 0xF).reshape(M, K // 8)
                hi2 = nibs & 3
                sgn_bits = (nibs >> 2) & 1
                idx = lo.reshape(M, K // 8) | (hi2 << 8)
                w_q = lut_t[idx] * torch.where(sgn_bits == 1, -1.0, 1.0)[:, :, None]
                w_q = w_q.reshape(M, K // 128, 128)
            elif mode == 5:
                h_u32 = torch.tensor(h_ao_np, dtype=torch.int64, device=device).permute(0, 2, 1).reshape(M, (K // 128) * 4)
                shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=device)
                nibs = ((h_u32[:, :, None] >> shifts[None, None, :]) & 0xF).reshape(M, K // 4)
                hi3 = nibs & 7
                sgn_bits = (nibs >> 3) & 1
                idx = lo.reshape(M, K // 4) | (hi3 << 8)
                w_q = lut_t[idx] * torch.where(sgn_bits == 1, -1.0, 1.0)[:, :, None]
                w_q = w_q.reshape(M, K // 128, 128)
            else:
                raise ValueError(f"Unsupported VQ2H mode={mode}")

            y_hat = (w_q * s_f32[:, :, None]).reshape(M, K)
            return fwht_inverse(y_hat, unpack_signs(su_b), unpack_signs(sv_b), block_out, block_in).to(torch.bfloat16)

        t_dq = time.time()
        expert_mods = [(n, m) for n, m in model.named_modules() if n.endswith(".mlp.experts")]
        assert len(expert_mods) == 24
        core_sq, outer_sq = [], []
        n_exp = 128

        with torch.no_grad():
            for L, (_, exp_mod) in enumerate(expert_mods):
                gu_p, dn_p = exp_mod.gate_up_proj, exp_mod.down_proj
                fwd_src = inspect.getsource(type(exp_mod).forward)
                gu_is_transposed = (dn_p.shape[1] == 1152 and dn_p.shape[2] == 2304) or ("F.linear" not in fwd_src and "@ self.gate_up_proj" in fwd_src)
                gu_is_interleaved = ("::2" in fwd_src)

                raw = (vq_dir / f"L{L:02d}.vq4d").read_bytes()
                signs_raw = np.fromfile(vq_dir / f"L{L:02d}.signs", dtype=np.uint8)

                if raw[:4] == b"VQ2H":
                    _, mode, lut_bytes, _ = struct.unpack("<4sIII", raw[:16])
                    dim = 8 if mode in (3, 4) else 4
                    lut_np = np.frombuffer(raw[16:16 + lut_bytes], dtype=np.float16).reshape(-1, dim)
                    lut_t = torch.tensor(lut_np, dtype=torch.float32, device=device)
                    off = 16 + lut_bytes
                else:
                    mode = 0
                    lut_t = q_v1.lut
                    off = 0

                specs = (
                    (1152, 2304, 384, 768, 288, 144),
                    (1152, 2304, 384, 768, 288, 144),
                    (2304, 1152, 768, 384, 144, 288),
                )
                w_list, h_list, s_list = [], [], []
                for M, K, _, _, _, _ in specs:
                    w_cols = (K // 32) if mode in (3, 4) else (K // 16)
                    w_n = n_exp * (M // 16) * w_cols * 16
                    w_arr = np.frombuffer(raw[off:off + w_n * 4], dtype=np.uint32).reshape(n_exp, M // 16, w_cols, 16)
                    w_list.append(w_arr)
                    off += w_n * 4

                if mode in (1, 2, 4, 5):
                    h_mult = 1 if mode == 1 else (2 if mode in (2, 4) else 4)
                    for M, K, _, _, _, _ in specs:
                        h_cols = (K // 128) * h_mult
                        h_n = n_exp * (M // 16) * h_cols * 16
                        h_arr = np.frombuffer(raw[off:off + h_n * 4], dtype=np.uint32).reshape(n_exp, M // 16, h_cols, 16)
                        h_list.append(h_arr)
                        off += h_n * 4
                else:
                    h_list = [None, None, None]

                for M, K, _, _, _, _ in specs:
                    s_cols = K // 128
                    s_n = n_exp * (M // 16) * s_cols * 16
                    s_arr = np.frombuffer(raw[off:off + s_n * 2], dtype=np.float16).reshape(n_exp, M // 16, s_cols, 16)
                    s_list.append(s_arr)
                    off += s_n * 2

                s_stride = 1296
                for eid in range(n_exp):
                    sb = eid * s_stride
                    W13_orig = gu_p.data[eid].T.contiguous() if gu_is_transposed else gu_p.data[eid]
                    Wg_orig = W13_orig[0::2] if gu_is_interleaved else W13_orig[:1152]

                    Wg_h = dequant_proj(
                        w_list[0][eid], None if h_list[0] is None else h_list[0][eid], s_list[0][eid],
                        lut_t, mode, 1152, 2304,
                        signs_raw[sb:sb + 288], signs_raw[sb + 288:sb + 432], 384, 768
                    )
                    Wu_h = dequant_proj(
                        w_list[1][eid], None if h_list[1] is None else h_list[1][eid], s_list[1][eid],
                        lut_t, mode, 1152, 2304,
                        signs_raw[sb + 432:sb + 720], signs_raw[sb + 720:sb + 864], 384, 768
                    )
                    Wd_h = dequant_proj(
                        w_list[2][eid], None if h_list[2] is None else h_list[2][eid], s_list[2][eid],
                        lut_t, mode, 2304, 1152,
                        signs_raw[sb + 864:sb + 1008], signs_raw[sb + 1008:sb + 1296], 768, 384
                    )

                    if eid == 0:
                        rel = (Wg_orig.float() - Wg_h.float()).norm() / Wg_orig.float().norm()
                        (core_sq if 6 <= L <= 17 else outer_sq).append(-20.0 * math.log10(max(rel.item(), 1e-9)))

                    if gu_is_interleaved:
                        W13_h = torch.empty_like(W13_orig)
                        W13_h[0::2], W13_h[1::2] = Wg_h, Wu_h
                    else:
                        W13_h = torch.cat([Wg_h, Wu_h], dim=0)
                    gu_p.data[eid].copy_(W13_h.T if gu_is_transposed else W13_h)
                    dn_p.data[eid].copy_(Wd_h.T if gu_is_transposed else Wd_h)

        core_sqnr_db = round(sum(core_sq) / len(core_sq), 2)
        outer_sqnr_db = round(sum(outer_sq) / len(outer_sq), 2)
        print(f"[{name}] Dequantized 24L in {time.time()-t_dq:.1f}s | Core SQNR={core_sqnr_db} dB, Outer SQNR={outer_sqnr_db} dB", flush=True)

        if (lora_dir / "adapter_config.json").exists():
            print(f"[{name}] Loading & merging KL-LoRA from {lora_dir}...", flush=True)
            model = PeftModel.from_pretrained(model, str(lora_dir))
            model = model.merge_and_unload()
            model.eval()
            has_lora = True

    # ------------------------------------------------------------------
    # Benchmark 1: WikiText-2 Test PPL + KL + Top-1/Top-5 vs BF16
    # ------------------------------------------------------------------
    t_wt = time.time()
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_text = "\n\n".join(x["text"] for x in wt_ds if x["text"].strip())
    wt_ids = tokenizer.encode(wt_text, add_special_tokens=False)
    seq_len = 512
    chunks = [wt_ids[i * seq_len:(i + 1) * seq_len] for i in range(n_wt_chunks)]

    total_nll, total_toks = 0.0, 0
    teacher_cache = None if name == "BF16" else (torch.load(teacher_wt_path, map_location="cpu") if teacher_wt_path.exists() else None)
    save_vals, save_idx = [], []
    kl_sum, top1_hits, top5_hits, kl_toks = 0.0, 0, 0, 0

    with torch.no_grad():
        for ci, ch in enumerate(chunks):
            inp = torch.tensor([ch], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0].float()
            loss = F.cross_entropy(logits[:-1], inp[0, 1:], reduction="sum")
            total_nll += float(loss.item())
            total_toks += (seq_len - 1)

            if name == "BF16":
                vals, idxs = torch.topk(logits, k=64, dim=-1)
                save_vals.append(vals.to(torch.float16).cpu())
                save_idx.append(idxs.to(torch.int32).cpu())
            elif teacher_cache is not None:
                t_vals = teacher_cache["vals"][ci].to(device, dtype=torch.float32)
                t_idx = teacher_cache["idx"][ci].to(device, dtype=torch.long)
                s_top = logits.gather(-1, t_idx)
                p_t = F.softmax(t_vals, dim=-1)
                log_p_s = F.log_softmax(s_top, dim=-1)
                kl = F.kl_div(log_p_s, p_t, reduction="sum")
                kl_sum += float(kl.item())
                s_pred1 = logits.argmax(dim=-1)
                t_pred1 = t_idx[:, 0]
                top1_hits += int((s_pred1 == t_pred1).sum().item())
                s_top5 = logits.topk(5, dim=-1).indices
                top5_hits += int((s_top5 == t_pred1[:, None]).any(dim=-1).sum().item())
                kl_toks += seq_len

    wt_ppl = math.exp(total_nll / total_toks)
    if name == "BF16":
        if not teacher_wt_path.exists():
            torch.save({"vals": save_vals, "idx": save_idx, "ppl": wt_ppl}, teacher_wt_path)
            vol.commit()
        wt_kl, wt_top1, wt_top5 = 0.0, 100.0, 100.0
    elif kl_toks > 0:
        wt_kl = kl_sum / kl_toks
        wt_top1 = 100.0 * top1_hits / kl_toks
        wt_top5 = 100.0 * top5_hits / kl_toks
    else:
        wt_kl, wt_top1, wt_top5 = None, None, None
    print(f"[{name}] WikiText-2 ({total_toks} tok): PPL={wt_ppl:.4f} | KL={wt_kl} | Top1={wt_top1}% ({time.time()-t_wt:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # Benchmark 2: MMLU Test (300 stratified questions, 0-shot A/B/C/D)
    # ------------------------------------------------------------------
    t_mmlu = time.time()
    mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
    step_m = max(1, len(mmlu_ds) // n_mmlu)
    mmlu_indices = list(range(0, len(mmlu_ds), step_m))[:n_mmlu]
    # Get token IDs for " A", " B", " C", " D"
    choice_ids = [tokenizer.encode(f" {ch}", add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    mmlu_correct = 0
    with torch.no_grad():
        for idx_m in mmlu_indices:
            row = mmlu_ds[idx_m]
            c = row["choices"]
            prompt = (
                f"The following is a multiple choice question about {row['subject'].replace('_', ' ')}.\n\n"
                f"{row['question']}\n"
                f"A. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:"
            )
            ids = tokenizer.encode(prompt, add_special_tokens=True)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            last_logits = model(input_ids=inp).logits[0, -1].float()
            scores = [float(last_logits[cid].item()) for cid in choice_ids]
            pred = int(np.argmax(scores))
            if pred == int(row["answer"]):
                mmlu_correct += 1
    mmlu_acc = 100.0 * mmlu_correct / len(mmlu_indices)
    print(f"[{name}] MMLU ({len(mmlu_indices)}Q): {mmlu_correct}/{len(mmlu_indices)} = {mmlu_acc:.1f}% ({time.time()-t_mmlu:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # Benchmark 3: GSM8K Test (100 problems, teacher-forced solution PPL)
    # ------------------------------------------------------------------
    t_gsm = time.time()
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_nll, gsm_toks = 0.0, 0
    with torch.no_grad():
        for i in range(min(n_gsm, len(gsm_ds))):
            row = gsm_ds[i]
            q_str = f"Question: {row['question']}\nAnswer:"
            full_str = f"{q_str} {row['answer']}"
            q_ids = tokenizer.encode(q_str, add_special_tokens=True)
            full_ids = tokenizer.encode(full_str, add_special_tokens=True)
            ans_start = len(q_ids)
            if len(full_ids) <= ans_start:
                continue
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0].float()
            loss = F.cross_entropy(logits[ans_start - 1:-1], inp[0, ans_start:], reduction="sum")
            gsm_nll += float(loss.item())
            gsm_toks += (len(full_ids) - ans_start)
    gsm_ppl = math.exp(gsm_nll / max(gsm_toks, 1))
    print(f"[{name}] GSM8K ({n_gsm}Q, {gsm_toks} ans tok): Solution PPL={gsm_ppl:.4f} ({time.time()-t_gsm:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # Benchmark 4: HumanEval (ALL 164 problems, teacher-forced code PPL)
    # ------------------------------------------------------------------
    t_he = time.time()
    he_ds = load_dataset("openai/openai_humaneval", split="test")
    he_nll, he_toks = 0.0, 0
    with torch.no_grad():
        for i in range(min(n_he, len(he_ds))):
            row = he_ds[i]
            p_ids = tokenizer.encode(row["prompt"], add_special_tokens=True)
            full_ids = tokenizer.encode(row["prompt"] + row["canonical_solution"], add_special_tokens=True)
            sol_start = len(p_ids)
            if len(full_ids) <= sol_start:
                continue
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0].float()
            loss = F.cross_entropy(logits[sol_start - 1:-1], inp[0, sol_start:], reduction="sum")
            he_nll += float(loss.item())
            he_toks += (len(full_ids) - sol_start)
    he_ppl = math.exp(he_nll / max(he_toks, 1))
    print(f"[{name}] HumanEval ({n_he}Q, {he_toks} code tok): Code PPL={he_ppl:.4f} ({time.time()-t_he:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # Benchmark 5: ARC-Challenge Test (200 questions, acc_norm)
    # ------------------------------------------------------------------
    t_arc = time.time()
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_correct = 0
    with torch.no_grad():
        for idx_q in range(min(n_arc, len(arc_ds))):
            row = arc_ds[idx_q]
            q_text = f"Question: {row['question']}\nAnswer:"
            q_ids = tokenizer.encode(q_text, add_special_tokens=True)
            choices = row["choices"]["text"]
            labels = row["choices"]["label"]
            best_score = -1e30
            best_label = None
            for lbl, c_text in zip(labels, choices):
                full_text = f"{q_text} {c_text}"
                full_ids = tokenizer.encode(full_text, add_special_tokens=True)
                ans_start = len(q_ids)
                if len(full_ids) <= ans_start:
                    continue
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                logits = model(input_ids=inp).logits[0].float()
                log_probs = F.log_softmax(logits[ans_start - 1:-1], dim=-1)
                target = inp[0, ans_start:]
                ll = float(log_probs.gather(-1, target[:, None]).sum().item())
                score = ll / max(len(c_text), 1)
                if score > best_score:
                    best_score = score
                    best_label = lbl
            if best_label == row["answerKey"]:
                arc_correct += 1
    arc_acc = 100.0 * arc_correct / n_arc
    print(f"[{name}] ARC-Challenge ({n_arc}Q): {arc_correct}/{n_arc} = {arc_acc:.1f}% ({time.time()-t_arc:.1f}s)", flush=True)

    res = {
        "name": name,
        "core_sqnr_db": core_sqnr_db,
        "outer_sqnr_db": outer_sqnr_db,
        "has_lora": has_lora,
        "wikitext2_ppl": round(wt_ppl, 4),
        "wikitext2_kl": round(wt_kl, 4) if wt_kl is not None else None,
        "wikitext2_top1_pct": round(wt_top1, 2) if wt_top1 is not None else None,
        "wikitext2_top5_pct": round(wt_top5, 2) if wt_top5 is not None else None,
        "mmlu_acc": round(mmlu_acc, 2),
        "mmlu_hits": f"{mmlu_correct}/{len(mmlu_indices)}",
        "arc_challenge_acc": round(arc_acc, 2),
        "arc_challenge_hits": f"{arc_correct}/{n_arc}",
        "gsm8k_ppl": round(gsm_ppl, 4),
        "humaneval_ppl": round(he_ppl, 4),
        "elapsed_s": round(time.time() - t0_all, 1),
    }
    (bench_dir / f"res_v2_{name}.json").write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.function(image=image, timeout=3600, volumes={"/vol": vol})
def run_all_benchmarks(n_wt_chunks: int = 32, n_mmlu: int = 300, n_arc: int = 200, n_gsm: int = 100, n_he: int = 164) -> list[dict]:
    from pathlib import Path
    print("=== Launching ALL 5 models in parallel on 5x H100 (~6 min total!) ===", flush=True)
    handles = [
        eval_one_model.spawn(name, vdir, hfrepo, n_wt_chunks, n_mmlu, n_arc, n_gsm, n_he)
        for (name, vdir, hfrepo) in MODELS
    ]
    all_res = [h.get() for h in handles]

    bench_dir = Path("/vol/bench_verified")
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "summary_v2.json").write_text(json.dumps(all_res, indent=2))
    vol.commit()

    bf16_ppl = all_res[0]["wikitext2_ppl"]
    print("\n=== VERIFIED 5-BENCHMARK SUMMARY (vs BF16 Baseline) ===", flush=True)
    print("| Model | Core SQNR | WikiText-2 PPL (Δ) | KL vs BF16 | Top-1 % | MMLU (300) | ARC-C (200) | GSM8K PPL | HumanEval PPL |", flush=True)
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |", flush=True)
    for r in all_res:
        dppl = r["wikitext2_ppl"] - bf16_ppl
        sq = "BF16" if r["core_sqnr_db"] is None else f"{r['core_sqnr_db']} dB"
        kl_s = f"{r['wikitext2_kl']:.4f}" if r["wikitext2_kl"] is not None else "-"
        t1_s = f"{r['wikitext2_top1_pct']:.1f}%" if r["wikitext2_top1_pct"] is not None else "-"
        print(
            f"| **{r['name']}** | {sq} | {r['wikitext2_ppl']:.4f} ({dppl:+.4f}) | "
            f"{kl_s} | {t1_s} | "
            f"{r['mmlu_acc']:.1f}% ({r['mmlu_hits']}) | "
            f"{r['arc_challenge_acc']:.1f}% ({r['arc_challenge_hits']}) | "
            f"{r['gsm8k_ppl']:.4f} | {r['humaneval_ppl']:.4f} |",
            flush=True,
        )
    print("\nJSON_RESULTS=" + json.dumps(all_res), flush=True)
    return all_res


@app.local_entrypoint()
def main(n_wt_chunks: int = 32, n_mmlu: int = 300, n_arc: int = 200, n_gsm: int = 100, n_he: int = 164):
    run_all_benchmarks.remote(n_wt_chunks, n_mmlu, n_arc, n_gsm, n_he)
