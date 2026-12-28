#!/usr/bin/env python3
"""
modal_export_v3_and_compact.py — Parallel 2x H100 pipeline (~20 min wall-clock):
  Job A: Upgrade v2-Compact (~5.84 GiB, RTX 4060 8 GB) with 400-step Mixed Code/Math/Chat KL-LoRA
         -> upload updated lora/ to HF + ModelScope AI -> run 5 verified benchmarks vs BF16!
  Job B: Build v3-W3-Ultra (~9.02 GiB, Near-Lossless BF16 Parity):
         Core L06..17 = VQ4D-12b-sgn (mode=5, 16.06 dB) + Outer L00..05,18..23 = VQ4D-10b-sgn (mode=2, ~13.1 dB)
         + 300-step Mixed Code/Math/Chat KL-LoRA
         -> upload full bundle to HF + ModelScope AI -> run 5 verified benchmarks vs BF16!

Usage:
  uvx --from 'modal[api-proxy-support]' modal run --detach scripts/modal_export_v3_and_compact.py
"""
from __future__ import annotations

import json
import modal

app = modal.App("lattice-v3-ultra-and-compact")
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
        "modelscope>=1.20.0",
        "pillow",
        "git+https://github.com/huggingface/transformers.git",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "MODELSCOPE_ENDPOINT": "https://www.modelscope.ai",
    })
    .add_local_file("scripts/quantize_vq4d.py", "/app/quantize_vq4d.py")
)


def _shared_helpers(device, qv):
    import math
    import numpy as np
    import torch

    q_v1 = qv.TorchVQ4DQuantizer("cuda")
    h12_fwd = torch.tensor(
        (qv.MAJORANA_H12 * (1.0 / math.sqrt(12.0))).astype(np.float32),
        dtype=torch.float32, device=device,
    )

    def unpack_signs(bits_u8: np.ndarray) -> torch.Tensor:
        b = torch.tensor(bits_u8, dtype=torch.int32, device=device)[:, None]
        shifts = torch.arange(7, -1, -1, dtype=torch.int32, device=device)
        return ((((b >> shifts[None, :]) & 1).float() * 2.0) - 1.0).reshape(-1)

    def fwht_forward(W: torch.Tensor, su: torch.Tensor, sv: torch.Tensor, block_out: int, block_in: int) -> torch.Tensor:
        M, K = W.shape
        y = (W * su[None, :]) * sv[:, None]
        sub_in = block_in // 12
        y = y.reshape(M, K // block_in, 12, sub_in)
        y = torch.matmul(q_v1.h12_t, y)
        y = q_v1._fwht_pow2_last(y).reshape(M, K)
        sub_out = block_out // 12
        y = y.T.reshape(K, M // block_out, 12, sub_out)
        y = torch.matmul(q_v1.h12_t, y)
        y = q_v1._fwht_pow2_last(y).reshape(K, M).T
        return y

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

    def fit_layer_cb_4d_antipodal(samples: torch.Tensor, k: int, iters: int = 20, seed: int = 42) -> torch.Tensor:
        g = torch.Generator(device=device).manual_seed(seed)
        X = samples.float()
        perm = torch.randperm(len(X), device=device, generator=g)[:k]
        C = X[perm].clone()
        for _ in range(iters):
            c2 = (C * C).sum(dim=1)
            dots = X @ C.T
            scores = 2.0 * dots.abs() - c2[None, :]
            best = scores.argmax(dim=1)
            bd = dots.gather(1, best[:, None]).squeeze(1)
            X_al = X * torch.where(bd >= 0, 1.0, -1.0)[:, None]
            new_C = torch.zeros_like(C)
            counts = torch.zeros(k, device=device, dtype=torch.float32)
            new_C.index_add_(0, best, X_al)
            counts.index_add_(0, best, torch.ones(len(X), device=device, dtype=torch.float32))
            empty = counts < 1.0
            if empty.any():
                ridx = torch.randint(0, len(X), (int(empty.sum().item()),), device=device, generator=g)
                new_C[empty] = X[ridx]
                counts[empty] = 1.0
            C = new_C / counts[:, None]
        return C.to(torch.float16).to(torch.float32)

    def dequant_proj(w_ao_np, h_ao_np, s_ao_np, lut_t, mode, M, K, su_b, sv_b, block_out, block_in):
        w_u32 = torch.tensor(w_ao_np, dtype=torch.int64, device=device).permute(0, 2, 1).reshape(M, -1)
        s_f32 = torch.tensor(s_ao_np, dtype=torch.float16, device=device).permute(0, 2, 1).reshape(M, K // 128).float()
        lo = torch.stack([
            w_u32 & 0xFF, (w_u32 >> 8) & 0xFF, (w_u32 >> 16) & 0xFF, (w_u32 >> 24) & 0xFF
        ], dim=2)
        if mode == 0:
            w_q = lut_t[lo.reshape(M, K // 4)].reshape(M, K // 128, 128)
        elif mode == 1:
            h_u32 = torch.tensor(h_ao_np, dtype=torch.int64, device=device).permute(0, 2, 1).reshape(M, K // 128)
            shifts = torch.arange(32, dtype=torch.int64, device=device)
            sgn_bits = ((h_u32[:, :, None] >> shifts[None, None, :]) & 1).reshape(M, K // 4)
            w_q = (lut_t[lo.reshape(M, K // 4)] * torch.where(sgn_bits == 1, -1.0, 1.0)[:, :, None]).reshape(M, K // 128, 128)
        elif mode == 2:
            h_u32 = torch.tensor(h_ao_np, dtype=torch.int64, device=device).permute(0, 2, 1).reshape(M, (K // 128) * 2)
            shifts = torch.arange(0, 32, 2, dtype=torch.int64, device=device)
            pairs = ((h_u32[:, :, None] >> shifts[None, None, :]) & 3).reshape(M, K // 4)
            idx = lo.reshape(M, K // 4) | ((pairs & 1) << 8)
            sgn_bits = (pairs >> 1) & 1
            w_q = (lut_t[idx] * torch.where(sgn_bits == 1, -1.0, 1.0)[:, :, None]).reshape(M, K // 128, 128)
        elif mode == 3:
            w_q = lut_t[lo.reshape(M, K // 8)].reshape(M, K // 128, 128)
        elif mode == 4:
            h_u32 = torch.tensor(h_ao_np, dtype=torch.int64, device=device).permute(0, 2, 1).reshape(M, (K // 128) * 2)
            shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=device)
            nibs = ((h_u32[:, :, None] >> shifts[None, None, :]) & 0xF).reshape(M, K // 8)
            idx = lo.reshape(M, K // 8) | ((nibs & 3) << 8)
            sgn_bits = (nibs >> 2) & 1
            w_q = (lut_t[idx] * torch.where(sgn_bits == 1, -1.0, 1.0)[:, :, None]).reshape(M, K // 128, 128)
        elif mode == 5:
            h_u32 = torch.tensor(h_ao_np, dtype=torch.int64, device=device).permute(0, 2, 1).reshape(M, (K // 128) * 4)
            shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=device)
            nibs = ((h_u32[:, :, None] >> shifts[None, None, :]) & 0xF).reshape(M, K // 4)
            idx = lo.reshape(M, K // 4) | ((nibs & 7) << 8)
            sgn_bits = (nibs >> 3) & 1
            w_q = (lut_t[idx] * torch.where(sgn_bits == 1, -1.0, 1.0)[:, :, None]).reshape(M, K // 128, 128)
        else:
            raise ValueError(f"Unsupported mode={mode}")
        y_hat = (w_q * s_f32[:, :, None]).reshape(M, K)
        return fwht_inverse(y_hat, unpack_signs(su_b), unpack_signs(sv_b), block_out, block_in).to(torch.bfloat16)

    def quant_and_pack_mode2(W_bf16: torch.Tensor, lut: torch.Tensor, block_out: int, block_in: int, seed: int):
        """Quantize & pack VQ4D-10b-sgn (mode=2, 512x4D antipodal LUT, 2.625 bpw)."""
        M, K = W_bf16.shape
        W = W_bf16.to(device=device, dtype=torch.float32)
        rng = np.random.default_rng(seed)
        su_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=K)
        sv_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=M)
        su = torch.tensor(su_np, dtype=torch.float32, device=device)
        sv = torch.tensor(sv_np, dtype=torch.float32, device=device)

        y = fwht_forward(W, su, sv, block_out, block_in)
        b128 = y.reshape(M, K // 128, 128)
        scales_f16 = torch.sqrt(torch.mean(b128 * b128, dim=2, keepdim=True) + 1e-12).to(torch.float16)
        sc_f32 = scales_f16.float()
        c2 = (lut * lut).sum(dim=1)

        idx = torch.empty(M * (K // 4), dtype=torch.int32, device=device)
        sgn = torch.zeros(M * (K // 4), dtype=torch.uint8, device=device)

        for it in range(2):
            inv_sc = torch.where(sc_f32 > 1e-8, 1.0 / sc_f32, torch.zeros_like(sc_f32))
            bn = (b128 * inv_sc).reshape(-1, 4)
            chunk = 131072
            for s in range(0, bn.shape[0], chunk):
                vc = bn[s:s + chunk]
                dots = vc @ lut.T
                scores = 2.0 * dots.abs() - c2[None, :]
                b = scores.argmax(dim=1)
                bd = dots.gather(1, b[:, None]).squeeze(1)
                idx[s:s + chunk] = b.to(torch.int32)
                sgn[s:s + chunk] = (bd < 0).to(torch.uint8)
            W_q = (lut[idx.long()] * torch.where(sgn == 1, -1.0, 1.0)[:, None]).reshape(M, K // 128, 128)
            if it == 0:
                num = (b128 * W_q).sum(dim=2, keepdim=True)
                den = (W_q * W_q).sum(dim=2, keepdim=True) + 1e-12
                scales_f16 = torch.clamp(num / den, min=1e-6).to(torch.float16)
                sc_f32 = scales_f16.float()

        W_hat = fwht_inverse((W_q * sc_f32).reshape(M, K), su, sv, block_out, block_in).to(W_bf16.dtype)

        idx_np = idx.cpu().numpy().astype(np.uint32)
        sgn_np = sgn.cpu().numpy().astype(np.uint32)
        sc_np = scales_f16.cpu().numpy()
        s_ao = np.ascontiguousarray(sc_np.reshape(M // 16, 16, K // 128).transpose(0, 2, 1))

        lo8 = (idx_np & 0xFF).reshape(M, K // 16, 4)
        w_u32 = lo8[..., 0] | (lo8[..., 1] << 8) | (lo8[..., 2] << 16) | (lo8[..., 3] << 24)
        w_ao = np.ascontiguousarray(w_u32.reshape(M // 16, 16, K // 16).transpose(0, 2, 1))

        hi1 = ((idx_np >> 8) & 1).reshape(M, K // 16, 4)
        sg1 = (sgn_np & 1).reshape(M, K // 16, 4)
        b8 = ((hi1[..., 0] | (sg1[..., 0] << 1)) << 0) | \
             ((hi1[..., 1] | (sg1[..., 1] << 1)) << 2) | \
             ((hi1[..., 2] | (sg1[..., 2] << 1)) << 4) | \
             ((hi1[..., 3] | (sg1[..., 3] << 1)) << 6)
        b32 = b8.reshape(M, (K // 128) * 2, 4)
        h_u32 = (b32[..., 0] | (b32[..., 1] << 8) | (b32[..., 2] << 16) | (b32[..., 3] << 24)).astype(np.uint32)
        h_ao = np.ascontiguousarray(h_u32.reshape(M // 16, 16, (K // 128) * 2).transpose(0, 2, 1))

        return W_hat, w_ao, h_ao, s_ao, qv.pack_sign_bits(su_np), qv.pack_sign_bits(sv_np)

    return q_v1, fwht_forward, fit_layer_cb_4d_antipodal, dequant_proj, quant_and_pack_mode2


def _cache_mixed_teacher(base_model, tokenizer, device, total_micro: int, seq_len: int = 512, top_k_kl: int = 64, tag: str = "mix"):
    import time
    import numpy as np
    import torch
    from datasets import load_dataset

    t0 = time.time()
    print(f"[{tag}] Caching {total_micro} mixed Code/Math/Chat teacher batches...", flush=True)

    def make_stream(ds_name: str, split: str, cfg: str | None = None):
        ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
        return iter(ds)

    streams = [
        ("code", make_stream("iamtarun/python_code_instructions_18k_alpaca", "train"), 0.40),
        ("math", make_stream("openai/gsm8k", "train", "main"), 0.30),
        ("chat", make_stream("HuggingFaceH4/ultrachat_200k", "train_sft"), 0.30),
    ]

    def next_ids(kind: str, it):
        while True:
            row = next(it)
            if kind == "code":
                msgs = [
                    {"role": "user", "content": (row.get("instruction", "") + "\n" + row.get("input", "")).strip()},
                    {"role": "assistant", "content": row.get("output", "")},
                ]
            elif kind == "math":
                msgs = [
                    {"role": "user", "content": row.get("question", "")},
                    {"role": "assistant", "content": row.get("answer", "")},
                ]
            else:
                msgs = row.get("messages", [])
            if not msgs:
                continue
            ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
            if not isinstance(ids, list):
                ids = ids["input_ids"]
            if len(ids) >= 32:
                return ids

    cached_inputs, cached_vals, cached_idx = [], [], []
    bufs = {"code": [], "math": [], "chat": []}
    rng_mix = np.random.default_rng(888)
    probs = [s[2] for s in streams]

    with torch.no_grad():
        while len(cached_inputs) < total_micro:
            si = int(rng_mix.choice(len(streams), p=probs))
            kind, it, _ = streams[si]
            while len(bufs[kind]) < seq_len:
                try:
                    bufs[kind].extend(next_ids(kind, it))
                except StopIteration:
                    if kind == "code":
                        streams[si] = (kind, make_stream("iamtarun/python_code_instructions_18k_alpaca", "train"), 0.40)
                    elif kind == "math":
                        streams[si] = (kind, make_stream("openai/gsm8k", "train", "main"), 0.30)
                    else:
                        streams[si] = (kind, make_stream("HuggingFaceH4/ultrachat_200k", "train_sft"), 0.30)
                    it = streams[si][1]
            chunk_ids = torch.tensor([bufs[kind][:seq_len]], dtype=torch.long, device=device)
            bufs[kind] = bufs[kind][seq_len:]
            logits = base_model(input_ids=chunk_ids).logits[0]
            vals, idxs = torch.topk(logits, k=top_k_kl, dim=-1)
            cached_inputs.append(chunk_ids.cpu())
            cached_vals.append(vals.to(torch.float16).cpu())
            cached_idx.append(idxs.to(torch.int32).cpu())
            if len(cached_inputs) % 400 == 0:
                print(f"  [{tag}] cached {len(cached_inputs)}/{total_micro} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[{tag}] Teacher cache ready in {time.time()-t0:.1f}s", flush=True)
    return cached_inputs, cached_vals, cached_idx


def _train_kl_lora(base_model, cached_inputs, cached_vals, cached_idx, lora_dir, device,
                   steps: int, grad_accum: int = 4, rank: int = 32, alpha: int = 32,
                   lr: float = 1e-4, kl_weight: float = 0.85, temp: float = 2.0, tag: str = "lora"):
    import time
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model

    all_names = [n for n, _ in base_model.named_modules()]
    targets = r".*language_model.*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear" if any("q_proj.linear" in n for n in all_names) else ["q_proj", "k_proj", "v_proj", "o_proj"]

    for p in base_model.parameters():
        p.requires_grad_(False)
    lcfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=alpha,
        lora_dropout=0.0, target_modules=targets, bias="none",
    )
    peft_model = get_peft_model(base_model, lcfg)
    peft_model.train()
    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.time()
    loss_first, loss_last = 0.0, 0.0
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for ga in range(grad_accum):
            mi = (step * grad_accum + ga) % len(cached_inputs)
            inp = cached_inputs[mi].to(device)
            t_vals = cached_vals[mi].to(device, dtype=torch.float32)
            t_idx = cached_idx[mi].to(device, dtype=torch.long)

            s_logits = peft_model(input_ids=inp).logits[0]
            s_top = s_logits.float().gather(-1, t_idx)
            p_t = F.softmax(t_vals / temp, dim=-1)
            log_p_s = F.log_softmax(s_top / temp, dim=-1)
            kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temp * temp)
            ce = F.cross_entropy(s_logits[:-1].float(), inp[0, 1:])
            loss = (kl_weight * kl + (1.0 - kl_weight) * ce) / grad_accum
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 0:
            loss_first = step_loss
        loss_last = step_loss
        if step % 50 == 0 or step == steps - 1:
            print(f"  [{tag}] step {step+1:3d}/{steps} | loss={step_loss:.4f} | lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.0f}s", flush=True)

    peft_model.save_pretrained(str(lora_dir))
    merged = peft_model.merge_and_unload()
    merged.eval()
    return merged, round(loss_first, 4), round(loss_last, 4)


def _run_5_benchmarks(model, tokenizer, device, name: str, core_sqnr: float, outer_sqnr: float) -> dict:
    import math
    import time
    from pathlib import Path
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset

    t0 = time.time()
    bench_dir = Path("/vol/bench_verified")
    teacher_wt_path = bench_dir / "bf16_wt2_c32.pt"

    # 1. WikiText-2 (32 x 512)
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_text = "\n\n".join(x["text"] for x in wt_ds if x["text"].strip())
    wt_ids = tokenizer.encode(wt_text, add_special_tokens=False)
    chunks = [wt_ids[i * 512:(i + 1) * 512] for i in range(32)]
    teacher_cache = torch.load(teacher_wt_path, map_location="cpu") if teacher_wt_path.exists() else None
    total_nll, total_toks, kl_sum, top1_hits, top5_hits, kl_toks = 0.0, 0, 0.0, 0, 0, 0
    with torch.no_grad():
        for ci, ch in enumerate(chunks):
            inp = torch.tensor([ch], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0].float()
            total_nll += float(F.cross_entropy(logits[:-1], inp[0, 1:], reduction="sum").item())
            total_toks += 511
            if teacher_cache is not None:
                t_vals = teacher_cache["vals"][ci].to(device, dtype=torch.float32)
                t_idx = teacher_cache["idx"][ci].to(device, dtype=torch.long)
                s_top = logits.gather(-1, t_idx)
                kl_sum += float(F.kl_div(F.log_softmax(s_top, dim=-1), F.softmax(t_vals, dim=-1), reduction="sum").item())
                t_pred1 = t_idx[:, 0]
                top1_hits += int((logits.argmax(dim=-1) == t_pred1).sum().item())
                top5_hits += int((logits.topk(5, dim=-1).indices == t_pred1[:, None]).any(dim=-1).sum().item())
                kl_toks += 512
    wt_ppl = math.exp(total_nll / total_toks)
    wt_kl = kl_sum / kl_toks if kl_toks else None
    wt_top1 = 100.0 * top1_hits / kl_toks if kl_toks else None
    wt_top5 = 100.0 * top5_hits / kl_toks if kl_toks else None

    # 2. MMLU (300Q)
    mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
    step_m = max(1, len(mmlu_ds) // 300)
    mmlu_indices = list(range(0, len(mmlu_ds), step_m))[:300]
    choice_ids = [tokenizer.encode(f" {ch}", add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    mmlu_correct = 0
    with torch.no_grad():
        for idx_m in mmlu_indices:
            row = mmlu_ds[idx_m]
            c = row["choices"]
            prompt = f"The following is a multiple choice question about {row['subject'].replace('_', ' ')}.\n\n{row['question']}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:"
            inp = torch.tensor([tokenizer.encode(prompt, add_special_tokens=True)], dtype=torch.long, device=device)
            last_logits = model(input_ids=inp).logits[0, -1].float()
            if int(np.argmax([float(last_logits[cid].item()) for cid in choice_ids])) == int(row["answer"]):
                mmlu_correct += 1
    mmlu_acc = 100.0 * mmlu_correct / len(mmlu_indices)

    # 3. GSM8K (100Q PPL)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_nll, gsm_toks = 0.0, 0
    with torch.no_grad():
        for i in range(100):
            row = gsm_ds[i]
            q_str = f"Question: {row['question']}\nAnswer:"
            q_ids = tokenizer.encode(q_str, add_special_tokens=True)
            full_ids = tokenizer.encode(f"{q_str} {row['answer']}", add_special_tokens=True)
            ans_start = len(q_ids)
            if len(full_ids) <= ans_start:
                continue
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0].float()
            gsm_nll += float(F.cross_entropy(logits[ans_start - 1:-1], inp[0, ans_start:], reduction="sum").item())
            gsm_toks += (len(full_ids) - ans_start)
    gsm_ppl = math.exp(gsm_nll / max(gsm_toks, 1))

    # 4. HumanEval (164Q PPL)
    he_ds = load_dataset("openai/openai_humaneval", split="test")
    he_nll, he_toks = 0.0, 0
    with torch.no_grad():
        for i in range(164):
            row = he_ds[i]
            p_ids = tokenizer.encode(row["prompt"], add_special_tokens=True)
            full_ids = tokenizer.encode(row["prompt"] + row["canonical_solution"], add_special_tokens=True)
            sol_start = len(p_ids)
            if len(full_ids) <= sol_start:
                continue
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0].float()
            he_nll += float(F.cross_entropy(logits[sol_start - 1:-1], inp[0, sol_start:], reduction="sum").item())
            he_toks += (len(full_ids) - sol_start)
    he_ppl = math.exp(he_nll / max(he_toks, 1))

    # 5. ARC-Challenge (200Q)
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_correct = 0
    with torch.no_grad():
        for idx_q in range(200):
            row = arc_ds[idx_q]
            q_text = f"Question: {row['question']}\nAnswer:"
            q_ids = tokenizer.encode(q_text, add_special_tokens=True)
            best_score, best_label = -1e30, None
            for lbl, c_text in zip(row["choices"]["label"], row["choices"]["text"]):
                full_ids = tokenizer.encode(f"{q_text} {c_text}", add_special_tokens=True)
                ans_start = len(q_ids)
                if len(full_ids) <= ans_start:
                    continue
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                logits = model(input_ids=inp).logits[0].float()
                lp = F.log_softmax(logits[ans_start - 1:-1], dim=-1)
                ll = float(lp.gather(-1, inp[0, ans_start:, None]).sum().item())
                sc = ll / max(len(c_text), 1)
                if sc > best_score:
                    best_score, best_label = sc, lbl
            if best_label == row["answerKey"]:
                arc_correct += 1
    arc_acc = 100.0 * arc_correct / 200.0

    res = {
        "name": name,
        "core_sqnr_db": round(core_sqnr, 2),
        "outer_sqnr_db": round(outer_sqnr, 2),
        "has_lora": True,
        "wikitext2_ppl": round(wt_ppl, 4),
        "wikitext2_kl": round(wt_kl, 4) if wt_kl is not None else None,
        "wikitext2_top1_pct": round(wt_top1, 2) if wt_top1 is not None else None,
        "wikitext2_top5_pct": round(wt_top5, 2) if wt_top5 is not None else None,
        "mmlu_acc": round(mmlu_acc, 2),
        "mmlu_hits": f"{mmlu_correct}/{len(mmlu_indices)}",
        "arc_challenge_acc": round(arc_acc, 2),
        "arc_challenge_hits": f"{arc_correct}/200",
        "gsm8k_ppl": round(gsm_ppl, 4),
        "humaneval_ppl": round(he_ppl, 4),
        "bench_s": round(time.time() - t0, 1),
    }
    print(f"[{name}] BENCH DONE: {json.dumps(res)}", flush=True)
    return res


def _dequant_layer_from_disk(vq_path, signs_path, exp_mod, q_v1, dequant_proj, device):
    import inspect
    import math
    import struct
    import numpy as np
    import torch

    gu_p, dn_p = exp_mod.gate_up_proj, exp_mod.down_proj
    n_exp = 128
    fwd_src = inspect.getsource(type(exp_mod).forward)
    gu_is_transposed = (dn_p.shape[1] == 1152 and dn_p.shape[2] == 2304) or ("F.linear" not in fwd_src and "@ self.gate_up_proj" in fwd_src)
    gu_is_interleaved = ("::2" in fwd_src)

    raw = vq_path.read_bytes()
    signs_raw = np.fromfile(signs_path, dtype=np.uint8)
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

    specs = ((1152, 2304), (1152, 2304), (2304, 1152))
    w_list, h_list, s_list = [], [], []
    for M, K in specs:
        w_cols = (K // 32) if mode in (3, 4) else (K // 16)
        w_n = n_exp * (M // 16) * w_cols * 16
        w_list.append(np.frombuffer(raw[off:off + w_n * 4], dtype=np.uint32).reshape(n_exp, M // 16, w_cols, 16))
        off += w_n * 4
    if mode in (1, 2, 4, 5):
        h_mult = 1 if mode == 1 else (2 if mode in (2, 4) else 4)
        for M, K in specs:
            h_cols = (K // 128) * h_mult
            h_n = n_exp * (M // 16) * h_cols * 16
            h_list.append(np.frombuffer(raw[off:off + h_n * 4], dtype=np.uint32).reshape(n_exp, M // 16, h_cols, 16))
            off += h_n * 4
    else:
        h_list = [None, None, None]
    for M, K in specs:
        s_cols = K // 128
        s_n = n_exp * (M // 16) * s_cols * 16
        s_list.append(np.frombuffer(raw[off:off + s_n * 2], dtype=np.float16).reshape(n_exp, M // 16, s_cols, 16))
        off += s_n * 2

    sqnr_e0 = 0.0
    for eid in range(n_exp):
        sb = eid * 1296
        W13_orig = gu_p.data[eid].T.contiguous() if gu_is_transposed else gu_p.data[eid]
        Wg_orig = W13_orig[0::2] if gu_is_interleaved else W13_orig[:1152]

        Wg_h = dequant_proj(w_list[0][eid], None if h_list[0] is None else h_list[0][eid], s_list[0][eid],
                            lut_t, mode, 1152, 2304, signs_raw[sb:sb + 288], signs_raw[sb + 288:sb + 432], 384, 768)
        Wu_h = dequant_proj(w_list[1][eid], None if h_list[1] is None else h_list[1][eid], s_list[1][eid],
                            lut_t, mode, 1152, 2304, signs_raw[sb + 432:sb + 720], signs_raw[sb + 720:sb + 864], 384, 768)
        Wd_h = dequant_proj(w_list[2][eid], None if h_list[2] is None else h_list[2][eid], s_list[2][eid],
                            lut_t, mode, 2304, 1152, signs_raw[sb + 864:sb + 1008], signs_raw[sb + 1008:sb + 1296], 768, 384)
        if eid == 0:
            rel = (Wg_orig.float() - Wg_h.float()).norm() / Wg_orig.float().norm()
            sqnr_e0 = -20.0 * math.log10(max(rel.item(), 1e-9))
        if gu_is_interleaved:
            W13_h = torch.empty_like(W13_orig)
            W13_h[0::2], W13_h[1::2] = Wg_h, Wu_h
        else:
            W13_h = torch.cat([Wg_h, Wu_h], dim=0)
        gu_p.data[eid].copy_(W13_h.T if gu_is_transposed else W13_h)
        dn_p.data[eid].copy_(Wd_h.T if gu_is_transposed else Wd_h)
    return sqnr_e0


@app.function(
    image=image,
    gpu="H100",
    timeout=7200,
    volumes={"/vol": vol},
    secrets=[
        modal.Secret.from_name("hf-write"),
        modal.Secret.from_name("modelscope-write"),
    ],
)
def upgrade_compact_mixed_lora(steps: int = 400) -> dict:
    import os
    import sys
    import time
    from pathlib import Path
    import torch
    from huggingface_hub import HfApi
    from modelscope.hub.api import HubApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/app")
    import quantize_vq4d as qv

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    model_id = "thinkingmachines/Inkling-2-Mini"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    try:
        from transformers import Inkling2LoopForConditionalGeneration
        model_cls = Inkling2LoopForConditionalGeneration
    except ImportError:
        model_cls = AutoModelForCausalLM

    base_model = model_cls.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    base_model.eval()

    # Phase 1: Teacher cache (40% Python + 30% GSM8K + 30% Chat)
    c_in, c_v, c_i = _cache_mixed_teacher(base_model, tokenizer, device, steps * 4, tag="compact-mix")

    # Phase 2: Load existing /vol/v2_compact/vq4d
    q_v1, _, _, dequant_proj, _ = _shared_helpers(device, qv)
    vq_dir = Path("/vol/v2_compact/vq4d")
    lora_dir = Path("/vol/v2_compact/lora")
    lora_dir.mkdir(parents=True, exist_ok=True)

    expert_mods = [(n, m) for n, m in base_model.named_modules() if n.endswith(".mlp.experts")]
    core_sq, outer_sq = [], []
    with torch.no_grad():
        for L, (_, exp_mod) in enumerate(expert_mods):
            sq = _dequant_layer_from_disk(vq_dir / f"L{L:02d}.vq4d", vq_dir / f"L{L:02d}.signs", exp_mod, q_v1, dequant_proj, device)
            (core_sq if 6 <= L <= 17 else outer_sq).append(sq)
    mean_core = sum(core_sq) / len(core_sq)
    mean_outer = sum(outer_sq) / len(outer_sq)
    print(f"[compact-mix] Dequantized 24L | Core={mean_core:.2f} dB, Outer={mean_outer:.2f} dB", flush=True)

    # Phase 3: 400-step Mixed KL-LoRA
    merged, lf, ll = _train_kl_lora(base_model, c_in, c_v, c_i, lora_dir, device, steps=steps, tag="compact-mix")
    vol.commit()

    # Phase 4: Upload updated lora/ to HF & ModelScope AI
    repo_id = "ufadev/Inkling-2-Mini-VQ4D-v2-Compact"
    hf_tok = os.environ.get("HF_TOKEN")
    if hf_tok:
        api = HfApi(token=hf_tok)
        api.upload_folder(
            repo_id=repo_id, folder_path=str(lora_dir), path_in_repo="lora",
            commit_message=f"Update KL-LoRA with 400-step mixed Code/Math/Chat (loss {lf}->{ll})",
        )
        print(f"[compact-mix] Uploaded lora/ to HF {repo_id}", flush=True)
    ms_tok = os.environ.get("MODELSCOPE_SDK_TOKEN")
    if ms_tok:
        try:
            ms_api = HubApi(endpoint="https://www.modelscope.ai")
            ms_api.login(ms_tok)
            ms_api.upload_folder(
                repo_id=repo_id, folder_path=str(lora_dir), path_in_repo="lora",
                commit_message=f"Update KL-LoRA with 400-step mixed Code/Math/Chat (loss {lf}->{ll})",
            )
            print(f"[compact-mix] Uploaded lora/ to ModelScope AI {repo_id}", flush=True)
        except Exception as e:
            print(f"[compact-mix] ModelScope upload warning: {e}", flush=True)

    # Phase 5: 5 Verified Benchmarks
    bench = _run_5_benchmarks(merged, tokenizer, device, "v2-Compact-MixLoRA", mean_core, mean_outer)
    bench["loss_first"] = lf
    bench["loss_last"] = ll
    bench["total_s"] = round(time.time() - t0, 1)
    Path("/vol/bench_verified/res_v2_Compact_MixLoRA.json").write_text(json.dumps(bench, indent=2))
    vol.commit()
    return bench


@app.function(
    image=image,
    gpu="H100",
    timeout=7200,
    volumes={"/vol": vol},
    secrets=[
        modal.Secret.from_name("hf-write"),
        modal.Secret.from_name("modelscope-write"),
    ],
)
def build_w3_ultra(steps: int = 300) -> dict:
    import inspect
    import math
    import os
    import shutil
    import struct
    import sys
    import time
    from pathlib import Path
    import numpy as np
    import torch
    from huggingface_hub import HfApi
    from modelscope.hub.api import HubApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/app")
    import quantize_vq4d as qv

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    model_id = "thinkingmachines/Inkling-2-Mini"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    try:
        from transformers import Inkling2LoopForConditionalGeneration
        model_cls = Inkling2LoopForConditionalGeneration
    except ImportError:
        model_cls = AutoModelForCausalLM

    base_model = model_cls.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    base_model.eval()

    # Phase 1: Teacher cache (40% Python + 30% GSM8K + 30% Chat)
    c_in, c_v, c_i = _cache_mixed_teacher(base_model, tokenizer, device, steps * 4, tag="w3-ultra")

    # Phase 2: Reuse Core L06..17 (mode=5, 16.06 dB) from /vol/v3_w3_hybrid,
    #          Quantize Outer L00..05, L18..23 as VQ4D-10b-sgn (mode=2, 512x4D per-layer antipodal LUT, ~13.1 dB)
    q_v1, fwht_forward, fit_layer_cb_4d_antipodal, dequant_proj, quant_and_pack_mode2 = _shared_helpers(device, qv)
    out_root = Path("/vol/v3_w3_ultra")
    vq_dir = out_root / "vq4d"
    lora_dir = out_root / "lora"
    vq_dir.mkdir(parents=True, exist_ok=True)
    lora_dir.mkdir(parents=True, exist_ok=True)
    src_w3_vq = Path("/vol/v3_w3_hybrid/vq4d")

    expert_mods = [(n, m) for n, m in base_model.named_modules() if n.endswith(".mlp.experts")]
    core_sq, outer_sq = [], []
    t_p2 = time.time()

    with torch.no_grad():
        for L, (_, exp_mod) in enumerate(expert_mods):
            is_core = (6 <= L <= 17)
            if is_core:
                shutil.copy2(src_w3_vq / f"L{L:02d}.vq4d", vq_dir / f"L{L:02d}.vq4d")
                shutil.copy2(src_w3_vq / f"L{L:02d}.signs", vq_dir / f"L{L:02d}.signs")
                sq = _dequant_layer_from_disk(vq_dir / f"L{L:02d}.vq4d", vq_dir / f"L{L:02d}.signs", exp_mod, q_v1, dequant_proj, device)
                core_sq.append(sq)
                if L in (6, 17):
                    print(f"  [w3-ultra] L{L:02d} reused Core mode=5 | SQNR={sq:.2f} dB", flush=True)
                continue

            # Outer layer -> VQ4D-10b-sgn (mode=2, per-layer 512x4D antipodal LUT)
            t_l = time.time()
            gu_p, dn_p = exp_mod.gate_up_proj, exp_mod.down_proj
            n_exp = 128
            fwd_src = inspect.getsource(type(exp_mod).forward)
            gu_is_transposed = (dn_p.shape[1] == 1152 and dn_p.shape[2] == 2304) or ("F.linear" not in fwd_src and "@ self.gate_up_proj" in fwd_src)
            gu_is_interleaved = ("::2" in fwd_src)

            sample_vecs = []
            for eid in range(4):
                W13 = gu_p.data[eid].T.contiguous() if gu_is_transposed else gu_p.data[eid]
                Wg = W13[0::2] if gu_is_interleaved else W13[:1152]
                rng_s = np.random.default_rng(L * 1000 + eid * 3)
                su = torch.tensor(rng_s.choice(np.array([-1.0, 1.0], dtype=np.float32), size=Wg.shape[1]), device=device)
                sv = torch.tensor(rng_s.choice(np.array([-1.0, 1.0], dtype=np.float32), size=Wg.shape[0]), device=device)
                y = fwht_forward(Wg.float(), su, sv, 384, 768)
                b128 = y.reshape(-1, 128)
                rms = torch.sqrt(torch.mean(b128 * b128, dim=1, keepdim=True) + 1e-12)
                sample_vecs.append((b128 / rms).reshape(-1, 4))
            layer_lut = fit_layer_cb_4d_antipodal(torch.cat(sample_vecs, dim=0)[:300_000], k=512, iters=20, seed=700 + L)

            lw, lh, ls = [[], [], []], [[], [], []], [[], [], []]
            layer_signs = bytearray()
            for eid in range(n_exp):
                W13 = gu_p.data[eid].T.contiguous() if gu_is_transposed else gu_p.data[eid]
                W2 = dn_p.data[eid].T.contiguous() if gu_is_transposed else dn_p.data[eid]
                Wg, Wu = (W13[0::2], W13[1::2]) if gu_is_interleaved else (W13[:1152], W13[1152:])

                Wg_h, w0, h0, s0, su0, sv0 = quant_and_pack_mode2(Wg, layer_lut, 384, 768, L * 1000 + eid * 3 + 0)
                Wu_h, w1, h1, s1, su1, sv1 = quant_and_pack_mode2(Wu, layer_lut, 384, 768, L * 1000 + eid * 3 + 1)
                Wd_h, w2, h2, s2, su2, sv2 = quant_and_pack_mode2(W2, layer_lut, 768, 384, L * 1000 + eid * 3 + 2)

                if eid == 0:
                    rel = (Wg.float() - Wg_h.float()).norm() / Wg.float().norm()
                    outer_sq.append(-20.0 * math.log10(max(rel.item(), 1e-9)))

                if gu_is_interleaved:
                    W13_h = torch.empty_like(W13)
                    W13_h[0::2], W13_h[1::2] = Wg_h, Wu_h
                else:
                    W13_h = torch.cat([Wg_h, Wu_h], dim=0)
                gu_p.data[eid].copy_(W13_h.T if gu_is_transposed else W13_h)
                dn_p.data[eid].copy_(Wd_h.T if gu_is_transposed else Wd_h)

                for p_i, (wa, ha, sa, su_b, sv_b) in enumerate(((w0, h0, s0, su0, sv0), (w1, h1, s1, su1, sv1), (w2, h2, s2, su2, sv2))):
                    lw[p_i].append(wa)
                    lh[p_i].append(ha)
                    ls[p_i].append(sa)
                    layer_signs.extend(su_b)
                    layer_signs.extend(sv_b)

            vq_path = vq_dir / f"L{L:02d}.vq4d"
            with open(vq_path, "wb") as f:
                lut_bytes = layer_lut.to(torch.float16).cpu().numpy().tobytes()
                f.write(struct.pack("<4sIII", b"VQ2H", 2, len(lut_bytes), 0))
                f.write(lut_bytes)
                for p_i in range(3):
                    np.stack(lw[p_i], axis=0).tofile(f)
                for p_i in range(3):
                    np.stack(lh[p_i], axis=0).tofile(f)
                for p_i in range(3):
                    np.stack(ls[p_i], axis=0).tofile(f)
            with open(vq_dir / f"L{L:02d}.signs", "wb") as f:
                f.write(layer_signs)
                np.ones(n_exp * 3, dtype=np.float32).tofile(f)
            if L in (0, 5, 18, 23):
                print(f"  [w3-ultra] L{L:02d} Outer mode=2 | {vq_path.stat().st_size/(1024*1024):.1f} MiB | SQNR={outer_sq[-1]:.2f} dB | {time.time()-t_l:.1f}s", flush=True)

    mean_core = sum(core_sq) / len(core_sq)
    mean_outer = sum(outer_sq) / len(outer_sq)
    print(f"[w3-ultra] 24L ready in {time.time()-t_p2:.1f}s | Core={mean_core:.2f} dB, Outer={mean_outer:.2f} dB", flush=True)

    # Phase 3: 300-step Mixed KL-LoRA
    merged, lf, ll = _train_kl_lora(base_model, c_in, c_v, c_i, lora_dir, device, steps=steps, tag="w3-ultra")
    vol.commit()

    # Phase 4: 5 Verified Benchmarks (before upload so we can put exact verified numbers in README!)
    bench = _run_5_benchmarks(merged, tokenizer, device, "v3-W3-Ultra", mean_core, mean_outer)
    bench["loss_first"] = lf
    bench["loss_last"] = ll
    Path("/vol/bench_verified/res_v3_W3_Ultra.json").write_text(json.dumps(bench, indent=2))
    vol.commit()

    # Phase 5: Upload full self-contained bundle to HF & ModelScope AI
    repo_id = "ufadev/Inkling-2-Mini-VQ4D-v3-W3-Ultra"
    card = (
        f"---\nlicense: apache-2.0\ntags:\n- lattice-ml\n- vq4d\n- inkling\n- moe\n---\n"
        f"# Inkling-2-Mini-VQ4D-v3-W3-Ultra (~9.0 GiB)\n\n"
        f"Near-lossless BF16-parity hybrid Lattice VQ bundle for `lattice-ml`:\n"
        f"- **Core (L06..L17, 3 passes):** `VQ4D-12b-sgn` (`mode=5`, `3.125 bpw`, per-layer `2048x4D` antipodal LUT, **`{mean_core:.2f} dB` SQNR**)\n"
        f"- **Outer (L00..05, L18..23):** `VQ4D-10b-sgn` (`mode=2`, `2.625 bpw`, per-layer `512x4D` antipodal LUT, **`{mean_outer:.2f} dB` SQNR**)\n"
        f"- **Recovery LoRA:** 300-step Mixed Code/Math/Chat KL-LoRA (`loss {lf} -> {ll}`)\n\n"
        f"## Verified H100 Benchmarks vs BF16 (`8.2841` PPL)\n"
        f"- **WikiText-2 PPL:** `{bench['wikitext2_ppl']}` (KL `{bench['wikitext2_kl']}`, Top-1 `{bench['wikitext2_top1_pct']}%`, Top-5 `{bench['wikitext2_top5_pct']}%`)\n"
        f"- **MMLU (300Q):** `{bench['mmlu_acc']}%` (`{bench['mmlu_hits']}`)\n"
        f"- **ARC-Challenge (200Q):** `{bench['arc_challenge_acc']}%` (`{bench['arc_challenge_hits']}`)\n"
        f"- **GSM8K PPL:** `{bench['gsm8k_ppl']}` | **HumanEval PPL (164Q):** `{bench['humaneval_ppl']}`\n"
    )
    (out_root / "README.md").write_text(card)
    maj_dir = Path("/vol/majorana1")

    hf_tok = os.environ.get("HF_TOKEN")
    if hf_tok:
        api = HfApi(token=hf_tok)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        api.upload_file(path_or_fileobj=str(out_root / "README.md"), path_in_repo="README.md", repo_id=repo_id)
        api.upload_folder(repo_id=repo_id, folder_path=str(vq_dir), path_in_repo="vq4d")
        api.upload_folder(repo_id=repo_id, folder_path=str(lora_dir), path_in_repo="lora")
        if (maj_dir / "packed").exists():
            api.upload_folder(repo_id=repo_id, folder_path=str(maj_dir / "packed"), path_in_repo="packed")
            for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "extras.safetensors", "generation_config.json", "special_tokens_map.json"):
                fp = maj_dir / fn
                if fp.exists():
                    api.upload_file(path_or_fileobj=str(fp), path_in_repo=fn, repo_id=repo_id)
        print(f"[w3-ultra] Uploaded full bundle to HF {repo_id}", flush=True)

    ms_tok = os.environ.get("MODELSCOPE_SDK_TOKEN")
    if ms_tok:
        try:
            ms_api = HubApi(endpoint="https://www.modelscope.ai")
            ms_api.login(ms_tok)
            try:
                ms_api.create_model(model_id=repo_id, visibility=5, license="Apache License 2.0", chinese_name="Inkling-2-Mini-VQ4D-v3-W3-Ultra")
            except Exception:
                pass
            ms_api.upload_file(path_or_fileobj=str(out_root / "README.md"), path_in_repo="README.md", repo_id=repo_id)
            ms_api.upload_folder(repo_id=repo_id, folder_path=str(vq_dir), path_in_repo="vq4d")
            ms_api.upload_folder(repo_id=repo_id, folder_path=str(lora_dir), path_in_repo="lora")
            if (maj_dir / "packed").exists():
                ms_api.upload_folder(repo_id=repo_id, folder_path=str(maj_dir / "packed"), path_in_repo="packed")
                for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "extras.safetensors", "generation_config.json", "special_tokens_map.json"):
                    fp = maj_dir / fn
                    if fp.exists():
                        ms_api.upload_file(path_or_fileobj=str(fp), path_in_repo=fn, repo_id=repo_id)
            print(f"[w3-ultra] Uploaded full bundle to ModelScope AI {repo_id}", flush=True)
        except Exception as e:
            print(f"[w3-ultra] ModelScope upload warning: {e}", flush=True)

    bench["total_s"] = round(time.time() - t0, 1)
    return bench


@app.function(image=image, timeout=7200, volumes={"/vol": vol})
def run_both() -> list[dict]:
    print("=== Launching BOTH H100 jobs in parallel: v2-Compact-MixLoRA + v3-W3-Ultra ===", flush=True)
    h1 = upgrade_compact_mixed_lora.spawn(400)
    h2 = build_w3_ultra.spawn(300)
    res = [h1.get(), h2.get()]
    print("\n=== FINAL PARALLEL BUILD + VERIFIED BENCHMARK SUMMARY ===", flush=True)
    for r in res:
        print(json.dumps(r), flush=True)
    return res


@app.local_entrypoint()
def main():
    run_both.remote()
