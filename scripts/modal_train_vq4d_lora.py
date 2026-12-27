#!/usr/bin/env python3
"""
modal_train_vq4d_lora.py — All-in-one Modal (1x H100) pipeline:
  Phase 1: Cache top-64 teacher logits from original thinkingmachines/Inkling-2-Mini (3-pass).
  Phase 2: Quantize all 24 MoE layers -> VQ4D-u8 (L00..23.vq4d, L00..23.signs, codebook_vq4d.bin),
           save to Modal Volume, and replace student MoE weights in-place with exact VQ4D-u8 dequant.
  Phase 3: Train recovery PEFT LoRA (r=32, q/k/v/o_proj, ~53.5 MB) via KL distillation so
           inkling-metal merges it into Q8_0 at load time with 0% inference slowdown!

Usage:
    # Default budget run (~12-16 min on 1x H100, ~$0.80-$1.20):
    uvx modal run scripts/modal_train_vq4d_lora.py

    # 2-in-1 (VQ4D recovery + 2-pass speedup -> 27.6 tok/s on M1 Pro):
    uvx modal run scripts/modal_train_vq4d_lora.py --student-loops 2 --out-name vq4d_loop2_recovery

    # Download BOTH matched vq4d/ (~6.05 GiB) and lora/ (~53.5 MiB):
    uvx modal volume get inkling-distill-vol /vq4d_loop3_recovery/vq4d models/Majorana-1/vq4d
    uvx modal volume get inkling-distill-vol /vq4d_loop3_recovery/lora models/loras/vq4d_loop3_recovery
"""

from __future__ import annotations

import modal

app = modal.App("inkling-vq4d-lora-distill")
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
        "hf_transfer",
        "pillow",
        "git+https://github.com/huggingface/transformers.git",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
    })
    .add_local_file("scripts/quantize_vq4d.py", "/app/quantize_vq4d.py")
)


@app.function(
    image=image,
    gpu="H100",
    timeout=7200,
    volumes={"/vol": vol},
)
def train_vq4d_lora(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    dataset_name: str = "HuggingFaceH4/ultrachat_200k",
    student_loops: int = 3,
    teacher_loops: int = 3,
    steps: int = 250,
    seq_len: int = 512,
    grad_accum: int = 4,
    rank: int = 32,
    alpha: int = 32,
    lr: float = 1e-4,
    kl_weight: float = 0.85,
    temp: float = 2.0,
    top_k_kl: int = 64,
    save_vq4d: bool = True,
    out_name: str = "vq4d_loop3_recovery",
) -> dict:
    import json
    import math
    import os
    import sys
    import time
    from pathlib import Path

    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/app")
    import quantize_vq4d as qv

    t_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    print(f"[modal] GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)

    loop_attrs = ("loop_num_passes", "num_loop_iterations", "loop_repeats", "loop_passes", "num_loops")
    hf_attn = ("q_proj", "k_proj", "v_proj", "o_proj")

    def set_loop_passes(model: torch.nn.Module, n_passes: int) -> str:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        matched: list[str] = []
        for obj in (getattr(base, "config", None), getattr(getattr(base, "config", None), "text_config", None)):
            if obj is None:
                continue
            for attr in loop_attrs:
                if hasattr(obj, attr):
                    setattr(obj, attr, n_passes)
                    matched.append(f"config.{attr}")
        for name, mod in base.named_modules():
            for attr in loop_attrs:
                if hasattr(mod, attr) and isinstance(getattr(mod, attr), int):
                    setattr(mod, attr, n_passes)
                    matched.append(f"{name or 'root'}.{attr}")
        if not matched:
            raise RuntimeError(f"Could not find loop-count attribute among {loop_attrs}")
        return matched[0]

    def detect_targets(model: torch.nn.Module):
        all_names = [name for name, _ in model.named_modules()]
        if any("q_proj.linear" in n for n in all_names):
            return r".*language_model.*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"
        leaves = {name.rsplit(".", 1)[-1] for name in all_names}
        hits = [m for m in hf_attn if m in leaves]
        if hits:
            return hits
        raise RuntimeError("Could not detect attention Linear target modules")

    # -------------------------------------------------------------------------
    # Load original model (teacher)
    # -------------------------------------------------------------------------
    print(f"[modal] Loading {model_id}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    try:
        from transformers import Inkling2LoopForConditionalGeneration
        model_cls = Inkling2LoopForConditionalGeneration
    except ImportError:
        model_cls = AutoModelForCausalLM

    base_model = model_cls.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    matched_attr = set_loop_passes(base_model, teacher_loops)
    print(f"[modal] Loaded in {time.time() - t_start:.1f}s | loop attr={matched_attr}", flush=True)

    # -------------------------------------------------------------------------
    # Phase 1: Cache teacher top-64 logits in CPU RAM (~190 MB for 1000x512)
    # -------------------------------------------------------------------------
    total_micro = steps * grad_accum
    cached_inputs: list[torch.Tensor] = []
    cached_vals: list[torch.Tensor] = []
    cached_idx: list[torch.Tensor] = []

    if total_micro > 0:
        print(f"[modal] Phase 1: Caching teacher top-{top_k_kl} logits for {total_micro} micro-batches (seq_len={seq_len})...", flush=True)
        t_p1 = time.time()

        ds = load_dataset(dataset_name, split="train_sft", streaming=True)
        stream = iter(ds)
        buf: list[int] = []

        base_model.eval()
        with torch.no_grad():
            while len(cached_inputs) < total_micro:
                try:
                    row = next(stream)
                except StopIteration:
                    ds = load_dataset(dataset_name, split="train_sft", streaming=True)
                    stream = iter(ds)
                    row = next(stream)
                if "messages" in row and hasattr(tokenizer, "apply_chat_template"):
                    ids = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=False)
                elif "text" in row:
                    ids = tokenizer.encode(row["text"])
                else:
                    continue
                if not isinstance(ids, list):
                    ids = ids["input_ids"]
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                buf.extend(ids)
                if tokenizer.eos_token_id is not None:
                    buf.append(tokenizer.eos_token_id)

                while len(buf) >= seq_len and len(cached_inputs) < total_micro:
                    chunk = buf[:seq_len]
                    buf = buf[seq_len:]
                    inp = torch.tensor([chunk], dtype=torch.long, device=device)
                    logits = base_model(input_ids=inp, use_cache=False).logits[:, :-1, :]
                    tv, ti = torch.topk(logits, k=top_k_kl, dim=-1)
                    cached_inputs.append(inp.to(torch.int32).cpu())
                    cached_vals.append(tv.to(torch.float16).cpu())
                    cached_idx.append(ti.to(torch.int32).cpu())
                    del logits, tv, ti
                    if len(cached_inputs) % 100 == 0 or len(cached_inputs) == total_micro:
                        print(f"  [Phase 1] {len(cached_inputs)}/{total_micro} cached ({time.time() - t_p1:.1f}s)", flush=True)

        torch.cuda.empty_cache()
    else:
        print("[modal] Phase 1: Skipped (steps=0, VQ4D export-only mode).", flush=True)

    # -------------------------------------------------------------------------
    # Phase 2: Exact VQ4D-u8 quantization of all 24 MoE layers (save + in-place replace)
    # -------------------------------------------------------------------------
    out_root = Path(f"/vol/{out_name}")
    vq4d_dir = out_root / "vq4d"
    lora_dir = out_root / "lora"
    if save_vq4d:
        vq4d_dir.mkdir(parents=True, exist_ok=True)
        (vq4d_dir / "codebook_vq4d.bin").write_bytes(qv.VQ4D_LUT256_U16.tobytes())
    lora_dir.mkdir(parents=True, exist_ok=True)

    print("[modal] Phase 2: Quantizing 24 MoE layers -> VQ4D-u8 (saving to Volume + replacing student in-place)...", flush=True)
    t_p2 = time.time()

    q = qv.TorchVQ4DQuantizer("cuda")
    h12_fwd = torch.tensor(
        (qv.MAJORANA_H12 * (1.0 / math.sqrt(12.0))).astype(np.float32),
        dtype=torch.float32,
        device=device,
    )

    def quant_and_dequant_gpu(W_bf16: torch.Tensor, block_out: int, block_in: int, seed: int):
        W = W_bf16.to(device=device, dtype=torch.float32)
        M, K = W.shape
        rng = np.random.default_rng(seed)
        su_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=K)
        sv_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=M)
        su = torch.tensor(su_np, dtype=torch.float32, device=device)
        sv = torch.tensor(sv_np, dtype=torch.float32, device=device)

        # Forward FWHT
        y = (W * su[None, :]) * sv[:, None]
        sub_in = block_in // 12
        y = y.reshape(M, K // block_in, 12, sub_in)
        y = torch.matmul(q.h12_t, y)
        y = q._fwht_pow2_last(y).reshape(M, K)

        sub_out = block_out // 12
        y = y.T.reshape(K, M // block_out, 12, sub_out)
        y = torch.matmul(q.h12_t, y)
        y = q._fwht_pow2_last(y).reshape(K, M).T

        # Per-128 RMS scale + nearest 4D centroid
        b128 = y.reshape(M, K // 128, 128)
        scales = torch.sqrt(torch.mean(b128 * b128, dim=-1, keepdim=True) + 1e-12)
        scales_f16 = scales.half()
        sc_f32 = scales_f16.float()
        inv_sc = torch.where(sc_f32 > 1e-8, 1.0 / sc_f32, torch.zeros_like(sc_f32))
        bn = (b128 * inv_sc).reshape(-1, 4)

        idx = torch.empty(bn.shape[0], dtype=torch.uint8, device=device)
        chunk = 262144
        for s in range(0, bn.shape[0], chunk):
            vc = bn[s:s + chunk]
            d = q.c2[None, :] - 2.0 * (vc @ q.lut.T)
            idx[s:s + chunk] = torch.argmin(d, dim=1).to(torch.uint8)

        # Exact inverse FWHT on GPU -> W_hat (bf16) for student training
        W_q = q.lut[idx.long()].reshape(M, K // 128, 128)
        y_hat = (W_q * sc_f32).reshape(M, K)
        y_hat = y_hat.reshape(M, K // block_in, 12, sub_in)
        y_hat = q._fwht_pow2_last(y_hat)
        y_hat = torch.matmul(h12_fwd, y_hat).reshape(M, K)
        y_hat = y_hat.T.reshape(K, M // block_out, 12, sub_out)
        y_hat = q._fwht_pow2_last(y_hat)
        y_hat = torch.matmul(h12_fwd, y_hat).reshape(K, M).T
        W_hat = ((y_hat * su[None, :]) * sv[:, None]).to(W_bf16.dtype)

        if not save_vq4d:
            return W_hat, None, None, None, None

        idx_np = idx.cpu().numpy()
        idx4 = idx_np.reshape(M, K // 16, 4).astype(np.uint32)
        w_u32 = idx4[..., 0] | (idx4[..., 1] << 8) | (idx4[..., 2] << 16) | (idx4[..., 3] << 24)
        w_ao = np.ascontiguousarray(w_u32.reshape(M // 16, 16, K // 16).transpose(0, 2, 1))
        sc_np = scales_f16.cpu().numpy()
        s_ao = np.ascontiguousarray(sc_np.reshape(M // 16, 16, K // 128).transpose(0, 2, 1))
        return W_hat, w_ao, s_ao, qv.pack_sign_bits(su_np), qv.pack_sign_bits(sv_np)

    # Locate the 24 MoE expert modules in the loaded HF model
    expert_mods = []
    for name, mod in base_model.named_modules():
        if name.endswith(".mlp.experts"):
            expert_mods.append((name, mod))
    if len(expert_mods) != 24:
        raise RuntimeError(f"Expected 24 '*.mlp.experts' modules, found {len(expert_mods)}: {[n for n, _ in expert_mods[:5]]}")

    sqnr_samples = []
    with torch.no_grad():
        for L, (mod_name, exp_mod) in enumerate(expert_mods):
            t_l = time.time()
            layer_w = [[], [], []]
            layer_s = [[], [], []]
            layer_signs = bytearray()

            # Support both fused gate_up_proj/down_proj (Parameter [128, 2304, 2304]) and ModuleList
            if hasattr(exp_mod, "gate_up_proj") and hasattr(exp_mod, "down_proj"):
                gu_p = exp_mod.gate_up_proj
                dn_p = exp_mod.down_proj
                n_exp = gu_p.shape[0]
                if L == 0:
                    import inspect
                    fwd_src = inspect.getsource(type(exp_mod).forward)
                    print(f"[modal] L00 experts type={type(exp_mod).__name__} gu={tuple(gu_p.shape)} dn={tuple(dn_p.shape)}", flush=True)
                    print(f"[modal] experts.forward:\n{fwd_src}", flush=True)
                # Detect exact layout from forward source + shapes
                import inspect
                fwd_src = inspect.getsource(type(exp_mod).forward)
                gu_is_transposed = (dn_p.shape[1] == 1152 and dn_p.shape[2] == 2304) or ("F.linear" not in fwd_src and "@ self.gate_up_proj" in fwd_src)
                gu_is_interleaved = ("::2" in fwd_src)
                if L == 0:
                    print(f"[modal] Detected layout: gu_is_transposed={gu_is_transposed}, gu_is_interleaved={gu_is_interleaved}", flush=True)
                for eid in range(n_exp):
                    W13 = gu_p.data[eid].T.contiguous() if gu_is_transposed else gu_p.data[eid]
                    W2 = dn_p.data[eid].T.contiguous() if gu_is_transposed else dn_p.data[eid]
                    if gu_is_interleaved:
                        Wg, Wu = W13[0::2], W13[1::2]
                    else:
                        Wg, Wu = W13[:1152], W13[1152:]
                    Wg_h, w0, s0, su0, sv0 = quant_and_dequant_gpu(Wg, 384, 768, L * 1000 + eid * 3 + 0)
                    Wu_h, w1, s1, su1, sv1 = quant_and_dequant_gpu(Wu, 384, 768, L * 1000 + eid * 3 + 1)
                    Wd_h, w2, s2, su2, sv2 = quant_and_dequant_gpu(W2, 768, 384, L * 1000 + eid * 3 + 2)
                    if eid == 0:
                        rel = (Wg.float() - Wg_h.float()).norm() / Wg.float().norm()
                        sqnr_samples.append(-20.0 * math.log10(max(rel.item(), 1e-9)))
                    if total_micro > 0:
                        if gu_is_interleaved:
                            W13_h = torch.empty_like(W13)
                            W13_h[0::2] = Wg_h
                            W13_h[1::2] = Wu_h
                        else:
                            W13_h = torch.cat([Wg_h, Wu_h], dim=0)
                        gu_p.data[eid].copy_(W13_h.T if gu_is_transposed else W13_h)
                        dn_p.data[eid].copy_(Wd_h.T if gu_is_transposed else Wd_h)
                    if save_vq4d:
                        for p_i, (wa, sa, su_b, sv_b) in enumerate(((w0, s0, su0, sv0), (w1, s1, su1, sv1), (w2, s2, su2, sv2))):
                            layer_w[p_i].append(wa)
                            layer_s[p_i].append(sa)
                            layer_signs.extend(su_b)
                            layer_signs.extend(sv_b)
            elif hasattr(exp_mod, "w13_weight") and hasattr(exp_mod, "w2_weight"):
                gu_p, dn_p = exp_mod.w13_weight, exp_mod.w2_weight
                for eid in range(gu_p.shape[0]):
                    W13, W2 = gu_p.data[eid], dn_p.data[eid]
                    Wg, Wu = W13[0::2], W13[1::2]
                    Wg_h, w0, s0, su0, sv0 = quant_and_dequant_gpu(Wg, 384, 768, L * 1000 + eid * 3 + 0)
                    Wu_h, w1, s1, su1, sv1 = quant_and_dequant_gpu(Wu, 384, 768, L * 1000 + eid * 3 + 1)
                    Wd_h, w2, s2, su2, sv2 = quant_and_dequant_gpu(W2, 768, 384, L * 1000 + eid * 3 + 2)
                    if eid == 0:
                        rel = (Wg.float() - Wg_h.float()).norm() / Wg.float().norm()
                        sqnr_samples.append(-20.0 * math.log10(max(rel.item(), 1e-9)))
                    W13_h = torch.empty_like(W13)
                    W13_h[0::2] = Wg_h
                    W13_h[1::2] = Wu_h
                    gu_p.data[eid].copy_(W13_h)
                    dn_p.data[eid].copy_(Wd_h)
                    if save_vq4d:
                        for p_i, (wa, sa, su_b, sv_b) in enumerate(((w0, s0, su0, sv0), (w1, s1, su1, sv1), (w2, s2, su2, sv2))):
                            layer_w[p_i].append(wa)
                            layer_s[p_i].append(sa)
                            layer_signs.extend(su_b)
                            layer_signs.extend(sv_b)
            else:
                # Per-expert ModuleList (e.g. gate_proj / up_proj / down_proj)
                for eid, ex in enumerate(exp_mod):
                    g_p = ex.gate_proj.weight if hasattr(ex, "gate_proj") else ex.w1.weight
                    u_p = ex.up_proj.weight if hasattr(ex, "up_proj") else ex.w3.weight
                    d_p = ex.down_proj.weight if hasattr(ex, "down_proj") else ex.w2.weight
                    Wg_h, w0, s0, su0, sv0 = quant_and_dequant_gpu(g_p.data, 384, 768, L * 1000 + eid * 3 + 0)
                    Wu_h, w1, s1, su1, sv1 = quant_and_dequant_gpu(u_p.data, 384, 768, L * 1000 + eid * 3 + 1)
                    Wd_h, w2, s2, su2, sv2 = quant_and_dequant_gpu(d_p.data, 768, 384, L * 1000 + eid * 3 + 2)
                    if eid == 0:
                        rel = (g_p.data.float() - Wg_h.float()).norm() / g_p.data.float().norm()
                        sqnr_samples.append(-20.0 * math.log10(max(rel.item(), 1e-9)))
                    g_p.data.copy_(Wg_h)
                    u_p.data.copy_(Wu_h)
                    d_p.data.copy_(Wd_h)
                    if save_vq4d:
                        for p_i, (wa, sa, su_b, sv_b) in enumerate(((w0, s0, su0, sv0), (w1, s1, su1, sv1), (w2, s2, su2, sv2))):
                            layer_w[p_i].append(wa)
                            layer_s[p_i].append(sa)
                            layer_signs.extend(su_b)
                            layer_signs.extend(sv_b)

            if save_vq4d:
                out_layer = vq4d_dir / f"L{L:02d}.vq4d"
                with open(out_layer, "wb") as f:
                    for p_i in range(3):
                        f.write(np.stack(layer_w[p_i], axis=0).tobytes())
                    for p_i in range(3):
                        f.write(np.stack(layer_s[p_i], axis=0).tobytes())
                (vq4d_dir / f"L{L:02d}.signs").write_bytes(bytes(layer_signs))
                assert out_layer.stat().st_size == 270_729_216, out_layer.stat().st_size
                assert len(layer_signs) == 165_888, len(layer_signs)
            print(f"  [Phase 2] L{L:02d}/23 quantized in {time.time() - t_l:.1f}s (e0 SQNR={sqnr_samples[-1]:.2f} dB)", flush=True)

    if save_vq4d:
        manifest = {
            "format": "inkling_vq4d_u8_aosoa16_v1",
            "bits_per_weight": 2.125,
            "group_size": 128,
            "codebook_entries": 256,
            "n_layers": 24,
            "n_experts": 128,
            "hidden_size": 2304,
            "intermediate_size": 1152,
            "mean_e0_sqnr_db": round(sum(sqnr_samples) / len(sqnr_samples), 3),
        }
        (vq4d_dir / "vq4d_manifest.json").write_text(json.dumps(manifest, indent=2))
        vol.commit()
        print(f"[modal] Phase 2 DONE in {time.time() - t_p2:.1f}s -> committed {vq4d_dir}", flush=True)

    if steps == 0:
        return {
            "out_root": str(out_root),
            "vq4d_dir": str(vq4d_dir) if save_vq4d else None,
            "lora_dir": None,
            "student_loops": student_loops,
            "steps": 0,
            "mean_e0_sqnr_db": round(sum(sqnr_samples) / len(sqnr_samples), 3),
            "elapsed_s": round(time.time() - t_start, 1),
        }

    # -------------------------------------------------------------------------
    # Phase 3: Train recovery LoRA (r=32, q/k/v/o_proj) against cached teacher logits
    # -------------------------------------------------------------------------
    print(f"[modal] Phase 3: Training recovery LoRA (student_loops={student_loops}, steps={steps}, r={rank})...", flush=True)
    base_model.gradient_checkpointing_enable()
    target_modules = detect_targets(base_model)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=target_modules,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()
    set_loop_passes(model, student_loops)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    warmup = max(10, steps // 10)

    def lr_lambda(cur_step: int) -> float:
        if cur_step < warmup:
            return float(cur_step + 1) / float(warmup)
        prog = float(cur_step - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    model.train()
    first_agree = None
    last_agree = 0.0
    last_loss = 0.0
    cursor = 0

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        kl_acc = 0.0
        ce_acc = 0.0
        agree_acc = 0.0

        for _ in range(grad_accum):
            input_ids = cached_inputs[cursor].to(device=device, dtype=torch.long)
            t_top_vals = cached_vals[cursor].to(device=device, dtype=torch.float32)
            t_top_idx = cached_idx[cursor].to(device=device, dtype=torch.long)
            cursor += 1
            labels = input_ids[:, 1:].contiguous()

            s_logits = model(input_ids=input_ids, use_cache=False).logits[:, :-1, :]
            s_top_vals = torch.gather(s_logits, dim=-1, index=t_top_idx).float()

            t_probs = F.softmax(t_top_vals / temp, dim=-1)
            s_log_probs = F.log_softmax(s_top_vals / temp, dim=-1)
            kl_loss = F.kl_div(s_log_probs, t_probs, reduction="sum") / (t_probs.shape[0] * t_probs.shape[1]) * (temp * temp)
            ce_loss = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)).float(), labels.reshape(-1))
            loss = kl_weight * kl_loss + (1.0 - kl_weight) * ce_loss

            with torch.no_grad():
                agree = (s_logits.argmax(dim=-1) == t_top_idx[..., 0]).float().mean().item()

            (loss / grad_accum).backward()
            loss_acc += loss.item() / grad_accum
            kl_acc += kl_loss.item() / grad_accum
            ce_acc += ce_loss.item() / grad_accum
            agree_acc += agree / grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if first_agree is None:
            first_agree = agree_acc
        last_agree = agree_acc
        last_loss = loss_acc

        if step == 1 or step % 10 == 0 or step == steps:
            print(
                f"step {step:4d}/{steps} | loss={loss_acc:.4f} | kl={kl_acc:.4f} | ce={ce_acc:.4f} | "
                f"top1_agree={100.0 * agree_acc:.2f}% | lr={sched.get_last_lr()[0]:.2e} | elapsed={time.time() - t_start:.1f}s",
                flush=True,
            )

        if step % 100 == 0 or step == steps:
            model.save_pretrained(str(lora_dir))
            vol.commit()
            print(f"[modal] Saved & committed LoRA -> {lora_dir}", flush=True)

    return {
        "out_root": str(out_root),
        "vq4d_dir": str(vq4d_dir) if save_vq4d else None,
        "lora_dir": str(lora_dir),
        "student_loops": student_loops,
        "steps": steps,
        "mean_e0_sqnr_db": round(sum(sqnr_samples) / len(sqnr_samples), 3),
        "first_top1_agree_pct": round(100.0 * (first_agree or 0.0), 2),
        "last_top1_agree_pct": round(100.0 * last_agree, 2),
        "last_loss": round(last_loss, 4),
        "elapsed_s": round(time.time() - t_start, 1),
    }


@app.local_entrypoint()
def main(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    student_loops: int = 3,
    steps: int = 250,
    seq_len: int = 512,
    grad_accum: int = 4,
    rank: int = 32,
    alpha: int = 32,
    lr: float = 1e-4,
    save_vq4d: bool = True,
    out_name: str = "vq4d_loop3_recovery",
) -> None:
    res = train_vq4d_lora.remote(
        model_id=model_id,
        student_loops=student_loops,
        steps=steps,
        seq_len=seq_len,
        grad_accum=grad_accum,
        rank=rank,
        alpha=alpha,
        lr=lr,
        save_vq4d=save_vq4d,
        out_name=out_name,
    )
    print("RESULT:", res)
