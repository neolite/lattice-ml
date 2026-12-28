#!/usr/bin/env python3
"""
modal_export_mobile_pro.py — Build & verify v2-Mobile-Pro (~5.0 GiB, iPhone 15 Pro Max 8 GB & 8 GB Mac):
  - Sensitive boundary layers (L00, L01, L06, L17, L22, L23): VQ4D-u8 (mode=0, 2.125 bpw, 10.20 dB)
  - Inner Core (L07..L16): VQ8D-11b-sgn (mode=4, 1.500 bpw, 7.17 dB, reused from /vol/v2_mobile_qad)
  - Mid Outer (L02..L05, L18..L21): VQ8D-u8 (mode=3, 1.125 bpw, 4.98 dB, reused from /vol/v2_mobile_qad)
  - Recovery KL-LoRA: r=64, alpha=64 (0 extra runtime RAM/latency!), 600 steps on mixed Code/Math/Chat/Wiki
  - Auto-verifies all 5 standard benchmarks vs BF16 + uploads to HF & ModelScope AI!
"""
from __future__ import annotations

import json
import modal

app = modal.App("lattice-v2-mobile-pro")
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
    .add_local_file("scripts/modal_export_v3_and_compact.py", "/app/export_helpers.py")
)

SENSITIVE_VQ4D_LAYERS = {0, 1, 6, 17, 22, 23}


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
def build_mobile_pro(steps: int = 600, rank: int = 64) -> dict:
    import os
    import shutil
    import sys
    import time
    from pathlib import Path
    import torch
    from huggingface_hub import HfApi
    from modelscope.hub.api import HubApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/app")
    import quantize_vq4d as qv
    import export_helpers as eh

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

    # Phase 1: Teacher cache (600 steps x 4 = 2400 mixed batches)
    c_in, c_v, c_i = eh._cache_mixed_teacher(base_model, tokenizer, device, steps * 4, tag="mobile-pro")

    # Phase 2: Assemble hybrid 24L (~5.0 GiB total):
    #   - L00, L01, L22, L23: reuse VQ4D-u8 (mode=0, 10.20 dB) from /vol/v3_w3_hybrid/vq4d
    #   - L06, L17: quantize VQ4D-u8 (mode=0, 10.20 dB) fresh (~12s total!)
    #   - All other 18 layers: reuse VQ8D-11b-sgn / VQ8D-u8 from /vol/v2_mobile_qad/vq4d
    q_v1, fwht_forward, _, dequant_proj, _ = eh._shared_helpers(device, qv)
    out_root = Path("/vol/v2_mobile_pro")
    vq_dir = out_root / "vq4d"
    lora_dir = out_root / "lora"
    vq_dir.mkdir(parents=True, exist_ok=True)
    lora_dir.mkdir(parents=True, exist_ok=True)

    src_mob = Path("/vol/v2_mobile_qad/vq4d")
    src_w3 = Path("/vol/v3_w3_hybrid/vq4d")

    import inspect
    import math
    import numpy as np

    expert_mods = [(n, m) for n, m in base_model.named_modules() if n.endswith(".mlp.experts")]
    core_sq, outer_sq = [], []
    t_p2 = time.time()

    with torch.no_grad():
        for L, (_, exp_mod) in enumerate(expert_mods):
            if L in SENSITIVE_VQ4D_LAYERS:
                if L in (0, 1, 22, 23) and (src_w3 / f"L{L:02d}.vq4d").exists():
                    shutil.copy2(src_w3 / f"L{L:02d}.vq4d", vq_dir / f"L{L:02d}.vq4d")
                    shutil.copy2(src_w3 / f"L{L:02d}.signs", vq_dir / f"L{L:02d}.signs")
                    sq = eh._dequant_layer_from_disk(vq_dir / f"L{L:02d}.vq4d", vq_dir / f"L{L:02d}.signs", exp_mod, q_v1, dequant_proj, device)
                else:
                    # Quantize L06 / L17 to VQ4D-u8 (mode=0, 10.20 dB)
                    gu_p, dn_p = exp_mod.gate_up_proj, exp_mod.down_proj
                    n_exp = 128
                    fwd_src = inspect.getsource(type(exp_mod).forward)
                    gu_is_transposed = (dn_p.shape[1] == 1152 and dn_p.shape[2] == 2304) or ("F.linear" not in fwd_src and "@ self.gate_up_proj" in fwd_src)
                    gu_is_interleaved = ("::2" in fwd_src)
                    lw, ls = [[], [], []], [[], [], []]
                    layer_signs = bytearray()
                    sq = 0.0
                    for eid in range(n_exp):
                        W13 = gu_p.data[eid].T.contiguous() if gu_is_transposed else gu_p.data[eid]
                        W2 = dn_p.data[eid].T.contiguous() if gu_is_transposed else dn_p.data[eid]
                        Wg, Wu = (W13[0::2], W13[1::2]) if gu_is_interleaved else (W13[:1152], W13[1152:])
                        for pi, (W, bo, bi) in enumerate(((Wg, 384, 768), (Wu, 384, 768), (W2, 768, 384))):
                            wa, sa, su_b, sv_b = q_v1.quantize(W, bo, bi, L * 1000 + eid * 3 + pi)
                            lw[pi].append(wa)
                            ls[pi].append(sa)
                            layer_signs.extend(su_b)
                            layer_signs.extend(sv_b)
                    with open(vq_dir / f"L{L:02d}.vq4d", "wb") as f:
                        for pi in range(3):
                            np.stack(lw[pi], axis=0).tofile(f)
                        for pi in range(3):
                            np.stack(ls[pi], axis=0).tofile(f)
                    with open(vq_dir / f"L{L:02d}.signs", "wb") as f:
                        f.write(layer_signs)
                        np.ones(n_exp * 3, dtype=np.float32).tofile(f)
                    sq = eh._dequant_layer_from_disk(vq_dir / f"L{L:02d}.vq4d", vq_dir / f"L{L:02d}.signs", exp_mod, q_v1, dequant_proj, device)
                print(f"  [mobile-pro] L{L:02d} upgraded to VQ4D-u8 | SQNR={sq:.2f} dB", flush=True)
            else:
                shutil.copy2(src_mob / f"L{L:02d}.vq4d", vq_dir / f"L{L:02d}.vq4d")
                shutil.copy2(src_mob / f"L{L:02d}.signs", vq_dir / f"L{L:02d}.signs")
                sq = eh._dequant_layer_from_disk(vq_dir / f"L{L:02d}.vq4d", vq_dir / f"L{L:02d}.signs", exp_mod, q_v1, dequant_proj, device)
            (core_sq if 6 <= L <= 17 else outer_sq).append(sq)

    mean_core = sum(core_sq) / len(core_sq)
    mean_outer = sum(outer_sq) / len(outer_sq)
    vq_gib = sum(p.stat().st_size for p in vq_dir.iterdir()) / (1024 ** 3)
    print(f"[mobile-pro] 24L ready in {time.time()-t_p2:.1f}s | vq4d={vq_gib:.2f} GiB | Core={mean_core:.2f} dB, Outer={mean_outer:.2f} dB", flush=True)

    # Phase 3: 600-step r=64 Mixed KL-LoRA
    merged, lf, ll = eh._train_kl_lora(
        base_model, c_in, c_v, c_i, lora_dir, device,
        steps=steps, rank=rank, alpha=rank, lr=1.0e-4, tag="mobile-pro"
    )
    vol.commit()

    # Phase 4: 5 Verified Benchmarks
    bench = eh._run_5_benchmarks(merged, tokenizer, device, "v2-Mobile-Pro", mean_core, mean_outer)
    bench["vq4d_gib"] = round(vq_gib, 2)
    bench["loss_first"] = lf
    bench["loss_last"] = ll
    bench["total_s"] = round(time.time() - t0, 1)
    Path("/vol/bench_verified/res_v2_Mobile_Pro.json").write_text(json.dumps(bench, indent=2))
    vol.commit()

    # Phase 5: Upload updated vq4d/ + lora/ to ufadev/Inkling-2-Mini-VQ4D-v2-Mobile (HF + ModelScope AI)
    repo_id = "ufadev/Inkling-2-Mini-VQ4D-v2-Mobile"
    hf_tok = os.environ.get("HF_TOKEN")
    if hf_tok:
        api = HfApi(token=hf_tok)
        api.upload_folder(
            repo_id=repo_id, folder_path=str(vq_dir), path_in_repo="vq4d",
            commit_message=f"Upgrade to v2-Mobile-Pro (~5.0 GiB: 6 sensitive layers VQ4D-u8, WikiText2 PPL={bench['wikitext2_ppl']})",
        )
        api.upload_folder(
            repo_id=repo_id, folder_path=str(lora_dir), path_in_repo="lora",
            commit_message=f"Add r={rank} 600-step Mixed KL-LoRA (loss {lf}->{ll}, MMLU={bench['mmlu_acc']}%)",
        )
        print(f"[mobile-pro] Uploaded to HF {repo_id}", flush=True)
    ms_tok = os.environ.get("MODELSCOPE_SDK_TOKEN")
    if ms_tok:
        try:
            ms_api = HubApi(endpoint="https://www.modelscope.ai")
            ms_api.login(ms_tok)
            ms_api.upload_folder(repo_id=repo_id, folder_path=str(vq_dir), path_in_repo="vq4d", commit_message="Upgrade to v2-Mobile-Pro")
            ms_api.upload_folder(repo_id=repo_id, folder_path=str(lora_dir), path_in_repo="lora", commit_message="Add r=64 Mixed KL-LoRA")
            print(f"[mobile-pro] Uploaded to ModelScope AI {repo_id}", flush=True)
        except Exception as e:
            print(f"[mobile-pro] ModelScope upload warning: {e}", flush=True)

    return bench


@app.local_entrypoint()
def main():
    res = build_mobile_pro.remote(600, 64)
    print("MOBILE_PRO_RESULT=" + json.dumps(res), flush=True)
