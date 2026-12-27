#!/usr/bin/env python3
"""
eval_quality.py - Reproducible weight-level and model-level quality evaluation for
Inkling-2-Mini VQ4D-u8 against the original ModelOpt mixed NVFP4/MXFP8 checkpoint.

Modes:
  weights : decode all 24 layers x 128 experts x 3 matrices and report SQNR and matvec cosine.
  model   : stream experts from the original safetensors or VQ4D files into a meta-initialized
            HuggingFace Inkling2LoopForCausalLM on CUDA and compare greedy generations (plus
            optional teacher-forced KL/top-1 agreement).
  all     : run both stages and write one JSON report.

Example (inside the PyTorch/Transformers environment):
  python scripts/eval_quality.py --mode all --device cuda \
      --base-dir models/Inkling-2-Mini \
      --vq4d-dir models/Inkling-2-Mini-VQ4D/vq4d \
      --output models/Inkling-2-Mini-VQ4D/quality_report_full.json
"""

import argparse
import gc
import json
import math
import re
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from quantize_vq4d import (
    MAJORANA_H12,
    VQ4D_LUT256_F32,
    ModelOptExpertDecoder,
    SafetensorsModelReader,
    _hadamard_pow2,
)

VQ4D_W_E_BYTES = 663_552
VQ4D_S_E_BYTES = 41_472
VQ4D_W_TOTAL = 128 * VQ4D_W_E_BYTES
VQ4D_S_TOTAL = 128 * VQ4D_S_E_BYTES
VQ4D_OFF_W = (0, VQ4D_W_TOTAL, 2 * VQ4D_W_TOTAL)
VQ4D_OFF_S = (3 * VQ4D_W_TOTAL, 3 * VQ4D_W_TOTAL + VQ4D_S_TOTAL, 3 * VQ4D_W_TOTAL + 2 * VQ4D_S_TOTAL)
VQ4D_SPECS = (
    (0, 1152, 2304, 384, 768),
    (1, 1152, 2304, 384, 768),
    (2, 2304, 1152, 768, 384),
)
VQ4D_SIGN_OFFSETS = ((0, 288), (432, 720), (864, 1008))
VQ4D_SIGN_STRIDE = 1296
EOS_TOKEN_ID = 200006
MODEL_TOKEN = 200001


class VQ4DTorch:
    def __init__(self, device):
        self.device = torch.device(device)
        self.lut = torch.tensor(VQ4D_LUT256_F32, dtype=torch.float32, device=self.device)
        self.h12 = torch.tensor(
            (MAJORANA_H12 * (1.0 / math.sqrt(12.0))).astype(np.float32), device=self.device
        )
        self._hpow = {}

    def _fwht_pow2_last(self, x):
        n = x.shape[-1]
        h = self._hpow.get(n)
        if h is None:
            h = torch.tensor(_hadamard_pow2(n), dtype=torch.float32, device=self.device)
            self._hpow[n] = h
        return (x.reshape(-1, n) @ h).reshape(x.shape)

    def _fwht12(self, x, block):
        if block % 12 != 0:
            raise ValueError(f"block {block} is not divisible by 12")
        sub = block // 12
        orig = x.shape
        y = self._fwht_pow2_last(x.reshape(-1, 12, sub).contiguous())
        y = torch.matmul(self.h12, y)
        return y.reshape(orig)

    def _unpack_signs(self, bits):
        shifts = torch.arange(7, -1, -1, dtype=torch.int32, device=self.device)
        b = bits.to(torch.int32)[:, None]
        vals = ((((b >> shifts[None, :]) & 1).to(torch.float32) * 2.0) - 1.0).reshape(-1)
        return vals

    @torch.no_grad()
    def dequant(self, w_ao, s_ao, su_bits, sv_bits, block_out, block_in):
        rb, k16, _ = w_ao.shape
        M = rb * 16
        K = k16 * 16
        w_u32 = w_ao.permute(0, 2, 1).reshape(M, k16).to(torch.int64)
        s_f32 = s_ao.permute(0, 2, 1).reshape(M, K // 128).float()
        i0 = w_u32 & 0xFF
        i1 = (w_u32 >> 8) & 0xFF
        i2 = (w_u32 >> 16) & 0xFF
        i3 = (w_u32 >> 24) & 0xFF
        w_q = torch.stack(
            [self.lut[i0], self.lut[i1], self.lut[i2], self.lut[i3]], dim=2
        ).reshape(M, K // 128, 128)
        w_rot_hat = (w_q * s_f32[:, :, None]).reshape(M, K)
        su = self._unpack_signs(su_bits)
        sv = self._unpack_signs(sv_bits)
        y = self._fwht12(w_rot_hat, block_in)
        y = self._fwht12(y.T.contiguous(), block_out).T
        return (y * su[None, :]) * sv[:, None]


def vq4d_layer_maps(vq4d_dir, layer):
    d = Path(vq4d_dir)
    mm = np.memmap(d / f"L{layer:02d}.vq4d", dtype=np.uint8, mode="r")
    sg = np.memmap(d / f"L{layer:02d}.signs", dtype=np.uint8, mode="r")
    return mm, sg


@torch.no_grad()
def vq4d_expert_mats_f32(mm, sg, expert, dec):
    outs = []
    for p, (_, M, K, bo, bi) in enumerate(VQ4D_SPECS):
        off_w = VQ4D_OFF_W[p] + expert * VQ4D_W_E_BYTES
        raw_w = mm[off_w : off_w + VQ4D_W_E_BYTES]
        w_ao = torch.from_numpy(
            raw_w.view("<u4").reshape(M // 16, K // 16, 16).copy()
        ).to(dec.device)
        off_s = VQ4D_OFF_S[p] + expert * VQ4D_S_E_BYTES
        raw_s = mm[off_s : off_s + VQ4D_S_E_BYTES]
        s_ao = torch.from_numpy(
            raw_s.view("<f2").reshape(M // 16, K // 128, 16).copy()
        ).to(dec.device)
        su_off, sv_off = VQ4D_SIGN_OFFSETS[p]
        base = expert * VQ4D_SIGN_STRIDE
        su_np = np.array(sg[base + su_off : base + su_off + K // 8], dtype=np.uint8)
        sv_np = np.array(sg[base + sv_off : base + sv_off + M // 8], dtype=np.uint8)
        su = torch.from_numpy(su_np).to(dec.device)
        sv = torch.from_numpy(sv_np).to(dec.device)
        outs.append(dec.dequant(w_ao, s_ao, su, sv, bo, bi))
    return outs


def decode_teacher_expert_f32(reader, layer, expert, dec):
    base = f"model.llm.layers.{layer}.mlp.experts"
    w13_name = f"{base}.w13_weight"
    mx = reader.dtype(w13_name) == "F8_E4M3"
    if mx:
        W13 = dec.decode_mxfp8(
            reader.tensor(w13_name)[expert], reader.tensor(f"{base}.w13_weight_scale")[expert]
        )
        W2 = dec.decode_mxfp8(
            reader.tensor(f"{base}.w2_weight")[expert], reader.tensor(f"{base}.w2_weight_scale")[expert]
        )
    else:
        W13 = dec.decode_nvfp4(
            reader.tensor(w13_name)[expert],
            reader.tensor(f"{base}.w13_weight_scale")[expert],
            float(reader.tensor(f"{base}.w13_weight_amax")[expert]),
            float(reader.tensor(f"{base}.w13_weight_outer_scale_denominator")[0]),
        )
        W2 = dec.decode_nvfp4(
            reader.tensor(f"{base}.w2_weight")[expert],
            reader.tensor(f"{base}.w2_weight_scale")[expert],
            float(reader.tensor(f"{base}.w2_weight_amax")[expert]),
            float(reader.tensor(f"{base}.w2_weight_outer_scale_denominator")[0]),
        )
    return W13[0::2].contiguous(), W13[1::2].contiguous(), W2.contiguous(), mx


def _parse_subset(spec, total):
    if not spec:
        return list(range(total))
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted({x for x in out if 0 <= x < total})


def evaluate_weights(args, report, layers, experts):
    device = torch.device(args.device)
    base_st = Path(args.base_dir) / "model-00001-of-00001.safetensors"
    reader = SafetensorsModelReader(base_st)
    dec_t = ModelOptExpertDecoder(args.device)
    dec_q = VQ4DTorch(args.device)
    gen = torch.Generator(device=device)
    layer_reports = {}
    worst = []
    all_sqnr = []
    all_cos = []
    t_start = time.time()
    n_layers = len(layers)
    for li, L in enumerate(layers):
        t0 = time.time()
        mm, sg = vq4d_layer_maps(args.vq4d_dir, L)
        fmt = "mxfp8" if reader.dtype(f"model.llm.layers.{L}.mlp.experts.w13_weight") == "F8_E4M3" else "nvfp4"
        layer_sqnr = []
        layer_cos = []
        for eid in experts:
            tg, tu, td, _ = decode_teacher_expert_f32(reader, L, eid, dec_t)
            qg, qu, qd = vq4d_expert_mats_f32(mm, sg, eid, dec_q)
            for p, (name, a, b) in enumerate((("gate", tg, qg), ("up", tu, qu), ("down", td, qd))):
                num = float(a.square().sum().item())
                den = float((a - b).square().sum().item())
                sqnr = 10.0 * math.log10(max(num, 1e-30) / max(den, 1e-30))
                gen.manual_seed(L * 1_000_000 + eid * 10 + p)
                x = torch.randn((a.shape[1], 8), generator=gen, device=device)
                ya = a @ x
                yb = b @ x
                cos = float(
                    (ya * yb).sum()
                    / torch.clamp(ya.norm() * yb.norm(), min=1e-12)
                )
                layer_sqnr.append(sqnr)
                layer_cos.append(cos)
                all_sqnr.append(sqnr)
                all_cos.append(cos)
                worst.append(
                    {"layer": L, "expert": eid, "matrix": name, "sqnr_db": round(sqnr, 4), "matvec_cos": round(cos, 6)}
                )
                worst.sort(key=lambda r: r["sqnr_db"])
                del worst[10:]
            del tg, tu, td, qg, qu, qd
        del mm, sg
        layer_reports[f"{L:02d}"] = {
            "format": fmt,
            "matrices": len(layer_sqnr),
            "sqnr_db_mean": round(float(np.mean(layer_sqnr)), 4),
            "sqnr_db_min": round(float(np.min(layer_sqnr)), 4),
            "sqnr_db_max": round(float(np.max(layer_sqnr)), 4),
            "matvec_cos_mean": round(float(np.mean(layer_cos)), 6),
            "matvec_cos_min": round(float(np.min(layer_cos)), 6),
            "matvec_cos_max": round(float(np.max(layer_cos)), 6),
            "seconds": round(time.time() - t0, 2),
        }
        elapsed = time.time() - t_start
        eta = elapsed / (li + 1) * (n_layers - li - 1)
        print(
            f"[weights] L{L:02d} {fmt}: {len(layer_sqnr)} mats "
            f"SQNR {layer_reports[f'{L:02d}']['sqnr_db_mean']:.3f} dB "
            f"cos {layer_reports[f'{L:02d}']['matvec_cos_mean']:.5f} "
            f"({time.time()-t0:.1f}s, ETA {eta:.0f}s)",
            flush=True,
        )
        report["weights"] = {
            "layers": layer_reports,
            "overall": {
                "matrices": len(all_sqnr),
                "sqnr_db_mean": round(float(np.mean(all_sqnr)), 4),
                "sqnr_db_min": round(float(np.min(all_sqnr)), 4),
                "sqnr_db_max": round(float(np.max(all_sqnr)), 4),
                "matvec_cos_mean": round(float(np.mean(all_cos)), 6),
                "matvec_cos_min": round(float(np.min(all_cos)), 6),
                "matvec_cos_max": round(float(np.max(all_cos)), 6),
            },
            "worst_10": worst,
            "seconds": round(elapsed, 2),
            "settings": {
                "layers": layers,
                "experts": experts,
                "vectors_per_matrix": 8,
                "codebook_entries": 256,
                "bits_per_weight": 2.125,
            },
        }
        if args.output:
            Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report["weights"]


def _import_hf():
    from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForCausalLM
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming

    return AutoConfig, AutoTokenizer, Inkling2LoopForCausalLM, get_checkpoint_conversion_mapping, WeightRenaming, WeightConverter


def load_streaming_hf_model(base_dir, device):
    from safetensors import safe_open

    AutoConfig, _, Inkling2LoopForCausalLM, get_map, WeightRenaming, WeightConverter = _import_hf()
    base_dir = Path(base_dir)
    st = base_dir / "model-00001-of-00001.safetensors"
    transforms = get_map("inkling2_loop_text")

    def map_key(key):
        cur = key
        for t in transforms:
            if not isinstance(t, WeightRenaming) or isinstance(t, WeightConverter):
                continue
            nk, src = t.rename_source_key(cur)
            if src is not None:
                cur = nk
        return cur

    with open(st, "rb") as f:
        import struct

        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    keys = [k for k in hdr if k != "__metadata__"]
    non_expert = [k for k in keys if not k.startswith("model.visual.") and ".mlp.experts." not in k]
    cfg = AutoConfig.from_pretrained(base_dir, local_files_only=True)
    unpadded = int(getattr(cfg.text_config, "unpadded_vocab_size", 200058))
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(cfg.text_config)
    torch.set_default_dtype(prev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    target = {k: v for k, v in model.state_dict().items() if ".mlp.experts." not in k}

    def set_state(key, tensor):
        mod_path, _, attr = key.rpartition(".")
        mod = model.get_submodule(mod_path)
        tgt = target[key]
        tensor = tensor.to(device=device, dtype=tgt.dtype)
        if attr in mod._parameters:
            mod._parameters[attr] = torch.nn.Parameter(tensor, requires_grad=False)
        elif attr in mod._buffers:
            mod._buffers[attr] = tensor
        else:
            raise KeyError(key)

    with safe_open(str(st), framework="pt", device="cpu") as f:
        for src in non_expert:
            if src == "model.llm.middle_cycle_cross_pass_kv_queries":
                continue
            if src == "model.llm.middle_cycle_cross_pass_queries":
                q = f.get_tensor(src).unflatten(0, (-1, 2))
                kv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").unflatten(0, (-1, 2))
                set_state("model.message_input.query", torch.cat([q[:, :1], kv, q[:, 1:]], dim=1))
                del q, kv
                continue
            tgt_name = map_key(src)
            if tgt_name == "model.llm.unembed.weight":
                tgt_name = "lm_head.weight"
                t = f.get_tensor(src)[:unpadded]
            else:
                t = f.get_tensor(src)
            set_state(tgt_name, t)
            del t
    gc.collect()
    torch.cuda.empty_cache()
    box = {"provider": None}
    for li, layer in enumerate(model.model.layers):
        experts = layer.mlp.experts
        experts._layer_idx = li
        experts._provider_box = box
        experts.forward = _streaming_experts_forward.__get__(experts, type(experts))
    return model, cfg, unpadded, box


@torch.no_grad()
def _streaming_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    provider = self._provider_box["provider"]
    if provider is None:
        raise RuntimeError("No expert provider installed")
    final = torch.zeros_like(hidden_states, dtype=torch.float32)
    expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    layer_idx = self._layer_idx
    for e_t in expert_hit:
        e = int(e_t[0])
        if e == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[e])
        cur = hidden_states[token_idx]
        gu_w, down_w = provider.get(layer_idx, e)
        gu = F.linear(cur, gu_w)
        act = self._apply_gate(gu)
        out = F.linear(act, down_w)
        out = out * top_k_weights[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, out.float())
    return final.to(hidden_states.dtype)


class _BaseProvider:
    def __init__(self, device, max_cache_gb):
        self.device = torch.device(device)
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.max_bytes = int(max_cache_gb * 1024**3)
        self.calls = 0
        self.misses = 0

    def _put(self, key, gu, dn, nbytes):
        self.cache[key] = (gu, dn)
        self.cache_bytes += nbytes
        while self.cache_bytes > self.max_bytes and len(self.cache) > 1:
            _, (og, od) = self.cache.popitem(last=False)
            self.cache_bytes -= (og.numel() + od.numel()) * 2

    @torch.no_grad()
    def get(self, layer, expert):
        key = (layer, expert)
        hit = self.cache.get(key)
        self.calls += 1
        if hit is not None:
            self.cache.move_to_end(key)
            return hit
        self.misses += 1
        return self._decode(layer, expert)

    def stats(self):
        return {
            "calls": self.calls,
            "misses": self.misses,
            "hit_rate": round(1.0 - self.misses / max(self.calls, 1), 4),
            "cache_gb": round(self.cache_bytes / 1e9, 3),
        }


class TeacherProvider(_BaseProvider):
    def __init__(self, reader, device, max_cache_gb):
        super().__init__(device, max_cache_gb)
        self.reader = reader
        self.dec = ModelOptExpertDecoder(device)

    @torch.no_grad()
    def _decode(self, layer, expert):
        tg, tu, td, _ = decode_teacher_expert_f32(self.reader, layer, expert, self.dec)
        gu = torch.cat([tg, tu], dim=0).to(torch.bfloat16).contiguous()
        dn = td.to(torch.bfloat16).contiguous()
        del tg, tu, td
        nbytes = (gu.numel() + dn.numel()) * 2
        self._put((layer, expert), gu, dn, nbytes)
        return gu, dn


class VQ4DProvider(_BaseProvider):
    def __init__(self, vq4d_dir, device, max_cache_gb):
        super().__init__(device, max_cache_gb)
        self.vq4d_dir = Path(vq4d_dir)
        self.dec = VQ4DTorch(device)
        self.maps = {}

    def _layer_maps(self, layer):
        m = self.maps.get(layer)
        if m is None:
            m = vq4d_layer_maps(self.vq4d_dir, layer)
            self.maps[layer] = m
        return m

    @torch.no_grad()
    def _decode(self, layer, expert):
        mm, sg = self._layer_maps(layer)
        gate, up, down = vq4d_expert_mats_f32(mm, sg, expert, self.dec)
        gu = torch.cat([gate, up], dim=0).to(torch.bfloat16).contiguous()
        dn = down.to(torch.bfloat16).contiguous()
        del gate, up, down
        nbytes = (gu.numel() + dn.numel()) * 2
        self._put((layer, expert), gu, dn, nbytes)
        return gu, dn


PILOT_PROMPTS = [
    {"id": "chat_ref", "category": "chat", "content": "Hi! Explain Apple Silicon Unified Memory in 2 sentences."},
    {"id": "math_add", "category": "math", "content": "What is 17 * 23? Answer with the number only.", "expected_number": "391"},
    {"id": "code_add", "category": "code", "content": "Write a Python function add(a, b) that returns the sum of a and b. Return only the code.", "code_test": "assert add(2, 3) == 5 and add(-1, 1) == 0"},
]

SUITE_PROMPTS = [
    {"id": "m01", "category": "math", "content": "Compute 19 * 27. Give only the final number.", "expected_number": "513"},
    {"id": "m02", "category": "math", "content": "Compute 144 / 12 + 7 * 8. Give only the final number.", "expected_number": "68"},
    {"id": "m03", "category": "math", "content": "What is 15% of 240? Give only the number.", "expected_number": "36"},
    {"id": "m04", "category": "math", "content": "A train travels 60 km/h for 2.5 hours. How many km does it travel? Give only the number.", "expected_number": "150"},
    {"id": "m05", "category": "math", "content": "Solve 3x + 7 = 28. Give only x.", "expected_number": "7"},
    {"id": "m06", "category": "math", "content": "What is the sum of the first 10 positive integers? Give only the number.", "expected_number": "55"},
    {"id": "m07", "category": "math", "content": "If a rectangle has length 12 and width 5, what is its area? Give only the number.", "expected_number": "60"},
    {"id": "m08", "category": "math", "content": "Compute 7! (7 factorial). Give only the number.", "expected_number": "5040"},
    {"id": "m09", "category": "math", "content": "What is 81 ** 0.5? Give only the number.", "expected_number": "9"},
    {"id": "m10", "category": "math", "content": "A shirt costs 40 dollars and is discounted by 25%. What is the final price in dollars? Give only the number.", "expected_number": "30"},
    {"id": "c01", "category": "code", "content": "Write a Python function square(n) that returns n squared. Return only code.", "code_test": "assert square(5) == 25 and square(-3) == 9"},
    {"id": "c02", "category": "code", "content": "Write a Python function is_even(n) that returns True if n is even else False. Return only code.", "code_test": "assert is_even(4) is True and is_even(7) is False"},
    {"id": "c03", "category": "code", "content": "Write a Python function reverse_string(s) that returns the reversed string. Return only code.", "code_test": "assert reverse_string('abc') == 'cba' and reverse_string('') == ''"},
    {"id": "c04", "category": "code", "content": "Write a Python function max_of_list(xs) that returns the largest item in a non-empty list. Return only code.", "code_test": "assert max_of_list([1, 5, 3]) == 5 and max_of_list([-2, -1]) == -1"},
    {"id": "c05", "category": "code", "content": "Write a Python function count_vowels(s) that counts lowercase vowels in a string. Return only code.", "code_test": "assert count_vowels('hello') == 2 and count_vowels('xyz') == 0"},
    {"id": "c06", "category": "code", "content": "Write a Python function is_palindrome(s) that returns True if s reads the same backward. Return only code.", "code_test": "assert is_palindrome('aba') is True and is_palindrome('abc') is False"},
    {"id": "c07", "category": "code", "content": "Write a Python function factorial(n) for n >= 0 using recursion or a loop. Return only code.", "code_test": "assert factorial(0) == 1 and factorial(5) == 120"},
    {"id": "c08", "category": "code", "content": "Write a Python function sum_list(xs) that returns the sum of a list of numbers. Return only code.", "code_test": "assert sum_list([1, 2, 3]) == 6 and sum_list([]) == 0"},
    {"id": "c09", "category": "code", "content": "Write a Python function unique(xs) that returns a list of unique values preserving order. Return only code.", "code_test": "assert unique([3, 1, 3, 2, 1]) == [3, 1, 2]"},
    {"id": "c10", "category": "code", "content": "Write a Python function fib(n) returning the n-th Fibonacci number with fib(0)=0 and fib(1)=1. Return only code.", "code_test": "assert [fib(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]"},
    {"id": "r01", "category": "open", "content": "Explain the difference between RAM and SSD in two sentences.", "keyword": "ssd"},
    {"id": "r02", "category": "open", "content": "Name the capital of France and one famous landmark there.", "keyword": "paris"},
    {"id": "r03", "category": "open", "content": "What does CPU stand for?", "keyword": "central processing unit"},
    {"id": "r04", "category": "open", "content": "Explain why the sky appears blue in one sentence.", "keyword": "scatter"},
    {"id": "r05", "category": "open", "content": "Give two benefits of version control systems like git.", "keyword": "history"},
    {"id": "r06", "category": "open", "content": "Перечисли три основных свойства операционной системы.", "keyword": "управ"},
    {"id": "r07", "category": "open", "content": "Что такое кэш-память? Ответь одним предложением.", "keyword": "данн"},
    {"id": "r08", "category": "open", "content": "Почему важно писать тесты для программ? Ответь кратко.", "keyword": "ошиб"},
    {"id": "r09", "category": "open", "content": "What is the difference between a list and a tuple in Python?", "keyword": "immutable"},
    {"id": "r10", "category": "open", "content": "Give one example of a binary search tree use case.", "keyword": "search"},
]


def _prompt_list(name):
    return PILOT_PROMPTS if name == "pilot" else SUITE_PROMPTS


def encode_prompt(tok, content, effort):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        reasoning_effort=effort,
    )
    return list(ids) + [MODEL_TOKEN]


@torch.no_grad()
def generate_greedy(model, tok, prompt_ids, max_new_tokens, device, unpadded, capture_logits=False):
    t0 = time.time()
    out = model(input_ids=torch.tensor([prompt_ids], device=device), use_cache=True)
    prefill_s = time.time() - t0
    past = out.past_key_values
    logits = out.logits[0, -1, :unpadded].float()
    gen_ids = []
    captured = []
    chosen_lp = []
    step_times = []
    for step in range(max_new_tokens):
        lsm = torch.log_softmax(logits, dim=-1)
        nxt = int(torch.argmax(logits).item())
        gen_ids.append(nxt)
        chosen_lp.append(float(lsm[nxt].item()))
        if capture_logits:
            captured.append(logits.cpu())
        if step + 1 < max_new_tokens:
            t1 = time.time()
            out = model(
                input_ids=torch.tensor([[nxt]], device=device),
                past_key_values=past,
                use_cache=True,
            )
            torch.cuda.synchronize()
            step_times.append(time.time() - t1)
            past = out.past_key_values
            logits = out.logits[0, -1, :unpadded].float()
    total_decode = sum(step_times)
    return {
        "ids": gen_ids,
        "text": tok.decode(gen_ids, skip_special_tokens=False),
        "prompt_tokens": len(prompt_ids),
        "prefill_s": round(prefill_s, 2),
        "decode_s": round(total_decode, 2),
        "ms_per_token": round(1000.0 * total_decode / max(len(step_times), 1), 2),
        "tok_s": round(len(step_times) / total_decode, 3) if total_decode > 0 else 0.0,
        "chosen_logprob_mean": round(float(np.mean(chosen_lp)), 4),
        "eos_seen": EOS_TOKEN_ID in gen_ids,
        "logits": captured,
    }


@torch.no_grad()
def teacher_forced_metrics(model, prompt_ids, teacher_ids, teacher_logits, device, unpadded):
    out = model(input_ids=torch.tensor([prompt_ids], device=device), use_cache=True)
    past = out.past_key_values
    logits = out.logits[0, -1, :unpadded].float()
    kls = []
    top1 = []
    for s, tid in enumerate(teacher_ids):
        tl = torch.log_softmax(teacher_logits[s].to(device=device, dtype=torch.float32), dim=-1)
        sl = torch.log_softmax(logits, dim=-1)
        kl = float((tl.exp() * (tl - sl)).sum().item())
        kls.append(kl)
        top1.append(int(torch.argmax(logits).item() == torch.argmax(tl).item()))
        if s + 1 < len(teacher_ids):
            out = model(
                input_ids=torch.tensor([[tid]], device=device),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            logits = out.logits[0, -1, :unpadded].float()
    return {
        "steps": len(teacher_ids),
        "kl_mean": round(float(np.mean(kls)), 5),
        "kl_sum": round(float(np.sum(kls)), 5),
        "top1_agree": round(float(np.mean(top1)), 4),
        "top1_match_count": int(sum(top1)),
    }


def _strip_thinking(text):
    if "<|content_text|>" in text:
        part = text.rsplit("<|content_text|>", 1)[1].split("<|end_message|>")[0]
        if part.strip():
            return part
    return text.replace("<|content_thinking|>", "").replace("<|end_message|>", "")


def check_output(prompt, text):
    cat = prompt.get("category")
    if cat not in ("math", "code", "open"):
        return None
    if "<|content_text|>" not in text:
        return None
    body = text.rsplit("<|content_text|>", 1)[1].split("<|end_message|>")[0].strip()
    if not body:
        return None
    if cat == "math" and "expected_number" in prompt:
        nums = re.findall(r"-?\d+(?:\.\d+)?", body)
        return bool(nums) and nums[-1] == prompt["expected_number"]
    if cat == "code" and "code_test" in prompt:
        m = re.search(r"```(?:python)?\s*(.*?)```", body, flags=re.S)
        code = m.group(1) if m else body
        code = re.sub(r"<\|[^|>]+\|>", "", code).strip()
        try:
            r = subprocess.run(
                [sys.executable, "-I", "-c", code + "\n" + prompt["code_test"]],
                timeout=8,
                capture_output=True,
                text=True,
            )
            return r.returncode == 0
        except Exception:
            return False
    if "keyword" in prompt:
        return prompt["keyword"].lower() in text.lower()
    return None


def evaluate_model(args, report, prompt_set):
    AutoConfig, AutoTokenizer, _, _, _, _ = _import_hf()
    device = str(torch.device(args.device))
    model, cfg, unpadded, box = load_streaming_hf_model(args.base_dir, args.device)
    tok = AutoTokenizer.from_pretrained(args.base_dir, local_files_only=True)
    prompts = _prompt_list(prompt_set)
    if args.limit_prompts > 0:
        prompts = prompts[: args.limit_prompts]
    max_new = args.max_new_tokens
    base_st = Path(args.base_dir) / "model-00001-of-00001.safetensors"
    reader = SafetensorsModelReader(base_st)
    variants = ["teacher", "vq4d"]

    def switch(variant):
        box["provider"] = None
        gc.collect()
        torch.cuda.empty_cache()
        if variant == "teacher":
            prov = TeacherProvider(reader, args.device, args.expert_cache_gb)
        else:
            prov = VQ4DProvider(args.vq4d_dir, args.device, args.expert_cache_gb)
        box["provider"] = prov
        return prov

    results = {}
    for variant in variants:
        prov = switch(variant)
        torch.cuda.reset_peak_memory_stats()
        print(f"[model] variant={variant} cache={args.expert_cache_gb} GB", flush=True)
        per_prompt = []
        for p in prompts:
            ids = encode_prompt(tok, p["content"], args.effort)
            t0 = time.time()
            g = generate_greedy(
                model, tok, ids, max_new, args.device, unpadded, capture_logits=(variant == "teacher" and args.kl)
            )
            g["seconds"] = round(time.time() - t0, 2)
            g["check_passed"] = check_output(p, g["text"])
            g["id"] = p["id"]
            g["category"] = p["category"]
            logits_list = g.pop("logits")
            per_prompt.append(g)
            if variant == "teacher" and args.kl:
                results.setdefault("_teacher_logits", {})[p["id"]] = logits_list
            print(
                f"[model] {variant} {p['id']}: prefill {g['prefill_s']}s decode {g['ms_per_token']}ms/tok "
                f"({g['tok_s']} tok/s) check={g['check_passed']} text={g['text']!r}"[:240],
                flush=True,
            )
        results[variant] = {
            "per_prompt": per_prompt,
            "provider": prov.stats(),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "mean_tok_s": round(float(np.mean([x["tok_s"] for x in per_prompt])), 3),
            "mean_ms_per_token": round(float(np.mean([x["ms_per_token"] for x in per_prompt])), 2),
            "mean_prefill_s": round(float(np.mean([x["prefill_s"] for x in per_prompt])), 2),
        }

    teacher_by_id = {x["id"]: x for x in results["teacher"]["per_prompt"]}
    comparisons = []
    for vq in results["vq4d"]["per_prompt"]:
        tr = teacher_by_id[vq["id"]]
        a, b = tr["ids"], vq["ids"]
        n = min(len(a), len(b))
        match = sum(1 for i in range(n) if a[i] == b[i])
        prefix = 0
        for i in range(n):
            if a[i] != b[i]:
                break
            prefix += 1
        comp = {
            "id": vq["id"],
            "category": vq["category"],
            "exact_token_match": a == b,
            "token_agreement": round(match / max(n, 1), 4),
            "common_prefix_tokens": prefix,
            "first_divergence": None if a == b else prefix,
            "teacher_check_passed": tr["check_passed"],
            "vq4d_check_passed": vq["check_passed"],
        }
        if args.kl and "_teacher_logits" in results and vq["id"] in results["_teacher_logits"]:
            prov = box["provider"]
            ids = encode_prompt(tok, next(p["content"] for p in prompts if p["id"] == vq["id"]), args.effort)
            tfm = teacher_forced_metrics(
                model, ids, tr["ids"], results["_teacher_logits"][vq["id"]], args.device, unpadded
            )
            comp["teacher_forced_vq4d"] = tfm
            comp["top1_match_vs_teacher"] = tfm["top1_agree"]
            comp["kl_div"] = tfm["kl_mean"]
        comparisons.append(comp)
        print(
            f"[compare] {vq['id']}: agreement={comp['token_agreement']} prefix={comp['common_prefix_tokens']} "
            f"check teacher/vq4d={tr['check_passed']}/{vq['check_passed']} "
            f"top1={comp.get('top1_match_vs_teacher')} kl={comp.get('kl_div')}",
            flush=True,
        )
    results.pop("_teacher_logits", None)
    agg = {
        "mean_token_agreement": round(float(np.mean([c["token_agreement"] for c in comparisons])), 4),
        "mean_top1_match_vs_teacher": round(
            float(np.mean([c["top1_match_vs_teacher"] for c in comparisons if "top1_match_vs_teacher" in c])), 4
        ) if any("top1_match_vs_teacher" in c for c in comparisons) else None,
        "mean_kl_div": round(
            float(np.mean([c["kl_div"] for c in comparisons if "kl_div" in c])), 5
        ) if any("kl_div" in c for c in comparisons) else None,
        "teacher_check_pass_rate": round(
            float(np.mean([c["teacher_check_passed"] is True for c in comparisons if c["teacher_check_passed"] is not None])), 4
        ) if any(c["teacher_check_passed"] is not None for c in comparisons) else None,
        "vq4d_check_pass_rate": round(
            float(np.mean([c["vq4d_check_passed"] is True for c in comparisons if c["vq4d_check_passed"] is not None])), 4
        ) if any(c["vq4d_check_passed"] is not None for c in comparisons) else None,
    }
    report["model"] = {
        "settings": {
            "prompt_set": prompt_set,
            "max_new_tokens": max_new,
            "effort": args.effort,
            "expert_cache_gb": args.expert_cache_gb,
            "variants": variants,
            "kl": args.kl,
        },
        "variants": results,
        "comparison": {"per_prompt": comparisons, "overall": agg},
    }
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report["model"]


def main():
    ap = argparse.ArgumentParser(description="Inkling-2-Mini VQ4D quality evaluation")
    ap.add_argument("--mode", choices=["weights", "model", "all"], default="weights")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--base-dir", default=str(SCRIPT_DIR.parent / "models" / "Inkling-2-Mini"))
    ap.add_argument("--vq4d-dir", default=str(SCRIPT_DIR.parent / "models" / "Inkling-2-Mini-VQ4D" / "vq4d"))
    ap.add_argument("--output", default=str(SCRIPT_DIR.parent / "models" / "Inkling-2-Mini-VQ4D" / "quality_report_full.json"))
    ap.add_argument("--layers", default="", help="weights mode layer subset, e.g. 0,5,23 or 0-23")
    ap.add_argument("--experts", default="", help="weights mode expert subset, e.g. 0,5 or 0-127")
    ap.add_argument("--prompt-set", choices=["pilot", "suite"], default="pilot")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--limit-prompts", type=int, default=0)
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--expert-cache-gb", type=float, default=3.0)
    ap.add_argument("--kl", dest="kl", action="store_true", default=True)
    ap.add_argument("--no-kl", dest="kl", action="store_false")
    args = ap.parse_args()
    if args.mode in ("model", "all") and not args.device.startswith("cuda"):
        ap.error("--mode model/all requires a CUDA device (streaming experts + HF model)")

    report = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": args.mode,
            "device": args.device,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "base_dir": str(Path(args.base_dir).resolve()),
            "vq4d_dir": str(Path(args.vq4d_dir).resolve()),
        }
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.mode in ("weights", "all"):
        layers = _parse_subset(args.layers, 24)
        experts = _parse_subset(args.experts, 128)
        evaluate_weights(args, report, layers, experts)
    if args.mode in ("model", "all"):
        evaluate_model(args, report, args.prompt_set)
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
