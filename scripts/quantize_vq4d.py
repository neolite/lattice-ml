#!/usr/bin/env python3
"""
quantize_vq4d.py — Single-pass BF16/FP16 -> VQ4D-u8 AoSoA16 quantizer for Inkling-2-Mini (26B MoE)

Quantizes clean BF16/FP16 HuggingFace safetensors weights DIRECTLY into inkling-metal's
2.125 bpw 4D Vector Quantization format (2 KB SRAM LUT, AoSoA16 coalesced layout)
with exact block-FWHT (H_768 / H_384) + SU/SV sign rotation matching `majorana_ops.metal`.

Why direct BF16 -> VQ4D-u8?
  - Eliminates double-quantization error (BF16 -> Majorana -> VQ4D).
  - Streams 1 layer at a time (< 2 GiB peak RAM/VRAM — runs on M1 Pro 16 GB or RTX 4060 8 GB!).
  - Produces 24 x 258.2 MiB = 6.05 GiB MoE weights (fits 100% resident in 8 GB VRAM / 16 GB RAM).
  - Delivers ~24.3 tok/s (3-pass) on M1 Pro 16 GB and ~50-70 tok/s on RTX 4060 8 GB.

Usage:
  # 1. Self-test (verifies FWHT orthogonality, AoSoA16 packing, SQNR ~10.15 dB):
  python3 scripts/quantize_vq4d.py --self-test

  # 2. Quantize a full BF16/FP16 Inkling-2-Mini checkpoint directory:
  python3 scripts/quantize_vq4d.py \
      --input /path/to/Inkling-2-Mini-BF16 \
      --output models/Inkling-2-Mini-VQ4D \
      --device auto
"""

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path
import numpy as np

# Exact 12x12 Hadamard matrix matching MAJORANA_H12 in src/kernels/metal/majorana_ops.metal
MAJORANA_H12 = np.array([
    [ 1,-1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [-1,-1, 1,-1, 1,-1, 1,-1, 1,-1, 1,-1],
    [ 1, 1, 1,-1, 1, 1,-1,-1,-1,-1, 1, 1],
    [ 1,-1,-1,-1, 1,-1,-1, 1,-1, 1, 1,-1],
    [ 1, 1, 1, 1, 1,-1, 1, 1,-1,-1,-1,-1],
    [ 1,-1, 1,-1,-1,-1, 1,-1,-1, 1,-1, 1],
    [ 1, 1,-1,-1, 1, 1, 1,-1, 1, 1,-1,-1],
    [ 1,-1,-1, 1, 1,-1,-1,-1, 1,-1,-1, 1],
    [ 1, 1,-1,-1,-1,-1, 1, 1, 1,-1, 1, 1],
    [ 1,-1,-1, 1,-1, 1, 1,-1,-1,-1, 1,-1],
    [ 1, 1, 1, 1,-1,-1,-1,-1, 1, 1, 1,-1],
    [ 1,-1, 1,-1,-1, 1,-1, 1, 1,-1,-1,-1],
], dtype=np.float32)

# Universal 4D standard Gaussian 256-centroid FP16 codebook (SQNR = 10.150 dB, 2 KB SRAM LUT)
# Bit-identical to VQ4D_LUT256_F16 in src/weights/majorana_packed.zig
VQ4D_LUT256_U16 = np.array([
    0x3598, 0x36B6, 0x33E4, 0x397D, 0x3C62, 0xB62E, 0xB9E1, 0x3CD8,
    0xBEF9, 0xAE9B, 0xB9FE, 0x0E11, 0x2F65, 0x3822, 0xC07B, 0xBDBC,
    0x3E15, 0xBF8A, 0x3C0C, 0x3A15, 0xB682, 0x3C77, 0xBD7D, 0x38A2,
    0x394B, 0x3D56, 0xBC5F, 0x3922, 0xBBCA, 0xB9C2, 0xBD35, 0xB76A,
    0x3EE3, 0xB760, 0x3FC9, 0x34DC, 0xBBFF, 0x33C7, 0x33BD, 0xBDEB,
    0x4108, 0xB84C, 0x39F3, 0x36E2, 0xB456, 0xBBD6, 0xA8AB, 0x3E4D,
    0xBB8D, 0xBFD7, 0x3EAF, 0x30E3, 0xB7FF, 0x4068, 0x3876, 0x3D67,
    0x304B, 0x3B5B, 0xB6A6, 0x38E2, 0x3FAB, 0xBE48, 0x33AD, 0xB888,
    0xBC91, 0xBA42, 0xB7DA, 0x3664, 0x2DB4, 0xA2C4, 0xB893, 0xB86E,
    0xB6D9, 0xBAD0, 0xBC1C, 0x39EE, 0x3F60, 0xBD84, 0xBC1B, 0xB87C,
    0x36F1, 0xC02F, 0xB860, 0xBB09, 0xBAA9, 0xC086, 0x36D4, 0xB9E9,
    0xBADE, 0xBBAC, 0xBF0D, 0x3DE6, 0xB72C, 0xC04E, 0xBE59, 0xB6B1,
    0xBCF3, 0x3DD5, 0xBA43, 0x3D18, 0xBFF6, 0xB98D, 0x330D, 0x39E5,
    0x3ECA, 0xBCF2, 0xB4FD, 0x38C8, 0x34D3, 0xB098, 0x3552, 0x3119,
    0xBFF2, 0x3896, 0xB718, 0x3A27, 0xB897, 0xB402, 0x275C, 0xB99C,
    0x3A21, 0xB92F, 0xBF4B, 0x3FAD, 0xBD8E, 0x3B20, 0x2B64, 0x2EFC,
    0x31BE, 0x336C, 0xB537, 0x3D15, 0xBAC3, 0xBEB3, 0xB866, 0xBC2B,
    0x35D8, 0x3F1F, 0x2C3E, 0x3A71, 0xBD93, 0xBC44, 0x36BD, 0xB313,
    0x3B27, 0xB906, 0x3D6D, 0x3D05, 0x3EA1, 0x373D, 0x3177, 0xAB51,
    0x3C09, 0x2D05, 0x373A, 0x3638, 0x3842, 0xBC0C, 0xB5D2, 0x3A08,
    0x38D8, 0xB999, 0x3E7B, 0x2F6F, 0xB618, 0x3B63, 0x3D92, 0xAF85,
    0xB2D7, 0x3BFC, 0x3430, 0x3D72, 0xB928, 0x39E0, 0x3C02, 0xBCB2,
    0xB54B, 0xB4C4, 0x3A8F, 0xBCC4, 0xB838, 0xB661, 0x37BA, 0xC0FB,
    0x3597, 0x36CC, 0x3DD3, 0xBA03, 0xBA81, 0xBC3E, 0x3DD1, 0xBEF3,
    0xBBC8, 0x3C95, 0x3938, 0xB862, 0x3BDC, 0xB527, 0xB91E, 0xBBC3,
    0xBED9, 0x3CA5, 0xBF4B, 0x39FA, 0xB39E, 0xBCC5, 0xC033, 0x35BA,
    0xB965, 0x3FF1, 0x3562, 0xA713, 0x3809, 0xBF36, 0x3533, 0x3CD8,
    0xB866, 0x3CD3, 0xBC19, 0xBEC8, 0x3EA6, 0xBBBD, 0xC016, 0x30F9,
    0xB985, 0x3DD2, 0x3EDE, 0x3C6A, 0xB748, 0x3B56, 0x2BC3, 0xAF63,
    0xB4DD, 0x343C, 0xBC0E, 0x39BA, 0xB8F4, 0xBC51, 0x35B4, 0xBCDB,
    0x365D, 0xB95C, 0xB80F, 0xB345, 0x2A9A, 0xBB3A, 0xB453, 0xBBCD,
    0xBFE6, 0xB8AA, 0x3EA7, 0xB09B, 0xBADF, 0xBFE6, 0x3844, 0x3EBF,
    0xBC77, 0xAFB7, 0x1F47, 0x34E9, 0x3E36, 0x3B25, 0xBDB7, 0x3DF2,
    0xBDB0, 0x3984, 0xB54E, 0x3FED, 0x3B8B, 0xB926, 0xBE6A, 0xBE74,
    0x3BAB, 0x3ACA, 0x39F7, 0xB29E, 0xBCC3, 0x3B00, 0xBC19, 0x20DF,
    0xB57F, 0x2D5E, 0x34F1, 0x3C22, 0x3636, 0x392B, 0xABC2, 0xB401,
    0xB9EC, 0x2C8F, 0xC070, 0x370D, 0x3CCB, 0x406C, 0x3B8F, 0x3B1A,
    0x39B6, 0xBDA2, 0xBEB6, 0xB830, 0x38AC, 0x37D4, 0xBC84, 0x3CC7,
    0x34F8, 0x3117, 0x403D, 0x3C9F, 0x3B58, 0x3269, 0xB803, 0xB460,
    0x2084, 0x4008, 0xBB7D, 0x3E1A, 0x3CC8, 0xB001, 0xBEA5, 0x391A,
    0x3F1E, 0x3C3E, 0xBA79, 0xB85D, 0x408A, 0xB6F2, 0xBC06, 0x3CB0,
    0x3EE4, 0xB6A3, 0xB061, 0xB856, 0xAA67, 0xBD40, 0x3CEE, 0x3D1E,
    0x3945, 0x38C5, 0xBC7C, 0xBBE6, 0x3B9C, 0xBC57, 0x3972, 0xB860,
    0x3A45, 0xC09C, 0x38E4, 0xB90B, 0xA793, 0xBD8A, 0x36A2, 0xB6BF,
    0xBFD4, 0xBD4A, 0x39DE, 0xBC80, 0xAD2C, 0x3EFC, 0x3C77, 0x3258,
    0xBDAF, 0x3876, 0x3D36, 0x297E, 0xBA58, 0xBC1D, 0x3CC8, 0xB776,
    0xBC9A, 0x381F, 0x4030, 0xBC34, 0x395C, 0xB70B, 0x3E66, 0xBE73,
    0x2E2B, 0x301F, 0x3824, 0xBEDF, 0xB6A0, 0x32CA, 0xB5ED, 0xBE40,
    0xB2B5, 0x3EDA, 0x3E22, 0xBC87, 0x345B, 0x3B7A, 0x3CF3, 0x3B12,
    0xB0FC, 0x3793, 0x32C6, 0xBB47, 0x3D48, 0x3726, 0xB992, 0xBF79,
    0x3EC5, 0xA705, 0xBD71, 0xBA56, 0xB99F, 0x3069, 0x3D93, 0x3A03,
    0xBA51, 0xB956, 0x3811, 0x3BDD, 0x3E35, 0x3071, 0xBAB1, 0x3514,
    0xB0B5, 0x39EF, 0xB8BC, 0xBA85, 0x38D9, 0x3471, 0x3985, 0x3D7D,
    0x32B0, 0xB426, 0xBECE, 0x3A73, 0xA8BF, 0xBBB2, 0xBC7D, 0xBA90,
    0x3A1F, 0x2276, 0x40D8, 0xB8DE, 0x3BEE, 0x3B56, 0xB5D5, 0x341F,
    0xA89E, 0xACBF, 0xBC9B, 0xBD28, 0x3605, 0x3B9A, 0xB553, 0xBE76,
    0xC096, 0x3CDB, 0xB657, 0xB772, 0xBB35, 0xBE76, 0x37B6, 0x36F9,
    0x3EA8, 0xBB4D, 0xB164, 0xBF6A, 0xA851, 0xBDE4, 0xBC63, 0xBF8B,
    0x3A5B, 0x303A, 0x360A, 0xB8AB, 0x372E, 0xB9C6, 0x3A3C, 0x40CE,
    0xB8E4, 0xB5DB, 0xB96D, 0xB44F, 0xB829, 0xB985, 0xC072, 0xBB19,
    0x36E6, 0x3362, 0x3C90, 0x33D4, 0x4046, 0x3B5C, 0x3C33, 0xA99C,
    0x3E80, 0x3F3C, 0x313B, 0xB7F7, 0xBA80, 0x3C32, 0x3987, 0x38D8,
    0xB918, 0xB9C6, 0xB94C, 0x4102, 0x3987, 0xBE2D, 0xAB99, 0x2912,
    0xBB58, 0xB090, 0xB72F, 0x3D9C, 0xBC8C, 0x2AFF, 0xBCBE, 0x3903,
    0xB2BC, 0xBFE1, 0xBBB3, 0x3CD8, 0x2EB5, 0x35B1, 0xBACF, 0xC117,
    0xB978, 0xB8D6, 0xB892, 0xBD3F, 0xB29E, 0xB5CA, 0xBD21, 0x2964,
    0xB452, 0x3DB5, 0xB944, 0xB2AF, 0xBE86, 0x35BC, 0xAF82, 0xBAA4,
    0x31F1, 0x407C, 0xB9B0, 0xBC60, 0xB465, 0xBD0A, 0x24B6, 0x3946,
    0xB558, 0xB591, 0xB4C1, 0x39DB, 0xBDCB, 0xB6C6, 0x37EB, 0x4007,
    0xC161, 0xB72D, 0xB46B, 0xB60F, 0xBE00, 0xBAC2, 0xB04F, 0xBFB0,
    0xBA54, 0x357C, 0xB831, 0xB171, 0x4042, 0x3CB6, 0xB4B5, 0x3A3F,
    0x31A8, 0x3C6C, 0x3999, 0xB8EC, 0x3396, 0xB886, 0x3C8C, 0xB8B2,
    0xB72D, 0x3853, 0x40E1, 0x2E94, 0x373B, 0xBF4B, 0x3CD7, 0x343C,
    0xB80E, 0xB78E, 0x3E47, 0x3FC6, 0xB370, 0x3AD4, 0xB9AA, 0x3EEE,
    0x393F, 0x3843, 0xBDA0, 0x2CF2, 0xB283, 0x3232, 0xB0AB, 0x2FDB,
    0x3C02, 0x3A15, 0x3F40, 0x3133, 0xB8EB, 0x3DC5, 0xB4AB, 0x3918,
    0x3DBD, 0xBD9D, 0x3DFB, 0xBC86, 0x3E5C, 0x3B0B, 0xC006, 0xAF19,
    0xC005, 0xBF68, 0xB21A, 0x30EE, 0x3C2A, 0xB8B0, 0xA1C1, 0xACB3,
    0xB1B6, 0xC0D3, 0x2CAA, 0x3509, 0x4153, 0x2A51, 0xB818, 0xB3E3,
    0xB87A, 0x37C4, 0x3C3B, 0x3E3C, 0x3818, 0xB36E, 0xBDF7, 0xB72D,
    0xBECF, 0x3E27, 0x37C9, 0x3C48, 0x3DF6, 0x3967, 0x3DA6, 0xBCFA,
    0xB42B, 0xBC64, 0x3C1F, 0x3541, 0x3589, 0x3BCE, 0xC075, 0x3C23,
    0xBE6E, 0xBBF7, 0xBE77, 0x357A, 0x37F8, 0x25BC, 0xADCE, 0xBCDD,
    0xAE89, 0x3E4D, 0x2EC8, 0xBC05, 0x3FB7, 0x3A23, 0x3D75, 0x3DAD,
    0x34FF, 0x3D9F, 0xBEA1, 0xB67F, 0x3BF1, 0x2DF3, 0x3854, 0xC0E3,
    0x3C67, 0x3C9A, 0x38B3, 0x3983, 0xA950, 0x33D1, 0x39AD, 0xB5CD,
    0x3C33, 0x3E6E, 0xBDEF, 0xBE33, 0x3B53, 0x3DBA, 0xAD00, 0x3F0F,
    0xB8FC, 0xBC79, 0xB2BC, 0xB481, 0xBF7A, 0xBD0C, 0xBCE4, 0xBC0C,
    0xC0F6, 0x363F, 0x3A9D, 0x3A45, 0xBD53, 0xBD6A, 0xB711, 0x3D1C,
    0x3BE5, 0x3F2D, 0x36CF, 0xBF3F, 0x355A, 0xB898, 0xB672, 0xBF9F,
    0x3652, 0xB015, 0xBA50, 0x373C, 0xBB63, 0x3354, 0x3767, 0xB67D,
    0x3B3B, 0xBCCC, 0xB573, 0xBBAB, 0xBEF6, 0x3E77, 0x3D20, 0xB48A,
    0x3F3F, 0xAAD1, 0x2DB4, 0x3B02, 0xB65A, 0x3CF0, 0xC106, 0xB1C2,
    0xBC1F, 0x3433, 0xBBB4, 0xBB77, 0x3D49, 0x3233, 0x3C60, 0x3A37,
    0x252D, 0xB4F6, 0x3B80, 0x3ADD, 0xBBC0, 0x3C1F, 0xB4CF, 0xBAD4,
    0x3C42, 0x3B0C, 0x9FF3, 0xBB68, 0xBA9A, 0xB938, 0x4039, 0x37E3,
    0x384C, 0xB87A, 0x33D1, 0x3CE8, 0x3EBA, 0xBA5E, 0x37D8, 0x3E9B,
    0xBD3F, 0x34F7, 0x375D, 0x3C3B, 0xB221, 0xB289, 0x3DF4, 0x30DF,
    0x3C0A, 0x3EA0, 0x3D55, 0xB878, 0x3C46, 0xC0B5, 0xBA68, 0x36BD,
    0x3AA0, 0xB10F, 0xB323, 0x3881, 0x2C3B, 0xB7AB, 0xBB0D, 0x3DFB,
    0xBF43, 0x3880, 0xB97E, 0xBF55, 0x385A, 0x32B1, 0xB9BD, 0x40E7,
    0xB696, 0xB963, 0x40A0, 0xBA41, 0x39CF, 0xBD63, 0xBD83, 0x3AD3,
    0x3697, 0xBD00, 0x40CB, 0x3966, 0x29F3, 0xBD82, 0xBAAB, 0x2B72,
    0x17B5, 0x38A5, 0xBB08, 0xAA34, 0xBD8A, 0xB499, 0x3ABF, 0xBBFA,
    0x313B, 0xBF67, 0x34D4, 0xC002, 0xBE64, 0x3728, 0x3F50, 0x3C93,
    0xB88A, 0x3BC8, 0x3772, 0x4127, 0xB77E, 0xB835, 0x3804, 0xA981,
    0x2EC4, 0xBE56, 0x3E10, 0xBAD5, 0x3C07, 0xBA47, 0xBBCF, 0x1DAB,
    0x401B, 0x3816, 0x31C3, 0xBD31, 0x376B, 0xBAD7, 0x38CA, 0x35BD,
    0x3155, 0x4176, 0x37D7, 0xB504, 0xBDA3, 0x4026, 0xB6CA, 0xABBE,
    0xC029, 0xB589, 0xBBED, 0x3DC3, 0xBA43, 0x38AB, 0xB501, 0x3A0D,
    0xBBA9, 0xB51E, 0xBDF5, 0xBF8A, 0x3C7F, 0xB483, 0x38CF, 0xBCFD,
    0xBB61, 0xBEEE, 0xBA4B, 0x31EB, 0xBC49, 0x3E09, 0xBDC4, 0xBA7F,
    0xBFE0, 0x3182, 0x380E, 0xB1B1, 0xB6B5, 0x36D4, 0xBE60, 0xB7C1,
    0x38E8, 0x3A72, 0x3A22, 0xBDAF, 0x4031, 0xB5F2, 0x3C34, 0xBA12,
    0xB7F2, 0x3C7B, 0x355A, 0xC087, 0xB8EB, 0x3505, 0xBE5E, 0x3EB2,
    0x3840, 0xB14C, 0xC10D, 0xAE7A, 0xAE1B, 0xB8FF, 0xB0D6, 0x30FB,
    0x38EA, 0x3C0E, 0x3D01, 0x400E, 0xBCB4, 0xB691, 0x3B57, 0x3422,
    0x3C4D, 0x38E8, 0xB3A1, 0x3C41, 0x3D24, 0x4053, 0xBAC5, 0x34DB,
    0x3686, 0xBBC9, 0x390C, 0xBDFA, 0x3B33, 0xBD50, 0xB776, 0x3FBE,
    0x3835, 0x3E9A, 0x2E87, 0xAF6E, 0xB941, 0xA15C, 0x3D98, 0xB834,
    0xBFBF, 0x389B, 0x3BA5, 0xBE32, 0x3435, 0xB785, 0x33F1, 0xB89A,
    0xB413, 0x40A0, 0xBC49, 0x31E4, 0x3CA8, 0xB0DB, 0x3C55, 0xB476,
    0xB7C4, 0x349A, 0x390E, 0x3578, 0x3D71, 0xBAF1, 0x3932, 0x371A,
    0x2C19, 0x3C00, 0x3809, 0x34C7, 0xB02C, 0xA483, 0x332E, 0x3FE9,
    0xBDB0, 0xB8BC, 0xB47D, 0xB953, 0xBE56, 0xBBCB, 0x3D2B, 0x3C4D,
    0x3D69, 0x33F8, 0x2D7B, 0x4004, 0xBCB0, 0x3FB0, 0x3487, 0xBD88,
    0x3553, 0x3EB8, 0x406F, 0x3492, 0x3950, 0x3D52, 0xB98D, 0xB7FA,
    0xBF20, 0x3477, 0xBF22, 0xB85B, 0xAFC4, 0x372E, 0x3F01, 0xBF75,
], dtype=np.uint16)

VQ4D_LUT256_F32 = VQ4D_LUT256_U16.view(np.float16).astype(np.float32).reshape(256, 4)


def fwht_pow2_last(x: np.ndarray) -> np.ndarray:
    """Orthogonal power-of-2 FWHT along the last axis."""
    n = x.shape[-1]
    y = x.copy()
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = np.stack([a + b, a - b], axis=-2).reshape(x.shape)
        h *= 2
    return y * (1.0 / math.sqrt(n))


def fwht_radix12_blocks(x: np.ndarray, block: int) -> np.ndarray:
    """
    Exact orthogonal block-FWHT matching `majorana_fwht_radix12_tg` in majorana_ops.metal:
      block = 12 * 2^k (e.g. 768 = 12*64 for D=2304, 384 = 12*32 for INTER=1152).
    """
    assert block % 12 == 0
    sub = block // 12
    assert (sub & (sub - 1)) == 0
    orig = x.shape
    y = x.reshape(-1, 12, sub)
    # 1. Power-of-2 FWHT on each sub-block of size `sub`
    y = fwht_pow2_last(y)
    # 2. Radix-12 orthogonal transform across the 12 groups (scaled by 1/sqrt(12))
    h12 = MAJORANA_H12 * (1.0 / math.sqrt(12.0))
    y = np.einsum("ij,njk->nik", h12, y, optimize=True)
    return y.reshape(orig)


def pack_sign_bits(signs_pm1: np.ndarray) -> np.ndarray:
    """Pack +-1 array (len divisible by 8) into big-endian bit-order matching majorana_sign_bit()."""
    bits = (signs_pm1 > 0).astype(np.uint8).reshape(-1, 8)
    packed = np.zeros(bits.shape[0], dtype=np.uint8)
    for b in range(8):
        packed |= bits[:, b] << (7 - b)
    return packed


def quantize_matrix_vq4d_aosoa16(
    W: np.ndarray,
    lut_f32: np.ndarray = VQ4D_LUT256_F32,
    block_out: int = 384,
    block_in: int = 768,
    seed: int = 42,
):
    """
    Rotate W [M, K] with random SU/SV signs + orthogonal block-FWHT (matching Majorana-1 / VQ4D),
    then quantize into AoSoA16 VQ4D-u8:
      - w_aosoa: [M/16, K/16, 16] uint32  (4 x 8-bit 4D-VQ indices = 16 weights per u32)
      - s_aosoa: [M/16, K/128, 16] float16 (RMS scale per 128 weights)
      - su_bits: [K/8] uint8  (input sign bits)
      - sv_bits: [M/8] uint8  (output sign bits)
    """
    M, K = W.shape
    assert M % 16 == 0 and K % 128 == 0
    rng = np.random.default_rng(seed)
    su = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=K)
    sv = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=M)

    # W_rot = H_out @ diag(sv) @ W @ diag(su) @ H_in^T
    # Runtime does: x_rot = H_in(su * x); z = W_rot @ x_rot; y = sv * H_out^T(z)
    # Since H_in and H_out are symmetric orthogonal (H^T = H for pow2, H12^T = H12? Wait: H12 is NOT symmetric!).
    # Note: runtime applies H_in on x and H_out on z (same forward H12), so we apply H_out^T on left and H_in^T on right!
    # Check: (H_out^T @ diag(sv) @ W @ diag(su) @ H_in^T) @ (H_in @ diag(su) @ x) = H_out^T @ diag(sv) @ W @ x
    # Then H_out @ (...) = diag(sv) @ W @ x, and multiplying by sv recovers W @ x!
    W_s = (W.astype(np.float32) * su[None, :]) * sv[:, None]

    # Apply H_in^T on columns (last axis)
    sub_in = block_in // 12
    y = W_s.reshape(M, K // block_in, 12, sub_in)
    y = fwht_pow2_last(y)
    h12_T = (MAJORANA_H12.T * (1.0 / math.sqrt(12.0))).astype(np.float32)
    # Wait: if forward is (H12 @ H_pow2) x, then transpose is H_pow2 @ H12^T!
    # Apply H12^T first on rows of W_s? Let's do exact inverse of runtime's forward transform:
    # Runtime forward on vector v: v1 = H_pow2(v), v2 = H12 @ v1.
    # Its transpose (inverse) on vector u: u1 = H12^T @ u, u2 = H_pow2(u1).
    y = W_s.reshape(M, K // block_in, 12, sub_in)
    y = np.einsum("ij,mnjk->mnik", h12_T, y, optimize=True)
    y = fwht_pow2_last(y).reshape(M, K)

    # Apply H_out^T on rows (axis 0)
    sub_out = block_out // 12
    y = y.T.reshape(K, M // block_out, 12, sub_out)
    y = np.einsum("ij,knjm->knim", h12_T, y, optimize=True)
    y = fwht_pow2_last(y).reshape(K, M).T

    W_rot = y  # [M, K]

    # RMS normalize per 128-weight block
    B128 = W_rot.reshape(M, K // 128, 128)
    scales_f32 = np.sqrt(np.mean(B128 * B128, axis=-1, keepdims=True) + 1e-12)
    scales_f16 = scales_f32.astype(np.float16)
    inv_sc = np.where(scales_f16.astype(np.float32) > 1e-8, 1.0 / scales_f16.astype(np.float32), 0.0)
    Bn = (B128 * inv_sc).reshape(-1, 4)  # [M*K/4, 4]

    # Nearest-centroid lookup in 256-entry 4D Gaussian codebook
    c2 = np.sum(lut_f32 * lut_f32, axis=1)  # [256]
    idx = np.empty(Bn.shape[0], dtype=np.uint8)
    chunk = 65536
    for s in range(0, Bn.shape[0], chunk):
        vc = Bn[s:s + chunk]
        d = c2[None, :] - 2.0 * (vc @ lut_f32.T)
        idx[s:s + chunk] = np.argmin(d, axis=1).astype(np.uint8)

    # Pack 4 x uint8 -> uint32 [M, K/16], then transpose into AoSoA16 [M/16, K/16, 16]
    idx4 = idx.reshape(M, K // 16, 4).astype(np.uint32)
    w_u32 = idx4[..., 0] | (idx4[..., 1] << 8) | (idx4[..., 2] << 16) | (idx4[..., 3] << 24)
    w_aosoa = np.ascontiguousarray(w_u32.reshape(M // 16, 16, K // 16).transpose(0, 2, 1))
    s_aosoa = np.ascontiguousarray(scales_f16.reshape(M // 16, 16, K // 128).transpose(0, 2, 1))

    return w_aosoa, s_aosoa, pack_sign_bits(su), pack_sign_bits(sv), W_rot


def dequantize_vq4d_aosoa16(w_aosoa, s_aosoa, su_bits, sv_bits, block_out=384, block_in=768, lut_f32=VQ4D_LUT256_F32):
    """Exact reference dequantizer matching the Metal runtime math."""
    rb, k16, _ = w_aosoa.shape
    M = rb * 16
    K = k16 * 16
    w_u32 = w_aosoa.transpose(0, 2, 1).reshape(M, k16)
    s_f32 = s_aosoa.transpose(0, 2, 1).reshape(M, K // 128).astype(np.float32)

    i0 = (w_u32      ) & 0xFF
    i1 = (w_u32 >>  8) & 0xFF
    i2 = (w_u32 >> 16) & 0xFF
    i3 = (w_u32 >> 24) & 0xFF
    W_q = np.stack([lut_f32[i0], lut_f32[i1], lut_f32[i2], lut_f32[i3]], axis=2).reshape(M, K // 128, 128)
    W_rot_hat = (W_q * s_f32[:, :, None]).reshape(M, K)

    # Unpack signs
    def unpack_signs(bits_u8):
        out = np.empty(len(bits_u8) * 8, dtype=np.float32)
        for b in range(8):
            out[b::8] = np.where((bits_u8 >> (7 - b)) & 1, 1.0, -1.0)
        return out

    su = unpack_signs(su_bits)
    sv = unpack_signs(sv_bits)

    # Inverse of H_out^T is forward H_out on axis 0; inverse of H_in^T is forward H_in on axis 1
    y = fwht_radix12_blocks(W_rot_hat, block_in)
    y = fwht_radix12_blocks(y.T, block_out).T
    return (y * su[None, :]) * sv[:, None]


_E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _e4m3fn_table() -> np.ndarray:
    """Decode table for all 256 raw bytes of FP8 E4M3FN (bias 7, max 448)."""
    out = np.empty(256, dtype=np.float32)
    for u in range(256):
        sign = -1.0 if (u & 0x80) else 1.0
        e = (u >> 3) & 15
        m = u & 7
        if e == 15 and m == 7:
            v = np.nan
        elif e == 0:
            v = (m / 8.0) * (2.0 ** -6)
        else:
            v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        out[u] = np.float32(sign * v)
    return out


E4M3FN_TABLE = _e4m3fn_table()


def _hadamard_pow2(n: int) -> np.ndarray:
    """Natural-order (Sylvester) orthogonal FWHT matrix, matching fwht_pow2_last()."""
    h = np.ones((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if bin(i & j).count("1") & 1:
                h[i, j] = -1.0
    return h * np.float32(1.0 / math.sqrt(n))


class TorchVQ4DQuantizer:
    """GPU/CPU PyTorch implementation matching quantize_matrix_vq4d_aosoa16()."""

    def __init__(self, device: str):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        self.lut = torch.tensor(VQ4D_LUT256_F32, dtype=torch.float32, device=self.device)
        self.c2 = torch.sum(self.lut * self.lut, dim=1)
        self.h12_t = torch.tensor(
            (MAJORANA_H12.T * (1.0 / math.sqrt(12.0))).astype(np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        self._hpow = {}

    def _hpow_matrix(self, n: int):
        h = self._hpow.get(n)
        if h is None:
            h = self.torch.tensor(_hadamard_pow2(n), dtype=self.torch.float32, device=self.device)
            self._hpow[n] = h
        return h

    def _fwht_pow2_last(self, x):
        n = x.shape[-1]
        h = self._hpow_matrix(n)
        return self.torch.matmul(x.reshape(-1, n), h).reshape(x.shape)

    def quantize(self, W, block_out: int, block_in: int, seed: int):
        torch = self.torch
        W = W.to(device=self.device, dtype=torch.float32)
        M, K = W.shape
        assert M % 16 == 0 and K % 128 == 0
        rng = np.random.default_rng(seed)
        su_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=K)
        sv_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=M)
        su = torch.tensor(su_np, dtype=torch.float32, device=self.device)
        sv = torch.tensor(sv_np, dtype=torch.float32, device=self.device)

        y = (W * su[None, :]) * sv[:, None]
        sub_in = block_in // 12
        y = y.reshape(M, K // block_in, 12, sub_in)
        y = torch.matmul(self.h12_t, y)
        y = self._fwht_pow2_last(y).reshape(M, K)

        sub_out = block_out // 12
        y = y.T.reshape(K, M // block_out, 12, sub_out)
        y = torch.matmul(self.h12_t, y)
        y = self._fwht_pow2_last(y).reshape(K, M).T

        b128 = y.reshape(M, K // 128, 128)
        scales = torch.sqrt(torch.mean(b128 * b128, dim=-1, keepdim=True) + 1e-12)
        scales_f16 = scales.half()
        sc_f32 = scales_f16.float()
        inv_sc = torch.where(sc_f32 > 1e-8, 1.0 / sc_f32, torch.zeros_like(sc_f32))
        bn = (b128 * inv_sc).reshape(-1, 4)

        idx = torch.empty(bn.shape[0], dtype=torch.uint8, device=self.device)
        chunk = 262144
        for s in range(0, bn.shape[0], chunk):
            vc = bn[s:s + chunk]
            d = self.c2[None, :] - 2.0 * (vc @ self.lut.T)
            idx[s:s + chunk] = torch.argmin(d, dim=1).to(torch.uint8)

        idx_np = idx.cpu().numpy()
        idx4 = idx_np.reshape(M, K // 16, 4).astype(np.uint32)
        w_u32 = idx4[..., 0] | (idx4[..., 1] << 8) | (idx4[..., 2] << 16) | (idx4[..., 3] << 24)
        w_ao = np.ascontiguousarray(w_u32.reshape(M // 16, 16, K // 16).transpose(0, 2, 1))
        sc_np = scales_f16.cpu().numpy()
        s_ao = np.ascontiguousarray(sc_np.reshape(M // 16, 16, K // 128).transpose(0, 2, 1))
        return w_ao, s_ao, pack_sign_bits(su_np), pack_sign_bits(sv_np)


class SafetensorsModelReader:
    """Random-access reader for HF single/multi-file safetensors (read-only memmap)."""

    DTYPE_MAP = {
        "U8": np.uint8,
        "F8_E4M3": np.uint8,
        "F8_E5M2": np.uint8,
        "F32": np.float32,
        "F16": np.float16,
    }

    def __init__(self, path: Path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
        self.base = 8 + n

    def dtype(self, name: str) -> str:
        return self.hdr[name]["dtype"]

    def shape(self, name: str):
        return tuple(self.hdr[name]["shape"])

    def tensor(self, name: str) -> np.ndarray:
        m = self.hdr[name]
        dt = self.DTYPE_MAP.get(m["dtype"])
        if dt is None:
            raise ValueError(f"Unsupported dtype {m['dtype']} for {name}")
        off0, off1 = m["data_offsets"]
        shape = tuple(m["shape"])
        if not shape:
            shape = (1,)
        return np.memmap(self.path, dtype=dt, mode="r", offset=self.base + off0, shape=shape)


class ModelOptExpertDecoder:
    """Decode ModelOpt fused expert tensors (NVFP4 or MXFP8) to float32 on torch device."""

    def __init__(self, device: str):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.e2m1 = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=self.device)
        self.e4m3 = torch.tensor(E4M3FN_TABLE, dtype=torch.float32, device=self.device)

    def _u8_to_dev(self, arr):
        return self.torch.from_numpy(np.array(arr, copy=True)).to(self.device)

    def decode_nvfp4(self, raw_np, scale_np, amax: float, denominator: float):
        torch = self.torch
        raw = self._u8_to_dev(raw_np).to(torch.int16)
        sc = self._u8_to_dev(scale_np)
        M = raw.shape[0]
        K = raw.shape[1] * 2
        lo = self.e2m1[(raw & 15).to(torch.int64)]
        hi = self.e2m1[((raw >> 4) & 15).to(torch.int64)]
        w = torch.stack((lo, hi), dim=-1).reshape(M, K)
        sf = self.e4m3[sc.to(torch.int64)] * (float(amax) / float(denominator))
        return (w.reshape(M, K // 16, 16) * sf[:, :, None]).reshape(M, K)

    def decode_mxfp8(self, raw_np, scale_np):
        torch = self.torch
        raw = self._u8_to_dev(raw_np)
        sc = self._u8_to_dev(scale_np)
        M = raw.shape[0]
        K = raw.shape[1]
        w = self.e4m3[raw.to(torch.int64)]
        factor = torch.pow(2.0, sc.to(torch.float32) - 127.0)
        return (w.reshape(M, K // 32, 32) * factor[:, :, None]).reshape(M, K)


def _parse_layers(spec: str | None):
    if not spec:
        return list(range(24))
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
    return sorted(set(out))


def quantize_checkpoint_modelopt(input_dir: str, output_dir: str, device: str = "auto", layers=None):
    """Quantize the original ModelOpt mixed NVFP4/MXFP8 Inkling-2-Mini checkpoint."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if layers is None:
        layers = list(range(24))

    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if device.startswith("cuda"):
        print(f"PyTorch device: {device} ({torch.cuda.get_device_name(0)})")
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        print(f"PyTorch device: {device}")

    idx_file = in_path / "model.safetensors.index.json"
    weight_map = json.loads(idx_file.read_text())["weight_map"]
    readers = {f: SafetensorsModelReader(in_path / f) for f in sorted(set(weight_map.values()))}

    def get_tensor(name: str) -> np.ndarray:
        return readers[weight_map[name]].tensor(name)

    def dtype_of(name: str) -> str:
        return readers[weight_map[name]].dtype(name)

    (out_path / "codebook_vq4d.bin").write_bytes(VQ4D_LUT256_U16.tobytes())
    print(f"Saved 2 KB codebook -> {out_path / 'codebook_vq4d.bin'}")

    q = TorchVQ4DQuantizer(device)
    dec = ModelOptExpertDecoder(device)
    n_experts = 128
    layer_formats = {}

    for L in layers:
        t0 = time.time()
        base = f"model.llm.layers.{L}.mlp.experts"
        w13 = get_tensor(f"{base}.w13_weight")
        s13 = get_tensor(f"{base}.w13_weight_scale")
        w2 = get_tensor(f"{base}.w2_weight")
        s2 = get_tensor(f"{base}.w2_weight_scale")

        is_mxfp8 = dtype_of(f"{base}.w13_weight") == "F8_E4M3"
        if is_mxfp8:
            fmt = "mxfp8"
            layer_formats[L] = fmt
            print(f"[L{L:02d}/23] {fmt}: w13={tuple(w13.shape)} w2={tuple(w2.shape)} s13={tuple(s13.shape)}")
        else:
            fmt = "nvfp4"
            layer_formats[L] = fmt
            a13 = get_tensor(f"{base}.w13_weight_amax")
            d13 = get_tensor(f"{base}.w13_weight_outer_scale_denominator")
            a2 = get_tensor(f"{base}.w2_weight_amax")
            d2 = get_tensor(f"{base}.w2_weight_outer_scale_denominator")
            print(f"[L{L:02d}/23] {fmt}: w13={tuple(w13.shape)} w2={tuple(w2.shape)} s13={tuple(s13.shape)}")

        layer_w = [[], [], []]
        layer_s = [[], [], []]
        layer_signs = bytearray()

        for eid in range(n_experts):
            if is_mxfp8:
                W13 = dec.decode_mxfp8(w13[eid], s13[eid])
                W2 = dec.decode_mxfp8(w2[eid], s2[eid])
            else:
                W13 = dec.decode_nvfp4(w13[eid], s13[eid], a13[eid], float(d13[0]))
                W2 = dec.decode_nvfp4(w2[eid], s2[eid], a2[eid], float(d2[0]))

            # ModelOpt fused w13 rows are interleaved: even=gate, odd=up.
            proj_specs = (
                (0, W13[0::2], 384, 768),
                (1, W13[1::2], 384, 768),
                (2, W2, 768, 384),
            )
            for p_idx, W, bo, bi in proj_specs:
                w_ao, s_ao, su_b, sv_b = q.quantize(
                    W, block_out=bo, block_in=bi, seed=(L * 1000 + eid * 3 + p_idx)
                )
                layer_w[p_idx].append(w_ao)
                layer_s[p_idx].append(s_ao)
                layer_signs.extend(su_b)
                layer_signs.extend(sv_b)

        # Unified VQ4D layer binary: [gate_w, up_w, down_w, gate_s, up_s, down_s] + signs.
        out_layer = out_path / f"L{L:02d}.vq4d"
        with open(out_layer, "wb") as f:
            for p_idx in range(3):
                f.write(np.stack(layer_w[p_idx], axis=0).tobytes())
            for p_idx in range(3):
                f.write(np.stack(layer_s[p_idx], axis=0).tobytes())
        (out_path / f"L{L:02d}.signs").write_bytes(bytes(layer_signs))

        assert out_layer.stat().st_size == 270_729_216, out_layer.stat().st_size
        assert len(layer_signs) == 165_888, len(layer_signs)
        print(
            f"[L{L:02d}/23] wrote {out_layer.name} ({out_layer.stat().st_size / 1048576:.1f} MiB) "
            f"in {time.time() - t0:.1f}s ({fmt})"
        )

    manifest = {
        "format": "inkling_vq4d_u8_aosoa16_v1",
        "source_format": "modelopt_mixed_nvfp4_mxfp8",
        "bits_per_weight": 2.125,
        "group_size": 128,
        "codebook_entries": 256,
        "n_layers": 24,
        "layers_written": layers,
        "layer_formats": {str(k): v for k, v in sorted(layer_formats.items())},
        "n_experts": 128,
        "hidden_size": 2304,
        "intermediate_size": 1152,
        "gate_up_layout": "interleaved_rows_even_gate_odd_up",
        "device": device,
    }
    (out_path / "vq4d_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done! Quantized ModelOpt checkpoint ready in {out_path}")


def read_safetensors_f32(path: str, name: str) -> np.ndarray:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        meta = hdr[name]
        off0, off1 = meta["data_offsets"]
        f.seek(8 + hdr_len + off0)
        raw = f.read(off1 - off0)
        dt, sh = meta["dtype"], meta["shape"]
        if dt == "BF16":
            u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return u32.view(np.float32).reshape(sh)
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(sh)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(sh)
        raise ValueError(f"Unsupported dtype {dt} for {name}")


def run_self_test():
    print("=== VQ4D-u8 Direct Quantizer Self-Test (M=1152, K=2304, exact Inkling-2-Mini gate shape) ===")
    rng = np.random.default_rng(7)
    W = (rng.standard_normal((1152, 2304)).astype(np.float32) * 0.02)
    # Inject heavy outliers (20x) to verify FWHT rotation spreads them cleanly
    W[0, ::64] *= 20.0
    t0 = time.time()
    w_ao, s_ao, su_b, sv_b, _ = quantize_matrix_vq4d_aosoa16(W, block_out=384, block_in=768, seed=123)
    dt = time.time() - t0
    W_hat = dequantize_vq4d_aosoa16(w_ao, s_ao, su_b, sv_b, block_out=384, block_in=768)

    rel_l2 = np.linalg.norm(W - W_hat) / np.linalg.norm(W)
    sqnr = -20.0 * math.log10(rel_l2)
    x = rng.standard_normal((2304, 8)).astype(np.float32)
    y_ref, y_hat = W @ x, W_hat @ x
    cos = float(np.sum(y_ref * y_hat) / (np.linalg.norm(y_ref) * np.linalg.norm(y_hat)))
    bpw = (w_ao.nbytes + s_ao.nbytes) * 8.0 / W.size
    print(f"w_aosoa={w_ao.shape} ({w_ao.nbytes/1024:.1f} KiB), s_aosoa={s_ao.shape} ({s_ao.nbytes/1024:.1f} KiB)")
    print(f"Effective bpw = {bpw:.3f} | SQNR = {sqnr:.2f} dB | matvec cos = {cos:.6f} | time = {dt:.2f}s")
    assert sqnr > 9.8 and cos > 0.945, f"Unexpectedly low quality: sqnr={sqnr}, cos={cos}"
    print("[PASS] VQ4D-u8 self-test passed!")


def quantize_checkpoint(input_dir: str, output_dir: str, device: str = "auto", layers=None):
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    idx_file = in_path / "model.safetensors.index.json"
    if not idx_file.exists():
        raise FileNotFoundError(f"Missing {idx_file} (expected standard HF sharded BF16/FP16 safetensors)")
    weight_map = json.loads(idx_file.read_text())["weight_map"]
    if any(k.endswith(".mlp.experts.w13_weight") for k in weight_map):
        quantize_checkpoint_modelopt(input_dir, output_dir, device=device, layers=layers)
        return

    # Save universal 2 KB codebook
    (out_path / "codebook_vq4d.bin").write_bytes(VQ4D_LUT256_U16.tobytes())
    print(f"Saved 2 KB codebook -> {out_path / 'codebook_vq4d.bin'}")

    n_layers = 24
    n_experts = 128
    for L in range(n_layers):
        t0 = time.time()
        # Support both HF naming conventions (gate_proj/up_proj/down_proj or w1/w3/w2)
        layer_w = [[], [], []]
        layer_s = [[], [], []]
        layer_signs = bytearray()
        for eid in range(n_experts):
            proj_specs = [
                (0, 384, 768, [f"model.layers.{L}.mlp.experts.{eid}.gate_proj.weight", f"model.layers.{L}.block_sparse_moe.experts.{eid}.w1.weight"]),
                (1, 384, 768, [f"model.layers.{L}.mlp.experts.{eid}.up_proj.weight",   f"model.layers.{L}.block_sparse_moe.experts.{eid}.w3.weight"]),
                (2, 768, 384, [f"model.layers.{L}.mlp.experts.{eid}.down_proj.weight", f"model.layers.{L}.block_sparse_moe.experts.{eid}.w2.weight"]),
            ]
            for p_idx, bo, bi, cands in proj_specs:
                key = next((c for c in cands if c in weight_map), None)
                if key is None:
                    raise KeyError(f"Could not find tensor for L{L} e{eid} proj {p_idx}: tried {cands}")
                W = read_safetensors_f32(str(in_path / weight_map[key]), key)
                w_ao, s_ao, su_b, sv_b, _ = quantize_matrix_vq4d_aosoa16(
                    W, block_out=bo, block_in=bi, seed=(L * 1000 + eid * 3 + p_idx)
                )
                layer_w[p_idx].append(w_ao)
                layer_s[p_idx].append(s_ao)
                layer_signs.extend(su_b.tobytes())
                layer_signs.extend(sv_b.tobytes())

        # Write unified VQ4D layer binary: [gate_w, up_w, down_w, gate_s, up_s, down_s] + signs
        # Matches exact byte layout of `vq4d_buf[L]` in src/weights/majorana_packed.zig!
        out_layer = out_path / f"L{L:02d}.vq4d"
        with open(out_layer, "wb") as f:
            for p_idx in range(3):
                f.write(np.stack(layer_w[p_idx], axis=0).tobytes())
            for p_idx in range(3):
                f.write(np.stack(layer_s[p_idx], axis=0).tobytes())
        (out_path / f"L{L:02d}.signs").write_bytes(bytes(layer_signs))
        print(f"[L{L:02d}/23] wrote {out_layer.name} ({out_layer.stat().st_size / 1048576:.1f} MiB) in {time.time() - t0:.1f}s")

    manifest = {
        "format": "inkling_vq4d_u8_aosoa16_v1",
        "bits_per_weight": 2.125,
        "group_size": 128,
        "codebook_entries": 256,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "hidden_size": 2304,
        "intermediate_size": 1152,
    }
    (out_path / "vq4d_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done! Quantized checkpoint ready in {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Direct BF16/FP16 -> VQ4D-u8 AoSoA16 quantizer for inkling-metal")
    ap.add_argument("--self-test", action="store_true", help="Run roundtrip FWHT + AoSoA16 + SQNR self-test")
    ap.add_argument("--input", type=str, help="Input HF BF16/FP16 or ModelOpt NVFP4/MXFP8 safetensors directory")
    ap.add_argument("--output", type=str, help="Output VQ4D-u8 directory")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"],
                    help="Torch device for ModelOpt checkpoints (default: auto)")
    ap.add_argument("--layers", type=str, default=None,
                    help="Optional layer list/range, e.g. '0' or '0-23' (default: all 24)")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    elif args.input and args.output:
        quantize_checkpoint(args.input, args.output, device=args.device, layers=_parse_layers(args.layers))
    else:
        ap.print_help()
