#!/usr/bin/env python3
"""Bit-exact equivalence verification between scalar reference (`aim_mac.py`,
`mx_codec.py`, `assumption_c.py`) and the accelerated engine (`torch_aim_mac.py`,
`torch_codec.py`).
"""
from fractions import Fraction
import random
import struct
import sys
import numpy as np

import aim_mac as m
import assumption_c as ac
import mx_codec as q
import torch_aim_mac as tam
import torch_codec as tc


def _random_finite_code(fmt, rng):
    while True:
        c = rng.randrange(1 << fmt.width)
        if not isinstance(m.decode(c, fmt), str):
            return c


def check_bank_mac_equivalence():
    rng = random.Random(20261112)
    mismatches = 0
    total_cases = 0

    # 1. Random finite codes across all 7 formats and lengths K in {32, 128, 256, 1024}
    for fmt_name, fmt in m.FORMATS.items():
        for K in (32, 128, 256, 1024):
            n_trials = 30 if K < 1024 else 10
            for _ in range(n_trials):
                a = [_random_finite_code(fmt, rng) for _ in range(K)]
                b = [_random_finite_code(fmt, rng) for _ in range(K)]
                n_passes = K // 16
                scales = [rng.randint(-20, 20) for _ in range(n_passes)] if fmt_name != "BF16" else None

                want = m.bank_mac(a, b, fmt, m.UnitSpec(), scale_log2=scales)
                got = tam.torch_bank_mac(a, b, fmt, m.UnitSpec(), scale_log2=scales)
                total_cases += 1
                if got != want:
                    mismatches += 1
                    print(f"[FAIL] random {fmt_name} K={K}: want={want}, got={got}")

    # 2. Extreme sign cancellation & 23-bit tree boundary cases on BF16 (200 cases)
    bf16 = m.FORMATS["BF16"]
    for i in range(200):
        K = 64
        a = [_random_finite_code(bf16, rng) for _ in range(K)]
        b = [_random_finite_code(bf16, rng) for _ in range(K)]
        # Inject exact 23-bit and >64-bit exponent gaps between passes and within passes
        # 1.0 in BF16 is 0x3F80 (exp 0), 2^-23 is (127-23)<<7 = 0x3400, 2^-80 is (127-80)<<7 = 0x1780
        a[0], b[0] = 0x3F80, 0x3F80                 # +1.0
        a[1], b[1] = 0x3400, 0x3F80                 # +2^-23 (right at tree_mantissa_bits boundary)
        a[2], b[2] = 0xB400, 0x3F80                 # -2^-23 (negative truncation check)
        a[16], b[16] = 0xBF80, 0x3F80               # -1.0 in odd pass (cancellation across accumulators)
        a[32], b[32] = 0x1780, 0x3F80               # +2^-80 (diff > 64 sticky-bit check)
        want = m.bank_mac(a, b, bf16, m.UnitSpec())
        got = tam.torch_bank_mac(a, b, bf16, m.UnitSpec())
        total_cases += 1
        if got != want:
            mismatches += 1
            print(f"[FAIL] boundary case {i}: want={want}, got={got}")

    # 3. Batch aim_linear_codes [B, K] x [N, K]^T check against scalar bank_mac
    B, N, K = 10, 12, 128
    A = np.array([[_random_finite_code(bf16, rng) for _ in range(K)] for _ in range(B)], dtype=np.uint16)
    W = np.array([[_random_finite_code(bf16, rng) for _ in range(K)] for _ in range(N)], dtype=np.uint16)
    out_fp32, out_sig, out_exp = tam.aim_linear_codes(A, W, bf16, m.UnitSpec(), return_sig_exp=True)
    for bi in range(B):
        for ni in range(N):
            want = m.bank_mac(A[bi].tolist(), W[ni].tolist(), bf16, m.UnitSpec())
            got = (int(out_sig[bi, ni]), int(out_exp[bi, ni]))
            total_cases += 1
            if got != want:
                mismatches += 1
                print(f"[FAIL] batch ({bi},{ni}): want={want}, got={got}")

    return total_cases, mismatches


def check_codec_equivalence():
    rng = random.Random(20261113)
    mismatches = 0
    total_cases = 0

    # Test float32 values (including zeros, subnormals, outliers) across MX formats & NVFP4
    for trial in range(50):
        # Generate 256 float32 values with realistic outlier dynamic range
        vals_f32 = np.array(
            [0.0, -0.0] + [rng.gauss(0.0, 1.0) * (10.0 if i % 31 == 0 else 0.1) for i in range(254)],
            dtype=np.float32,
        )
        vals_frac = [Fraction(float(v)) for v in vals_f32]

        for prof in ("MXINT8", "E4M3", "E5M2", "E2M3", "E3M2", "E2M1"):
            fmt = m.FORMATS["INT8" if prof == "MXINT8" else prof]
            bf16_got, elem_got, scale_got, _ = tc.quantize_mx_numpy(vals_f32, prof, block_size=32)
            bf16_c_got, _, _ = tam.quantize_fast_c(vals_f32, prof, block_size=32)

            bf16_want = []
            elem_want = []
            scale_want = []
            for off in range(0, 256, 32):
                sc_e, blk_c = q.quantize_block(vals_frac[off:off + 32], fmt)
                scale_want.append(sc_e)
                elem_want.append(blk_c)
                bf16_want.extend(ac.convert_code(prof, c, sc_e + 127) for c in blk_c)

            total_cases += 1
            if (bf16_got.tolist() != bf16_want or
                    bf16_c_got.tolist() != bf16_want or
                    elem_got.tolist() != elem_want or
                    scale_got.tolist() != scale_want):
                mismatches += 1
                print(f"[FAIL] codec {prof} trial {trial}")

        # NVFP4 check
        bf16_got, elem_got, (g_bits_got, sc_got), _ = tc.quantize_nvfp4_numpy(vals_f32, block_size=16)
        bf16_c_got, _, _ = tam.quantize_fast_c(vals_f32, "NVFP4")
        g_bits_want, blocks_want = q.quantize_tensor_nvfp4(vals_frac)
        bf16_want = [ac.convert_code("NVFP4", c, sc, g_bits_want) for sc, cs in blocks_want for c in cs]
        total_cases += 1
        if bf16_got.tolist() != bf16_want or bf16_c_got.tolist() != bf16_want or g_bits_got != g_bits_want:
            mismatches += 1
            print(f"[FAIL] codec NVFP4 trial {trial}")

        # INT8 check
        bf16_got_i, elem_got_i, g_bits_arr_i, _ = tc.quantize_int8_numpy(vals_f32)
        bf16_c_got_i, _, _ = tam.quantize_fast_c(vals_f32, "INT8")
        peak_i = max(abs(v) for v in vals_frac)
        g_want_i = ac.ieee_bits(peak_i / Fraction(127), 24) if peak_i > 0 else 0x3F800000
        if g_want_i == 0:
            g_want_i = 0x3F800000
        g_val_i = Fraction(ac.fp32(g_want_i))
        elem_want_i = [max(-128, min(127, ac._rne(v / g_val_i))) & 0xFF for v in vals_frac]
        bf16_want_i = [ac.convert_code("INT8", c, 127, g_want_i) for c in elem_want_i]
        total_cases += 1
        if (bf16_got_i.tolist() != bf16_want_i or
                bf16_c_got_i.tolist() != bf16_want_i or
                elem_got_i.tolist() != elem_want_i or
                int(g_bits_arr_i[0]) != g_want_i):
            mismatches += 1
            print(f"[FAIL] codec INT8 trial {trial}")

    return total_cases, mismatches


def main():
    mac_cases, mac_err = check_bank_mac_equivalence()
    codec_cases, codec_err = check_codec_equivalence()
    print(f"test_torch_aim_mac: bank_mac {mac_cases} cases ({mac_err} mismatches), "
          f"codec {codec_cases} cases ({codec_err} mismatches)")
    if mac_err or codec_err:
        sys.exit(1)
    print("OK: all torch_aim_mac and torch_codec checks passed with 0 bit mismatches")


if __name__ == "__main__":
    main()
