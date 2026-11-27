#!/usr/bin/env python3
"""Vectorized & C/OpenMP-accelerated AiM arithmetic engine.

Provides:
1. `torch_bank_mac(a_codes, b_codes, fmt, spec=UnitSpec(), scale_log2=None)`:
   Bit-for-bit identical to `aim_mac.bank_mac`, backed by `libaim_mac.so`.
2. `aim_linear_codes(a_codes_2d, w_codes_2d, fmt=FORMATS["BF16"], spec=UnitSpec())`:
   Batch matrix multiplication `[B, K] x [N, K]^T -> [B, N]` through the exact
   16-lane adder tree (`tree_mantissa_bits=23`) and dual accumulators
   (`acc_mantissa_bits=24`, round-to-nearest-even).
3. `quantize_fast_c(arr_f32, profile, block_size=32)`:
   OpenMP C-accelerated block quantizer + BF16 converter matching `torch_codec.py`
   bit-for-bit.
"""
import ctypes
import pathlib
import subprocess
import numpy as np

import aim_mac as m
import mx_codec as q
import torch_codec as tc

_HERE = pathlib.Path(__file__).resolve().parent
_SO_PATH = _HERE / "libaim_mac.so"
_C_PATH = _HERE / "aim_mac_fast.c"

_BF16_DEC_LUT_F32 = np.ascontiguousarray(tc.DECODE_FLOAT_LUTS["BF16"], dtype=np.float32)


def _load_lib():
    if not _SO_PATH.exists() or (_C_PATH.exists() and _C_PATH.stat().st_mtime > _SO_PATH.stat().st_mtime):
        subprocess.run(
            ["gcc", "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC",
             str(_C_PATH), "-o", str(_SO_PATH), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(_SO_PATH))
    lib.bank_mac_predecoded_one.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.bank_mac_predecoded_one.restype = None

    lib.aim_linear_codes_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
    ]
    lib.aim_linear_codes_batch.restype = None

    lib.quantize_mx_batch_c.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.quantize_mx_batch_c.restype = None

    lib.quantize_nvfp4_batch_c.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.quantize_nvfp4_batch_c.restype = None

    lib.quantize_int8_batch_c.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.quantize_int8_batch_c.restype = None
    return lib


_LIB = _load_lib()


def torch_bank_mac(a_codes, b_codes, fmt, spec=m.UnitSpec(), scale_log2=None):
    """Bit-for-bit equivalent of aim_mac.bank_mac using the C accelerator."""
    a_arr = np.asarray(a_codes, dtype=np.uint16)
    b_arr = np.asarray(b_codes, dtype=np.uint16)
    if a_arr.shape != b_arr.shape or a_arr.ndim != 1:
        raise ValueError("the two operands must be 1D arrays of equal length")
    K = int(a_arr.size)
    if K == 0:
        return 0, 0

    lut_s, lut_m, lut_e = tc.SPLIT_LUTS[fmt.name]
    sa = np.ascontiguousarray(lut_s[a_arr], dtype=np.int8)
    ma = np.ascontiguousarray(lut_m[a_arr], dtype=np.int32)
    ea = np.ascontiguousarray(lut_e[a_arr], dtype=np.int32)

    sb = np.ascontiguousarray(lut_s[b_arr], dtype=np.int8)
    mb = np.ascontiguousarray(lut_m[b_arr], dtype=np.int32)
    eb = np.ascontiguousarray(lut_e[b_arr], dtype=np.int32)

    n_passes = (K + spec.lanes - 1) // spec.lanes
    if scale_log2 is None:
        sc_ptr = None
    else:
        if isinstance(scale_log2, (list, tuple, np.ndarray)):
            sc_arr = np.ascontiguousarray(scale_log2, dtype=np.int32)
        else:
            sc_arr = np.full(n_passes, int(scale_log2), dtype=np.int32)
        sc_ptr = sc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    out_sig = ctypes.c_int64(0)
    out_exp = ctypes.c_int32(0)
    _LIB.bank_mac_predecoded_one(
        sa.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ma.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ea.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        sb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        mb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        eb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        sc_ptr,
        K, spec.lanes, spec.tree_mantissa_bits, spec.accumulators,
        spec.acc_mantissa_bits, 1 if spec.round_to_nearest_even else 0,
        ctypes.byref(out_sig), ctypes.byref(out_exp),
    )
    return int(out_sig.value), int(out_exp.value)


def aim_linear_codes(a_codes_2d, w_codes_2d, fmt=m.FORMATS["BF16"], spec=m.UnitSpec(), return_sig_exp=False):
    """Batch matrix multiplication A[B, K] x W[N, K]^T through the AiM MAC pipeline."""
    A = np.ascontiguousarray(a_codes_2d, dtype=np.uint16)
    W = np.ascontiguousarray(w_codes_2d, dtype=np.uint16)
    if A.ndim != 2 or W.ndim != 2 or A.shape[1] != W.shape[1]:
        raise ValueError(f"Incompatible shapes: {A.shape} vs {W.shape}")
    B, K = A.shape
    N, _ = W.shape

    lut_s, lut_m, lut_e = tc.SPLIT_LUTS[fmt.name]
    out_fp32 = np.empty((B, N), dtype=np.float32)
    if return_sig_exp:
        out_sig = np.empty((B, N), dtype=np.int64)
        out_exp = np.empty((B, N), dtype=np.int32)
        sig_ptr = out_sig.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        exp_ptr = out_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    else:
        out_sig = out_exp = None
        sig_ptr = exp_ptr = None

    _LIB.aim_linear_codes_batch(
        A.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        W.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        lut_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        lut_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        lut_e.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        B, N, K,
        spec.lanes, spec.tree_mantissa_bits, spec.accumulators,
        spec.acc_mantissa_bits, 1 if spec.round_to_nearest_even else 0,
        sig_ptr, exp_ptr,
        out_fp32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if return_sig_exp:
        return out_fp32, out_sig, out_exp
    return out_fp32


def quantize_fast_c(arr_f32, profile, block_size=32, need_codes=True, need_bf16_f32=True, need_dequant_f32=True):
    """OpenMP C-accelerated block quantizer returning (bf16_codes, bf16_f32, dequant_f32)."""
    x = np.ascontiguousarray(arr_f32, dtype=np.float32)
    shape = x.shape
    if profile == "BF16":
        bf16_codes = tc._float32_to_bf16_bits_rne(x) if (need_codes or need_bf16_f32) else None
        bf16_f32 = _BF16_DEC_LUT_F32[bf16_codes] if need_bf16_f32 else None
        deq_f32 = bf16_f32 if need_dequant_f32 else None
        return bf16_codes, bf16_f32, deq_f32
    if profile == "INT8":
        out_codes = np.empty(shape, dtype=np.uint16) if need_codes else None
        out_bf16 = np.empty(shape, dtype=np.float32) if need_bf16_f32 else None
        out_deq = np.empty(shape, dtype=np.float32) if need_dequant_f32 else None
        row_len = int(shape[-1]) if len(shape) > 0 else int(x.size)
        n_rows = (int(x.size) // row_len) if row_len > 0 else 0
        if n_rows > 0:
            _LIB.quantize_int8_batch_c(
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_rows, row_len,
                _BF16_DEC_LUT_F32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if out_codes is not None else None,
                out_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_bf16 is not None else None,
                out_deq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_deq is not None else None,
            )
        return out_codes, out_bf16, out_deq
    if profile == "NVFP4":
        sc_u_codes, _, sc_mids, sc_tie_up = tc.ENCODE_TABLES["E4M3"]
        el_u_codes, _, el_mids, el_tie_up = tc.ENCODE_TABLES["E2M1"]
        sc_u_c = np.ascontiguousarray(sc_u_codes, dtype=np.uint16)
        sc_m_c = np.ascontiguousarray(sc_mids, dtype=np.float64)
        sc_t_c = np.ascontiguousarray(sc_tie_up, dtype=np.uint8)
        el_u_c = np.ascontiguousarray(el_u_codes, dtype=np.uint16)
        el_m_c = np.ascontiguousarray(el_mids, dtype=np.float64)
        el_t_c = np.ascontiguousarray(el_tie_up, dtype=np.uint8)
        sc_dec_c = np.ascontiguousarray(tc.DECODE_FLOAT_LUTS["E4M3"], dtype=np.float64)
        el_dec_c = np.ascontiguousarray(tc.DECODE_FLOAT_LUTS["E2M1"], dtype=np.float64)
        local_lut_c = np.ascontiguousarray(tc.NVFP4_LOCAL_LUT, dtype=np.float32)

        out_codes = np.empty(shape, dtype=np.uint16) if need_codes else None
        out_bf16 = np.empty(shape, dtype=np.float32) if need_bf16_f32 else None
        out_deq = np.empty(shape, dtype=np.float32) if need_dequant_f32 else None

        _LIB.quantize_nvfp4_batch_c(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x.size, q.NVFP4_BLOCK,
            sc_u_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            sc_m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sc_t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(sc_m_c.size),
            sc_dec_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            el_u_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            el_m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            el_t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(el_m_c.size),
            el_dec_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            local_lut_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            _BF16_DEC_LUT_F32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if out_codes is not None else None,
            out_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_bf16 is not None else None,
            out_deq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_deq is not None else None,
        )
        return out_codes, out_bf16, out_deq

    fmt_name = "INT8" if profile == "MXINT8" else profile
    fmt = m.FORMATS[fmt_name]
    u_codes, _, mids, tie_up = tc.ENCODE_TABLES[fmt_name]
    u_codes_c = np.ascontiguousarray(u_codes, dtype=np.uint16)
    mids_c = np.ascontiguousarray(mids, dtype=np.float64)
    tie_up_c = np.ascontiguousarray(tie_up, dtype=np.uint8)
    dec_lut_c = np.ascontiguousarray(tc.DECODE_FLOAT_LUTS[fmt_name], dtype=np.float64)
    conv_lut_c = np.ascontiguousarray(tc.MX_CONVERT_LUT[profile], dtype=np.uint16)

    out_codes = np.empty(shape, dtype=np.uint16) if need_codes else None
    out_bf16 = np.empty(shape, dtype=np.float32) if need_bf16_f32 else None
    out_deq = np.empty(shape, dtype=np.float32) if need_dequant_f32 else None

    _LIB.quantize_mx_batch_c(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x.size, block_size,
        fmt.width, fmt.exponent_bits, q.max_exponent(fmt),
        u_codes_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        mids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tie_up_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(mids_c.size),
        dec_lut_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        conv_lut_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out_codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if out_codes is not None else None,
        out_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_bf16 is not None else None,
        out_deq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_deq is not None else None,
        _BF16_DEC_LUT_F32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out_codes, out_bf16, out_deq
