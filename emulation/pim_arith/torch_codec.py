#!/usr/bin/env python3
"""Vectorized / LUT-accelerated format quantization and BF16 conversion.

Matches `mx_codec.py` and `assumption_c.py` bit-for-bit while operating on
NumPy arrays and PyTorch tensors at full memory speed.
"""
from fractions import Fraction
import math
import numpy as np

import aim_mac as m
import assumption_c as ac
import mx_codec as q

PROFILES = ("BF16", "INT8", "MXINT8", "E4M3", "E5M2", "E2M3", "E3M2", "E2M1", "NVFP4")

# Precompute 1D split LUTs for every element format (code -> sign, man, exp)
SPLIT_LUTS = {}
DECODE_FLOAT_LUTS = {}
for _name, _fmt in m.FORMATS.items():
    _n = 1 << _fmt.width
    _s = np.zeros(_n, dtype=np.int8)
    _man = np.zeros(_n, dtype=np.int32)
    _exp = np.zeros(_n, dtype=np.int32)
    _dec = np.zeros(_n, dtype=np.float64)
    for _c in range(_n):
        _si, _ma, _ex = m._split(_c, _fmt)
        _s[_c] = _si
        _man[_c] = _ma
        _exp[_c] = _ex
        _val = m.decode(_c, _fmt)
        if _val == m.NAN:
            _dec[_c] = np.nan
        elif _val == m.POS_INF:
            _dec[_c] = np.inf
        elif _val == m.NEG_INF:
            _dec[_c] = -np.inf
        else:
            _dec[_c] = float(_val)
            if _val == 0 and _name != "INT8" and (_c >> (_fmt.width - 1)):
                _dec[_c] = -0.0
    SPLIT_LUTS[_name] = (_s, _man, _exp)
    DECODE_FLOAT_LUTS[_name] = _dec

# Precompute 2D conversion LUTs for MX formats: (code, scale_biased_0_255) -> uint16 BF16 code
MX_CONVERT_LUT = {}
for _prof in ("MXINT8", "E4M3", "E5M2", "E2M3", "E3M2", "E2M1"):
    _fmt_name = "INT8" if _prof == "MXINT8" else _prof
    _fmt = m.FORMATS[_fmt_name]
    _nc = 1 << _fmt.width
    _lut = np.zeros((_nc, 256), dtype=np.uint16)
    for _c in range(_nc):
        for _sc in range(256):
            _lut[_c, _sc] = ac.convert_code(_prof, _c, _sc)
    MX_CONVERT_LUT[_prof] = _lut

# Precompute NVFP4 local product LUT: (e2m1_code [0..15], e4m3_scale [0..255]) -> float32 value
NVFP4_LOCAL_LUT = np.zeros((16, 256), dtype=np.float32)
for _c in range(16):
    for _sc in range(256):
        _v_el = ac._decoded(_c, "NVFP4")
        _v_sc = ac._decoded(_sc, "E4M3")
        NVFP4_LOCAL_LUT[_c, _sc] = ac._multiply_fp32(_v_el, _v_sc)

# Precompute exact RNE encoding threshold tables for each format (positive magnitudes)
ENCODE_TABLES = {}
for _name, _fmt in m.FORMATS.items():
    if _name == "BF16":
        continue
    _half_n = 1 << (_fmt.width - 1)
    _pos_codes = []
    _pos_vals = []
    for _c in range(_half_n):
        _v = m.decode(_c, _fmt)
        if isinstance(_v, str):
            continue
        _pos_codes.append(_c)
        _pos_vals.append(_v)
    # Sort by value (preserving code order, which is already monotonic for all our formats)
    _pairs = sorted(zip(_pos_vals, _pos_codes), key=lambda x: (x[0], x[1]))
    # Deduplicate same rational value if any (only 0)
    _u_vals = []
    _u_codes = []
    for _v, _c in _pairs:
        if not _u_vals or _v != _u_vals[-1]:
            _u_vals.append(_v)
            _u_codes.append(_c)
    # Midpoints between consecutive representable values:
    # At midpoint m_k = (v_k + v_{k+1}) / 2, check which code mx_codec.encode chooses!
    _mids = []
    _tie_up = []
    for _k in range(len(_u_vals) - 1):
        _mid = (_u_vals[_k] + _u_vals[_k + 1]) / 2
        _chosen = q.encode(_mid, _fmt, q.SATURATE)
        _mids.append(float(_mid))
        _tie_up.append(_chosen == _u_codes[_k + 1])
    ENCODE_TABLES[_name] = (
        np.array(_u_codes, dtype=np.uint16),
        np.array([float(v) for v in _u_vals], dtype=np.float64),
        np.array(_mids, dtype=np.float64),
        np.array(_tie_up, dtype=bool),
    )


def encode_array_fast(values_f64, fmt_name):
    """Vectorized exact RNE encoder matching mx_codec.encode(..., fmt, SATURATE)."""
    fmt = m.FORMATS[fmt_name]
    u_codes, _, mids, tie_up = ENCODE_TABLES[fmt_name]
    arr = np.asarray(values_f64, dtype=np.float64)
    shape = arr.shape
    flat = arr.reshape(-1)

    sign = (flat < 0).astype(np.uint16)
    mag = np.abs(flat)

    # Zero magnitude always encodes to 0 in mx_codec.encode (lines 59-60)
    is_zero = (mag == 0.0)

    # Find interval via searchsorted:
    # 'left' gives first index i where mids[i] >= mag
    # 'right' gives first index i where mids[i] > mag
    idx_left = np.searchsorted(mids, mag, side="left")
    idx_right = np.searchsorted(mids, mag, side="right")

    # Where idx_left != idx_right, mag == mids[idx_left] (exact tie!)
    idx = idx_left.copy()
    is_tie = (idx_left != idx_right)
    if np.any(is_tie):
        tie_Indices = idx_left[is_tie]
        idx[is_tie] = tie_Indices + tie_up[tie_Indices].astype(idx.dtype)

    pos_code = u_codes[idx]
    # Subnormal underflow to zero in floating-point formats keeps sign bit in mx_codec (line 102)
    sign_shift = sign << (fmt.width - 1)
    if fmt.exponent_bits == 0:
        # Two's complement for INT8: positive uses pos_code, negative uses (-pos_code) & 0xff
        neg_code = ((-pos_code.astype(np.int32)) & ((1 << fmt.width) - 1)).astype(np.uint16)
        out = np.where((sign == 1) & (pos_code != 0), neg_code, pos_code)
    else:
        out = np.where(is_zero, np.uint16(0), sign_shift | pos_code)
    return out.reshape(shape)


def _floor_log2_f64(peak_arr):
    """Exact floor(log2(peak)) for positive float64 array."""
    _, exp = np.frexp(peak_arr)
    # frexp returns x in [0.5, 1.0) such that val = x * 2^exp, so floor(log2(val)) = exp - 1
    return (exp - 1).astype(np.int32)


def quantize_mx_numpy(arr, profile, block_size=32):
    """Vectorized MX block quantization and BF16 conversion (Path C & Path A).

    Returns:
      bf16_codes: uint16 array of same shape as arr (after padding if needed)
      elem_codes: uint16 array of shape [num_blocks, block_size]
      scale_exps: int32 array of shape [num_blocks] (unbiased E8M0 exponent)
      dequant_f64: float64 array of dequantized stored values (before BF16 rounding)
    """
    fmt_name = "INT8" if profile == "MXINT8" else profile
    fmt = m.FORMATS[fmt_name]
    x = np.asarray(arr, dtype=np.float64)
    orig_shape = x.shape
    flat = x.reshape(-1, block_size)
    num_blocks = flat.shape[0]

    peaks = np.max(np.abs(flat), axis=1)
    nz = peaks > 0.0
    scale_exps = np.zeros(num_blocks, dtype=np.int32)
    if np.any(nz):
        raw_exp = _floor_log2_f64(peaks[nz]) - q.max_exponent(fmt)
        scale_exps[nz] = np.clip(raw_exp, q.E8M0_MIN, q.E8M0_MAX)

    units = np.ldexp(np.ones(num_blocks, dtype=np.float64), scale_exps)[:, None]
    scaled = np.where(nz[:, None], flat / units, 0.0)
    elem_codes = encode_array_fast(scaled, fmt_name)

    # Dequantized values (what the format stores before BF16 conversion)
    dec_lut = DECODE_FLOAT_LUTS[fmt_name]
    dequant_f64 = (dec_lut[elem_codes] * units).reshape(orig_shape)

    # BF16 conversion via exact LUT
    biased_scales = (scale_exps + 127).astype(np.uint16)[:, None]
    conv_lut = MX_CONVERT_LUT[profile]
    bf16_codes = conv_lut[elem_codes, biased_scales].reshape(orig_shape)

    return bf16_codes, elem_codes, scale_exps, dequant_f64


def _float32_to_bf16_bits_rne(f32_arr):
    """Exact IEEE FP32 -> BF16 round-to-nearest-even bit pattern (uint16)."""
    u32 = np.asarray(f32_arr, dtype=np.float32).view(np.uint32)
    exp = (u32 >> 23) & 0xFF
    man = u32 & 0x7FFFFF
    is_nan = (exp == 0xFF) & (man != 0)
    is_inf = (exp == 0xFF) & (man == 0)

    # RNE on bit 16: add 0x7FFF + ((u32 >> 16) & 1)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> 16) & np.uint32(1))
    rounded = (u32 + rounding_bias) >> 16
    out = rounded.astype(np.uint16)
    out = np.where(is_inf, ((u32 >> 16) & 0x8000 | 0x7F80).astype(np.uint16), out)
    out = np.where(is_nan, np.uint16(0x7FC0), out)
    return out


def quantize_nvfp4_numpy(arr, block_size=16):
    """Vectorized NVFP4 quantization & BF16 conversion matching mx_codec.quantize_tensor_nvfp4."""
    x = np.asarray(arr, dtype=np.float64)
    orig_shape = x.shape
    flat = x.reshape(-1, block_size)
    num_blocks = flat.shape[0]

    peak = float(np.max(np.abs(flat))) if flat.size > 0 else 0.0
    if peak == 0.0:
        elem_codes = np.zeros((num_blocks, block_size), dtype=np.uint16)
        scale_codes = np.zeros(num_blocks, dtype=np.uint16)
        bf16_codes = np.zeros(orig_shape, dtype=np.uint16)
        dequant_f64 = np.zeros(orig_shape, dtype=np.float64)
        return bf16_codes, elem_codes, (0x3F800000, scale_codes), dequant_f64

    # Tensor scale rounded to binary32 exactly as in mx_codec.py lines 194-195
    encode_scale_f32 = np.float32(float(q.NVFP4_ELEMENT_MAX * q.E4M3_MAX) / peak)
    encode_scale = float(encode_scale_f32)
    global_scale_f32 = np.float32(1.0 / encode_scale)
    global_bits = int(global_scale_f32.view(np.uint32))

    block_tops = np.max(np.abs(flat), axis=1)
    scale_codes = encode_array_fast(block_tops * encode_scale / q.NVFP4_ELEMENT_MAX, "E4M3")
    e4m3_vals = DECODE_FLOAT_LUTS["E4M3"][scale_codes]

    nz_scale = e4m3_vals > 0.0
    safe_scale = np.where(nz_scale, e4m3_vals, 1.0)[:, None]
    scaled_elems = np.where(nz_scale[:, None], flat * encode_scale / safe_scale, 0.0)
    elem_codes = encode_array_fast(scaled_elems, "E2M1")
    elem_codes = np.where(nz_scale[:, None], elem_codes, np.uint16(0))

    # Dequantized values before BF16 rounding
    e2m1_vals = DECODE_FLOAT_LUTS["E2M1"][elem_codes]
    dequant_f64 = (e2m1_vals * e4m3_vals[:, None] * float(global_scale_f32)).reshape(orig_shape)

    # Convert to BF16: (q_e2m1 *fp32 b_e4m3) *fp32 global_scale -> RNE BF16
    local_prod_f32 = NVFP4_LOCAL_LUT[elem_codes, scale_codes[:, None]]
    prod_f32 = (local_prod_f32 * global_scale_f32).astype(np.float32)
    bf16_codes = _float32_to_bf16_bits_rne(prod_f32).reshape(orig_shape)

    return bf16_codes, elem_codes, (global_bits, scale_codes), dequant_f64


def quantize_int8_numpy(arr):
    """Vectorized per-operand INT8 quantization & BF16 conversion.

    Each row along the last axis gets one FP32 global scale `peak / 127.0`
    and 8-bit two's-complement RNE elements in [-128, 127].
    """
    x = np.asarray(arr, dtype=np.float64)
    orig_shape = x.shape
    row_len = orig_shape[-1] if orig_shape else x.size
    if row_len == 0 or x.size == 0:
        empty_u16 = np.zeros(orig_shape, dtype=np.uint16)
        empty_f64 = np.zeros(orig_shape, dtype=np.float64)
        return empty_u16, empty_u16, np.ones((0,), dtype=np.uint32), empty_f64

    flat = x.reshape(-1, row_len)
    peaks = np.max(np.abs(flat), axis=1)
    g_f32 = np.where(peaks > 0.0, peaks / 127.0, 1.0).astype(np.float32)
    g_f32 = np.where(g_f32 == np.float32(0.0), np.float32(1.0), g_f32)
    g_f64 = g_f32.astype(np.float64)

    q_int = np.clip(np.rint(flat / g_f64[:, None]), -128.0, 127.0).astype(np.int32)
    elem_codes = (q_int & 0xFF).astype(np.uint16).reshape(orig_shape)
    prod_f32 = q_int.astype(np.float32) * g_f32[:, None]
    bf16_codes = _float32_to_bf16_bits_rne(prod_f32).reshape(orig_shape)
    dequant_f64 = (q_int.astype(np.float64) * g_f64[:, None]).reshape(orig_shape)
    global_bits = g_f32.view(np.uint32)
    return bf16_codes, elem_codes, global_bits, dequant_f64


def quantize_to_bf16_codes(arr, profile, block_size=32):
    """Unified entry point returning (bf16_codes, dequant_f64) for any of the 9 profiles."""
    if profile == "BF16":
        f32 = np.asarray(arr, dtype=np.float32)
        bf16_codes = _float32_to_bf16_bits_rne(f32)
        dequant_f64 = DECODE_FLOAT_LUTS["BF16"][bf16_codes]
        return bf16_codes, dequant_f64
    if profile == "INT8":
        bf16_codes, _, _, dequant_f64 = quantize_int8_numpy(arr)
        return bf16_codes, dequant_f64
    if profile == "NVFP4":
        bf16_codes, _, _, dequant_f64 = quantize_nvfp4_numpy(arr, block_size=q.NVFP4_BLOCK)
        return bf16_codes, dequant_f64
    bf16_codes, _, _, dequant_f64 = quantize_mx_numpy(arr, profile, block_size=block_size)
    return bf16_codes, dequant_f64
