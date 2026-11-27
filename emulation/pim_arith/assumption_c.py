"""Independent, exact reference for conversion BEFORE the BF16 AiM MAC.

MX scales are applied exactly. INT8 and NVFP4 multiply in FP32 with RNE,
then round to BF16 with RNE. NaNs become positive canonical quiet NaNs;
signed zero, gradual underflow and infinity on overflow are retained.
"""
from fractions import Fraction
import math
import struct

import aim_mac

PROFILES = ("MXINT8", "E4M3", "E5M2", "E2M3", "E3M2", "E2M1", "NVFP4", "INT8")


def _rne(value):
    q, r = divmod(value.numerator, value.denominator)
    return q + (2 * r > value.denominator or
                (2 * r == value.denominator and q % 2 == 1))


def ieee_bits(value, precision, negative_zero=False):
    """Round a rational to IEEE with 8 exponent bits and given precision."""
    sign = (value < 0 or (value == 0 and negative_zero)) << (precision + 7)
    value = abs(value)
    if not value:
        return sign
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < Fraction(2) ** exponent:
        exponent -= 1
    if exponent > 127:
        return sign | (255 << (precision - 1))
    exponent = max(-126, exponent)
    units = _rne(value / Fraction(2) ** (exponent - precision + 1))
    if units >= 1 << precision:
        units //= 2
        exponent += 1
    if exponent > 127:
        return sign | (255 << (precision - 1))
    if units < 1 << (precision - 1):
        return sign | units
    return sign | ((exponent + 127) << (precision - 1)) | (units - (1 << (precision - 1)))


def fp32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _decoded(code, name):
    if name == "INT8":
        return float(code - 256 if code & 128 else code)
    fmt = aim_mac.FORMATS["INT8" if name == "MXINT8" else "E2M1" if name == "NVFP4" else name]
    value = aim_mac.decode(code, fmt)
    if value == aim_mac.NAN:
        return math.nan
    if value == aim_mac.POS_INF:
        return math.inf
    if value == aim_mac.NEG_INF:
        return -math.inf
    if value == 0 and name != "MXINT8" and code >> (fmt.width - 1):
        return -0.0
    return float(value)


def _multiply_fp32(a, b):
    if not math.isfinite(a) or not math.isfinite(b) or a == 0 or b == 0:
        return a * b
    return fp32(ieee_bits(Fraction(a) * Fraction(b), 24))


def convert_code(profile, code, scale=127, global_bits=0x3f800000):
    value = _decoded(code, profile)
    if profile == "INT8":
        global_scale = fp32(global_bits)
        if not math.isfinite(global_scale) or global_scale <= 0:
            raise ValueError("INT8 scale must be positive finite FP32")
        value = _multiply_fp32(value, global_scale)
    elif profile == "NVFP4":
        value = _multiply_fp32(value, _decoded(scale, "E4M3"))
        value = _multiply_fp32(value, fp32(global_bits))
    else:
        if scale == 255:
            return 0x7fc0
        value *= 2.0 ** (scale - 127)
    if math.isnan(value):
        return 0x7fc0
    if math.isinf(value):
        return (0x8000 if value < 0 else 0) | 0x7f80
    return ieee_bits(Fraction(value), 8, math.copysign(1, value) < 0)


def bf16_dot(activation, weight, spec=aim_mac.UnitSpec()):
    """Existing finite arithmetic, with explicit IEEE special-value policy.

    The timing device has no functional MAC. This special-value policy belongs
    to the independent C reference, not a claim about an AiM circuit.

    spec is the compute unit the dot product runs on; the default is the one
    aim_mac documents, so a caller that does not pass it is unaffected.
    """
    if len(activation) != len(weight):
        raise ValueError("operand lengths differ")
    infinities = set()
    fmt = aim_mac.FORMATS["BF16"]
    for a, b in zip(activation, weight):
        va, vb = aim_mac.decode(a, fmt), aim_mac.decode(b, fmt)
        if aim_mac.NAN in (va, vb):
            return aim_mac.NAN
        if isinstance(va, str) or isinstance(vb, str):
            if va == 0 or vb == 0:
                return aim_mac.NAN
            infinities.add(((a >> 15) ^ (b >> 15)) & 1)
    if len(infinities) == 2:
        return aim_mac.NAN
    if infinities:
        return aim_mac.NEG_INF if 1 in infinities else aim_mac.POS_INF
    return aim_mac.bank_mac(activation, weight, aim_mac.FORMATS["BF16"], spec)
