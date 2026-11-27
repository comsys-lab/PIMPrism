#!/usr/bin/env python3
"""Turn real numbers into a microscaling block and back.

The algorithm is the one the OCP microscaling specification states in
its section on converting a vector of scalars: the block's shared scale is the largest
power of two not above the block's largest magnitude, divided by the largest power of
two the element data type can represent; each element is then that value divided by the
scale, rounded onto the element grid.  Round-to-nearest-even is required; over-range
values are either clamped to the largest normal value or turned into an infinity or a
NaN, and an implementation has to offer both.

The reference package does the same arithmetic in PyTorch on 32-bit floats.  Here it is
done with Fractions, so the only rounding is the rounding the format itself calls for.
"""
from fractions import Fraction

import aim_mac as m

SATURATE, OVERFLOW = 1, 2          # the two modes, numbered as in the device config
E8M0_MIN, E8M0_MAX = -127, 127     # the shared scale's exponent range


def floor_log2(value):
    """The largest n with 2**n <= value, for a positive Fraction."""
    if value <= 0:
        raise ValueError("floor_log2 needs a positive value")
    n = value.numerator.bit_length() - value.denominator.bit_length()
    while Fraction(2) ** n > value:
        n -= 1
    while Fraction(2) ** (n + 1) <= value:
        n += 1
    return n


def max_exponent(fmt):
    """The exponent of the largest power of two the element type can hold."""
    if fmt.exponent_bits == 0:
        return 0
    top = (1 << fmt.exponent_bits) - 1 - fmt.bias
    if fmt.has_inf:
        top -= 1                              # the all-ones exponent is Inf and NaN
    return top


def max_normal(fmt):
    """The largest finite value, which is what the saturating mode clamps to."""
    if fmt.exponent_bits == 0:
        return Fraction((1 << fmt.mantissa_bits) - 1, 1 << m.INT8_FRAC_BITS)
    top = max_exponent(fmt)
    if fmt.has_inf:
        significand = (1 << fmt.mantissa_bits) - 1
    elif fmt.has_nan:
        significand = (1 << fmt.mantissa_bits) - 2   # the all-ones mantissa is NaN
    else:
        significand = (1 << fmt.mantissa_bits) - 1
    return (Fraction(significand, 1 << fmt.mantissa_bits) + 1) * Fraction(2) ** top


def encode(value, fmt, mode=SATURATE):
    """The element code nearest to `value`, ties to even."""
    if value == 0:
        return 0
    sign = 1 if value < 0 else 0
    magnitude = abs(Fraction(value))
    limit = max_normal(fmt)

    if magnitude > limit:
        if mode == SATURATE:
            magnitude = limit
        elif fmt.has_inf:
            return (sign << (fmt.width - 1)) | (((1 << fmt.exponent_bits) - 1)
                                                << fmt.mantissa_bits)
        elif fmt.has_nan:
            return (sign << (fmt.width - 1)) | ((1 << (fmt.width - 1)) - 1)
        else:
            magnitude = limit            # no Inf and no NaN: clamping is all there is

    if fmt.exponent_bits == 0:
        step = Fraction(1, 1 << m.INT8_FRAC_BITS)
    else:
        e = max(floor_log2(magnitude), 1 - fmt.bias)
        step = Fraction(2) ** (e - fmt.mantissa_bits)

    units = magnitude / step
    low = int(units)                      # Fraction floor for a positive value
    frac = units - low
    if frac > Fraction(1, 2) or (frac == Fraction(1, 2) and low % 2):
        low += 1
    quantised = low * step

    # Rounding up can cross into the next binade, where the step is twice as wide.
    if fmt.exponent_bits and quantised > 0:
        e2 = floor_log2(quantised)
        if e2 > max(floor_log2(magnitude), 1 - fmt.bias):
            step = Fraction(2) ** (e2 - fmt.mantissa_bits)
            quantised = round(quantised / step) * step

    if quantised > limit:
        quantised = limit

    # Rounding can land on zero when the value is below half the smallest step.  The
    # OCP specification says a value smaller than the smallest subnormal becomes zero.
    if quantised == 0:
        return 0 if fmt.exponent_bits == 0 else sign << (fmt.width - 1)

    # Walk the stored fields back out of the value.
    if fmt.exponent_bits == 0:
        units = int(quantised * (1 << m.INT8_FRAC_BITS))
        return (-units if sign else units) & ((1 << fmt.width) - 1)
    e = max(floor_log2(quantised), 1 - fmt.bias)
    significand = int(quantised / Fraction(2) ** (e - fmt.mantissa_bits))
    if significand >> fmt.mantissa_bits:                # normal
        exp_field = e + fmt.bias
        man_field = significand & ((1 << fmt.mantissa_bits) - 1)
    else:                                               # subnormal
        exp_field, man_field = 0, significand
    return (sign << (fmt.width - 1)) | (exp_field << fmt.mantissa_bits) | man_field


def quantize_block(values, fmt, mode=SATURATE):
    """One block: returns (scale exponent, element codes).

    The scale is a power of two, so only its exponent is kept -- that is what the E8M0
    shared scale stores and why applying it later is a shift and not a multiply."""
    values = [Fraction(v) for v in values]
    peak = max((abs(v) for v in values), default=Fraction(0))
    if peak == 0:
        return 0, [0] * len(values)
    scale_exp = floor_log2(peak) - max_exponent(fmt)
    scale_exp = max(E8M0_MIN, min(E8M0_MAX, scale_exp))
    unit = Fraction(2) ** scale_exp
    return scale_exp, [encode(v / unit, fmt, mode) for v in values]


def dequantize_block(scale_exp, codes, fmt):
    """The values the block stands for."""
    unit = Fraction(2) ** scale_exp
    out = []
    for c in codes:
        v = m.decode(c, fmt)
        out.append(v if isinstance(v, str) else v * unit)
    return out


# --- NVFP4 ------------------------------------------------------------------
#
# NVFP4 is not an OCP microscaling format and the rules above do not reach it.
# An element's value is `q(E2M1) x b(E4M3) x g(binary32)`: the block scale is itself a
# floating-point number rather than a power of two, the block is 16 elements rather than
# 32, and there is a second scale that covers a whole tensor.  So the scale is applied
# by a multiplication and not by a shift, which is why these are separate functions and
# why `bank_mac`'s scale_log2 cannot carry them.
#
# The conversion that consumes them is the one in assumption_c.convert_code: the PNM
# core applies both scales and stores BF16, and the AiM compute unit never sees an NVFP4
# element.  The rounding below therefore has to match that conversion step for step, so
# each stage takes the ROUNDED output of the stage before it as its input.
#
# Source of the recipe: NVIDIA's NVFP4 description, as reported in
# NVIDIA's own description.  Scope is the 1D block of
# 16 consecutive elements along the dot product, both operands.

import assumption_c as ac

NVFP4_BLOCK = 16          # elements sharing one E4M3 scale
NVFP4_ELEMENT_MAX = 6     # the largest value E2M1 represents
E4M3_MAX = 448            # the largest normal value E4M3 represents


def _fp32(value):
    """A rational rounded to binary32: its bit pattern and its exact value.

    The round trip through a Python float is exact -- every binary32 value is a
    binary64 value -- so the only rounding here is the one binary32 itself calls for."""
    bits = ac.ieee_bits(Fraction(value), 24)
    return bits, Fraction(ac.fp32(bits))


def quantize_tensor_nvfp4(values, mode=SATURATE):
    """One tensor: returns (binary32 bit pattern of the tensor scale, blocks).

    Each block is (E4M3 scale code, element codes).  The tensor scale is chosen so that
    the tensor's largest magnitude lands on the largest block scale E4M3 can hold times
    the largest element E2M1 can hold; the returned bit pattern is the factor the
    conversion MULTIPLIES by, which is the reciprocal of that choice.  It is what
    assumption_c.convert_code takes as its global_bits."""
    values = [Fraction(v) for v in values]
    e4m3, e2m1 = m.FORMATS["E4M3"], m.FORMATS["E2M1"]
    chunks = [values[off:off + NVFP4_BLOCK]
              for off in range(0, len(values), NVFP4_BLOCK)]
    peak = max((abs(v) for v in values), default=Fraction(0))
    if peak == 0:
        return _fp32(Fraction(1))[0], [(0, [0] * len(c)) for c in chunks]

    # The tensor scale, rounded to binary32 before anything else uses it.
    _, encode_scale = _fp32(Fraction(NVFP4_ELEMENT_MAX * E4M3_MAX) / peak)
    global_bits, _ = _fp32(1 / encode_scale)

    blocks = []
    for chunk in chunks:
        top = max(abs(v) for v in chunk)
        scale_code = encode(top * encode_scale / NVFP4_ELEMENT_MAX, e4m3, mode)
        scale = m.decode(scale_code, e4m3)
        # A block far below the tensor's peak can have its scale round to zero, and
        # then no element of it survives.  E4M3's smallest subnormal is 2**-9.
        if scale == 0:
            blocks.append((0, [0] * len(chunk)))
            continue
        blocks.append((scale_code,
                       [encode(v * encode_scale / scale, e2m1, mode) for v in chunk]))
    return global_bits, blocks


def dequantize_tensor_nvfp4(global_bits, blocks):
    """The values the blocks stand for."""
    e4m3, e2m1 = m.FORMATS["E4M3"], m.FORMATS["E2M1"]
    tensor_scale = Fraction(ac.fp32(global_bits))
    out = []
    for scale_code, codes in blocks:
        scale = m.decode(scale_code, e4m3)
        for code in codes:
            out.append(m.decode(code, e2m1) * scale * tensor_scale)
    return out
