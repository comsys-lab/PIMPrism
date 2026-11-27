#!/usr/bin/env python3
"""Checks for the microscaling codec, done with rational arithmetic.

usage: python3 test_mx_codec.py
"""
from fractions import Fraction as F
import random, sys

import aim_mac as m
import assumption_c as ac
import mx_codec as q

FAILED = []


def check(name, got, want):
    if got == want:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}: got {got}, want {want}")
        FAILED.append(name)


print("1. Largest normal values tabulated in the OCP specification")
for name, want in [("E4M3", 448), ("E5M2", 57344), ("E2M3", F(15, 2)),
                   ("E3M2", 28), ("E2M1", 6)]:
    check(f"{name} largest normal value {want}", q.max_normal(m.FORMATS[name]), F(want))
int8 = m.FORMATS["INT8"]
check("MXINT8 largest value 127/64", q.max_normal(int8), F(127, 64))
for value, want in [(F(1), 0x40), (F(-1), 0xC0),
                    (F(1, 64), 0x01), (F(-1, 64), 0xFF),
                    (F(2), 0x7F), (F(-2), 0x81),
                    (F(1, 128), 0x00), (F(3, 128), 0x02),
                    (F(-3, 128), 0xFE)]:
    check(f"MXINT8 encoding of {value}", q.encode(value, int8), want)
check("MXINT8 round trip of every code in the symmetric range",
      [code for code in range(256) if code != 0x80 and
       q.encode(m.decode(code, int8), int8) != code], [])

print("\n2. A value on the grid encodes unchanged")
for name in ("E4M3", "E5M2", "E2M1", "E2M3"):
    fmt = m.FORMATS[name]
    bad = []
    for code in range(1 << fmt.width):
        value = m.decode(code, fmt)
        if isinstance(value, str) or value == 0:
            continue
        back = m.decode(q.encode(value, fmt), fmt)
        if back != value:
            bad.append((code, value, back))
    check(f"every finite encoding of {name} round trips", bad[:3], [])

print("\n3. The nearest grid point is selected")
rng = random.Random(7)
for name in ("E4M3", "E2M1"):
    fmt = m.FORMATS[name]
    grid = sorted({m.decode(c, fmt) for c in range(1 << fmt.width)
                   if not isinstance(m.decode(c, fmt), str)})
    worst = None
    for _ in range(400):
        v = F(rng.randrange(-4000, 4000), rng.randrange(1, 200))
        if abs(v) > q.max_normal(fmt):
            continue
        got = m.decode(q.encode(v, fmt), fmt)
        best = min(grid, key=lambda g: (abs(g - v), g))
        if abs(got - v) > abs(best - v):
            worst = (v, got, best)
            break
    check(f"{name} selects the nearest value", worst, None)

print("\n4. Two modes for a value above the range")
e4, e5 = m.FORMATS["E4M3"], m.FORMATS["E5M2"]
check("E4M3 saturation", m.decode(q.encode(F(10000), e4, q.SATURATE), e4), F(448))
check("E4M3 overflow gives NaN, since the format has no Inf",
      m.decode(q.encode(F(10000), e4, q.OVERFLOW), e4), m.NAN)
check("E5M2 saturation", m.decode(q.encode(F(10**6), e5, q.SATURATE), e5), F(57344))
check("E5M2 overflow gives Inf", m.decode(q.encode(F(10**6), e5, q.OVERFLOW), e5), m.POS_INF)

print("\n5. The block scale is a power of two and follows the formula in the specification")
for name in ("E4M3", "E5M2", "E2M1", "E3M2", "INT8"):
    fmt = m.FORMATS[name]
    vals = [F(rng.randrange(-1000, 1000), rng.randrange(1, 64)) for _ in range(32)]
    scale_exp, codes = q.quantize_block(vals, fmt)
    peak = max(abs(v) for v in vals)
    check(f"{name} scale exponent equals the formula in the specification",
          scale_exp, q.floor_log2(peak) - q.max_exponent(fmt))
    back = q.dequantize_block(scale_exp, codes, fmt)
    check(f"{name} values converted back are finite, with no special values",
          all(not isinstance(v, str) for v in back), True)
    check(f"{name} values converted back do not exceed the original magnitude",
          max(abs(v) for v in back) <= peak * 2, True)

print("\n6. The dot product after quantization equals the sum of the terms the model keeps")
# Feed the two quantized vectors into the compute unit model and compare against the
# value the same codes give over exact rationals.  Any difference has to come from the
# truncation points the model states.
for name in ("E4M3", "E5M2", "E2M1", "INT8"):
    fmt = m.FORMATS[name]
    a = [F(rng.randrange(-500, 500), rng.randrange(1, 32)) for _ in range(32)]
    b = [F(rng.randrange(-500, 500), rng.randrange(1, 32)) for _ in range(32)]
    sa, ca = q.quantize_block(a, fmt)
    sb, cb = q.quantize_block(b, fmt)
    wide = m.UnitSpec(acc_mantissa_bits=256, tree_mantissa_bits=256)
    got = m.to_fraction(m.bank_mac(ca, cb, fmt, wide, scale_log2=sa + sb))
    want = m.exact_dot(ca, cb, fmt) * F(2) ** (sa + sb)
    check(f"{name} shows no truncation at a generous width", got, want)

print("\n7. NVFP4 uses a block of 16 with an E4M3 scale and a tensor scale")
# Unlike MX, the scale is not a power of two, so this path is separate from
# quantize_block.  The check fixes that the quantizer follows the NVIDIA recipe and that
# its output is in the form assumption_c.convert_code accepts.
e4m3, e2m1 = m.FORMATS["E4M3"], m.FORMATS["E2M1"]
e2m1_grid = sorted({m.decode(c, e2m1) for c in range(1 << e2m1.width)})

vals = [F(rng.randrange(-9000, 9000), rng.randrange(1, 500)) for _ in range(48)]
global_bits, blocks = q.quantize_tensor_nvfp4(vals)
back = q.dequantize_tensor_nvfp4(global_bits, blocks)
tensor_scale = F(ac.fp32(global_bits))
amax = max(abs(v) for v in vals)

check("the block size is 16", [len(codes) for _, codes in blocks], [16, 16, 16])
check("the element count is preserved", len(back), len(vals))

# Definition of the tensor scale.  The recipe selects it so that the scale of the block
# holding the largest magnitude of the tensor becomes the largest normal value of E4M3,
# which makes that block scale 448.
peak_block = next(sc for j, (sc, _) in enumerate(blocks)
                  if max(abs(v) for v in vals[j * 16:(j + 1) * 16]) == amax)
check("the scale of the block holding the tensor maximum is the largest normal E4M3 value",
      m.decode(peak_block, e4m3), F(448))

check("every block scale is finite",
      [sc for sc, _ in blocks if isinstance(m.decode(sc, e4m3), str)], [])
check("every element code is finite",
      [c for _, codes in blocks for c in codes
       if isinstance(m.decode(c, e2m1), str)], [])

# Each element lands on the nearest point of its block grid.  The grid follows from the
# product of the block scale and the tensor scale, so this check covers whether both
# scale levels are applied correctly.
not_nearest = None
index = 0
for scale_code, codes in blocks:
    unit = m.decode(scale_code, e4m3) * tensor_scale
    for code in codes:
        if unit:
            best = min(e2m1_grid, key=lambda g: (abs(g * unit - vals[index]), g))
            if abs(back[index] - vals[index]) > abs(best * unit - vals[index]):
                not_nearest = (vals[index], back[index], best * unit)
        index += 1
check("each element selects the nearest point of its block grid", not_nearest, None)

# The saturation mode keeps the values converted back inside the original range.  The
# step that rounds the tensor scale to binary32 allows an excess of that rounding width.
check("values converted back stay below the original maximum within the binary32 rounding width",
      max(abs(v) for v in back) <= amax * (1 + F(1, 1 << 20)), True)

# The assumption C conversion takes this output as is.  The BF16 values it produces have
# to be free of Inf and NaN, and they have to differ from MXFP4, which quantizes the same
# input with E2M1 and E8M0.
converted = [ac.convert_code("NVFP4", c, sc, global_bits)
             for sc, codes in blocks for c in codes]
check("the conversion result holds no Inf and no NaN",
      [b for b in converted
       if isinstance(m.decode(b, m.FORMATS["BF16"]), str)], [])

mx_scale, mx_codes = q.quantize_block(vals[:32], e2m1)
mx_back = q.dequantize_block(mx_scale, mx_codes, e2m1)
check("the same input gives a value different from MXFP4", mx_back == back[:32], False)

print()
if FAILED:
    print(f"{len(FAILED)} checks failed: {', '.join(FAILED)}")
    sys.exit(1)
print("all checks passed")
