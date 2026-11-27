#!/usr/bin/env python3
"""Checks for the compute unit model, done with rational arithmetic.

Nothing here uses floating point, so a failure is a fault in the
model and not a rounding artefact of the test.  Two kinds of check:

  * the element data types decode to the values the OCP specification tabulates;
  * the model's result is exactly the sum of the terms the model says survive, so the
    difference from the exact dot product is attributable to named truncation points
    rather than to a mistake.

  usage: python3 test_aim_mac.py
"""
from fractions import Fraction
import sys

import aim_mac as m

FAILED = []


def check(name, got, want):
    if got == want:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}: got {got}, want {want}")
        FAILED.append(name)


print("1. Comparison against the values tabulated in the OCP specification")
e4, e5 = m.FORMATS["E4M3"], m.FORMATS["E5M2"]
check("E4M3 max normal 448", m.decode(0x7E, e4), Fraction(448))
check("E4M3 min normal 2^-6", m.decode(0x08, e4), Fraction(1, 64))
check("E4M3 min subnormal 2^-9", m.decode(0x01, e4), Fraction(1, 512))
check("E4M3 has NaN, no Inf", (m.decode(0x7F, e4), e4.has_inf), (m.NAN, False))
check("E5M2 max normal 57344", m.decode(0x7B, e5), Fraction(57344))
check("E5M2 min normal 2^-14", m.decode(0x04, e5), Fraction(1, 1 << 14))
check("E5M2 min subnormal 2^-16", m.decode(0x01, e5), Fraction(1, 1 << 16))
check("E5M2 Inf", m.decode(0x7C, e5), m.POS_INF)
check("E2M1 largest value 6", m.decode(0x07, m.FORMATS["E2M1"]), Fraction(6))
int8 = m.FORMATS["INT8"]
for code, want in [(0x01, Fraction(1, 64)), (0x40, Fraction(1)),
                   (0x7F, Fraction(127, 64)), (0x80, Fraction(-2)),
                   (0x81, Fraction(-127, 64)), (0xC0, Fraction(-1)),
                   (0xFF, Fraction(-1, 64))]:
    check(f"MXINT8 {code:#04x} is two's complement Q1.6", m.decode(code, int8), want)
check("dot product that includes a negative MXINT8 product",
      m.to_fraction(m.bank_mac([0x40, 0xC0, 0x01],
                               [0x40, 0x40, 0x40], int8)), Fraction(1, 64))
check("MXINT8 block scale applied",
      m.to_fraction(m.bank_mac([0xC0], [0x40], int8, scale_log2=3)), Fraction(-8))

print("\n2. With nothing to truncate, the result is exact")
one = 0x38                                     # 1.0 in E4M3
for n in (1, 2, 4, 8, 16):
    a = [one] * n
    check(f"{n} elements, all 1.0",
          m.to_fraction(m.bank_mac(a, a, e4)), m.exact_dot(a, a, e4))

print("\n3. The shared scale is a shift, not a multiplication")
a = [one] * 16
base = m.to_fraction(m.bank_mac(a, a, e4))
for k in (-8, -1, 0, 3, 12):
    check(f"scale 2^{k}",
          m.to_fraction(m.bank_mac(a, a, e4, scale_log2=k)),
          base * Fraction(2) ** k)

print("\n4. The alignment group boundary changes which terms survive")
# Place sixteen large terms and sixteen small ones.  Aligned as one group, the small
# terms fall below the exponent of the large ones and vanish; aligned as two groups of
# sixteen, the small group aligns to its own maximum and survives.  That is how the
# group boundary acts.
big, small = 0x7E, 0x01                        # 448 and 2^-9 in E4M3
mixed = [big] * 16 + [small] * 16
one_group = m._pass_sum(mixed, mixed, e4, m.UnitSpec(lanes=32))
half_a = m._pass_sum(mixed[:16], mixed[:16], e4, m.UnitSpec())
half_b = m._pass_sum(mixed[16:], mixed[16:], e4, m.UnitSpec())
print(f"  one group of 32      : {m.to_fraction(one_group)}")
print(f"  two groups of 16     : {m.to_fraction(half_a)} + {m.to_fraction(half_b)}")
check("in one group every small term vanishes",
      m.to_fraction(one_group), m.to_fraction(half_a))
check("in two groups the small terms survive", m.to_fraction(half_b) > 0, True)

# Whether the surviving amount reaches the final result follows from the accumulator
# width.  At the default width the difference between the two groups is absorbed again
# during accumulation.
wide_acc = m.UnitSpec(acc_mantissa_bits=64)
check("at the default accumulator width the difference is absorbed",
      m.to_fraction(m.bank_mac(mixed, mixed, e4))
      == m.to_fraction(m.bank_mac(mixed, mixed, e4, m.UnitSpec(lanes=32))), True)
check("a wider accumulator keeps the difference",
      m.to_fraction(m.bank_mac(mixed, mixed, e4, wide_acc))
      != m.to_fraction(m.bank_mac(mixed, mixed, e4,
                                  m.UnitSpec(lanes=32, acc_mantissa_bits=64))), True)

print("\n5. The model result is the exact sum of the terms the model keeps")
# Placing each term of one group into the field under the same rules as the model and
# adding them has to give the model output.  The comparison is on values, not on
# representations.
spec = m.UnitSpec()
for codes in ([one] * 16, mixed, [0x30, 0x38, 0x3C, 0x01] * 4):
    got = m.to_fraction(m._pass_sum(codes, codes, e4, spec))
    prods = []
    for c in codes:
        s, mm, ee = m._split(c, e4)
        prods.append((mm * mm, ee + ee))
    ex_max = max(e for p, e in prods if p != 0)
    base = ex_max - spec.tree_mantissa_bits
    hand = 0
    for p, e in prods:
        if p == 0:
            continue
        if e >= base:
            hand += p << (e - base)
        else:
            hand += abs(p) >> (base - e)
    check(f"the group sum equals the hand computation ({codes[:2]}...)",
          got, Fraction(hand) * Fraction(2) ** base)

print("\n6. The sum across banks and channels depends on the addition order")
# Narrow the accumulator until the rounding is visible, then change the order.  Floating
# point addition is not associative, so the order in which banks and channels are summed
# can change the result.
narrow = m.UnitSpec(acc_mantissa_bits=4)
parts = [(1, 0), (1, 0), (1, 4)]               # 1 + 1 + 16
forward = m.to_fraction(m.combine(parts, narrow))
backward = m.to_fraction(m.combine(list(reversed(parts)), narrow))
print(f"  narrow accumulator, front to back: {forward}")
print(f"  narrow accumulator, back to front: {backward}")
check("with a narrow accumulator the order changes the result", forward != backward, True)
check("at the default accumulator width this example is order independent",
      m.to_fraction(m.combine(parts)) == m.to_fraction(m.combine(list(reversed(parts)))),
      True)

print()
if FAILED:
    print(f"{len(FAILED)} checks failed: {', '.join(FAILED)}")
    sys.exit(1)
print("all checks passed")
