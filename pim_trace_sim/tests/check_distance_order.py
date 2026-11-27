#!/usr/bin/env python3
"""Does the host's dot product agree with the arithmetic model?

The search decides its path from distances the host computes, so the C routine that
computes them is what the trace is a record of.  The Python model in
emulation/pim_arith is the reference for the unit's order of operations.  This reads
the dump from tests/check_distance_order.c and recomputes every case with the model.

  usage: check_distance_order.py <dump>

A disagreement means the executed path was chosen with arithmetic the model does not
describe, and then the accuracy figure and the cycle figure belong to two different
computations.
"""
import pathlib
import sys
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "emulation" / "pim_arith"))

import aim_mac as m        # noqa: E402
import distance as d       # noqa: E402

LANES = 16                 # ELEMS_PER_ACCESS_ for a 16-bit element
ACC_BITS = 24


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
    dim = int(lines[0].split()[1])
    spec = m.UnitSpec(lanes=LANES, acc_mantissa_bits=ACC_BITS)

    cases = 0
    bad = []
    for line in lines[1:]:
        if not line.startswith("case"):
            continue
        parts = line.split()
        a = [int(x, 16) for x in parts[1:1 + dim]]
        b = [int(x, 16) for x in parts[1 + dim:1 + 2 * dim]]
        got = Fraction(float(parts[1 + 2 * dim]))
        want = m.to_fraction(d.pim_dot(a, b, d.BF16, spec))
        cases += 1
        if got != want:
            bad.append((cases, float(got), float(want)))

    print("%d cases compared" % cases)
    if bad:
        for case, got, want in bad[:5]:
            print("  case %d: host %r, model %r" % (case, got, want))
        print("%d mismatches" % len(bad))
        return 1
    print("operation order matches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
