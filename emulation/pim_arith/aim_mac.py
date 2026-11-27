#!/usr/bin/env python3
"""The AiM compute unit's arithmetic, reproduced so that results can be compared.

The simulator says how long things take; this says what the result
is.  Accuracy is the output, and reproducing the hardware's order of operations is how
it is produced -- the OCP microscaling specification leaves the internal precision and
the order of operations to the implementation, so the order is the thing that has to be
modelled.

Where the structure comes from.  The AiM paper describes, per bank, sixteen multipliers,
a four-stage sixteen-input adder tree that first finds the largest exponent among the
products and shifts the others onto it, and two accumulators that take the tree's output
in turn.  Normalisation and rounding happen once, in the accumulator, not in the tree.
Those are the facts the numbers below come from; everything not in that paper is a
parameter of UnitSpec with its default marked.

What this module does NOT do: it does not model time, and it does not read the device
configuration file.  The element format is passed in.
"""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class ElementFormat:
    """One element data type.  mantissa_bits excludes the implicit leading bit."""
    name: str
    exponent_bits: int
    mantissa_bits: int
    has_inf: bool
    has_nan: bool

    @property
    def width(self):
        return 1 + self.exponent_bits + self.mantissa_bits

    @property
    def bias(self):
        return (1 << (self.exponent_bits - 1)) - 1 if self.exponent_bits else 0


# The element data types of the OCP microscaling specification, plus the device's own.
FORMATS = {
    "BF16":  ElementFormat("BF16", 8, 7, True, True),
    "E4M3":  ElementFormat("E4M3", 4, 3, False, True),
    "E5M2":  ElementFormat("E5M2", 5, 2, True, True),
    "E2M3":  ElementFormat("E2M3", 2, 3, False, False),
    "E3M2":  ElementFormat("E3M2", 3, 2, False, False),
    "E2M1":  ElementFormat("E2M1", 2, 1, False, False),
    "INT8":  ElementFormat("INT8", 0, 7, False, False),  # 7 data bits; Q1.6 below
}
INT8_FRAC_BITS = 6  # MXINT8 stores a signed two's-complement Q1.6 element.


def from_fields(exponent_bits, mantissa_bits):
    """The element data type with those field widths.

    The device configuration file says how the element's bits are
    divided, not which format it is, and the generator carries those two widths into
    the guest header.  Taking the format from them rather than from a name passed on
    the command line is what keeps the configuration and the arithmetic run on it from
    describing two different formats.  The pair identifies the type on its own: no two
    of the types above divide their bits the same way.

    Whether the type has an infinity and whether it has a NaN are not in the
    configuration file, because they are properties of the specification's type and not
    choices an implementation makes -- which is why this resolves to one of the types
    above instead of building a new one."""
    for fmt in FORMATS.values():
        if (fmt.exponent_bits, fmt.mantissa_bits) == (exponent_bits, mantissa_bits):
            return fmt
    raise ValueError(f"no element data type has {exponent_bits} exponent bits and "
                     f"{mantissa_bits} mantissa bits")


@dataclass(frozen=True)
class UnitSpec:
    """The compute unit.  Each field says where its default comes from."""
    lanes: int = 16              # AiM paper: one multiplier per element of a column access
    tree_mantissa_bits: int = 23  # AiM paper: the tree carries the mantissa widened to 23
    accumulators: int = 2        # AiM paper: two, taking the tree's output in turn
    acc_mantissa_bits: int = 24  # no public source; set by a separate decision
    round_to_nearest_even: bool = True   # OCP specification requires this mode


NAN = "NaN"
POS_INF = "+Inf"
NEG_INF = "-Inf"


def decode(code, fmt):
    """Turn a stored element into either a Fraction or one of the special values."""
    sign = (code >> (fmt.width - 1)) & 1
    if fmt.exponent_bits == 0:                      # an integer element type
        signed = code - (1 << fmt.width) if sign else code
        return Fraction(signed, 1 << INT8_FRAC_BITS)

    exp_field = (code >> fmt.mantissa_bits) & ((1 << fmt.exponent_bits) - 1)
    man_field = code & ((1 << fmt.mantissa_bits) - 1)
    all_ones = (1 << fmt.exponent_bits) - 1

    if exp_field == all_ones:
        # The OCP FP8 specification reserves different amounts here for the two types.
        # E5M2 keeps the IEEE arrangement: an all-zero mantissa is an infinity and any
        # other mantissa is a NaN.  E4M3 has no infinity and reserves only the all-ones
        # mantissa for NaN, which is why its largest normal value (448) lives in this
        # same exponent field.
        if fmt.has_inf:
            if man_field == 0:
                return NEG_INF if sign else POS_INF
            if fmt.has_nan:
                return NAN
        elif fmt.has_nan and man_field == (1 << fmt.mantissa_bits) - 1:
            return NAN

    if exp_field == 0:                              # subnormal, no implicit bit
        significand, exponent = man_field, 1 - fmt.bias
    else:
        significand = man_field | (1 << fmt.mantissa_bits)
        exponent = exp_field - fmt.bias

    value = Fraction(significand, 1 << fmt.mantissa_bits) * Fraction(2) ** exponent
    return -value if sign else value


def _split(code, fmt):
    """The fields the multiplier sees: sign, an integer significand, and an exponent
    such that the value is sign * significand * 2**exponent."""
    sign = (code >> (fmt.width - 1)) & 1
    if fmt.exponent_bits == 0:
        signed = code - (1 << fmt.width) if sign else code
        return sign, abs(signed), -INT8_FRAC_BITS

    exp_field = (code >> fmt.mantissa_bits) & ((1 << fmt.exponent_bits) - 1)
    man_field = code & ((1 << fmt.mantissa_bits) - 1)
    if exp_field == 0:
        return sign, man_field, 1 - fmt.bias - fmt.mantissa_bits
    return (sign, man_field | (1 << fmt.mantissa_bits),
            exp_field - fmt.bias - fmt.mantissa_bits)


def _pass_sum(a_codes, b_codes, fmt, spec):
    """One pass of the adder tree: multiply, align every product into the tree's field,
    and add.  Returns (signed integer, exponent).

    The field reaches tree_mantissa_bits below the largest exponent in this pass.  A
    product that sits inside that reach is placed exactly; one that sits below it keeps
    only the part that reaches in, and a product entirely below it contributes nothing.
    That is where precision is lost, and the group the largest exponent is taken over is
    one pass, so the number of lanes decides it."""
    products = []
    for a, b in zip(a_codes, b_codes):
        sa, ma, ea = _split(a, fmt)
        sb, mb, eb = _split(b, fmt)
        products.append(((-1) ** (sa ^ sb) * ma * mb, ea + eb))

    non_zero = [e for m, e in products if m != 0]
    if not non_zero:
        return 0, 0
    ex_max = max(non_zero)
    base = ex_max - spec.tree_mantissa_bits

    total = 0
    for m, e in products:
        if m == 0:
            continue
        if e >= base:
            total += m << (e - base)
        else:
            # Truncate the magnitude, not the two's complement value, so that a
            # negative product loses its low bits the same way a positive one does.
            shift = base - e
            magnitude = abs(m) >> shift
            total += -magnitude if m < 0 else magnitude
    return total, base


def _round_to_width(significand, exponent, width, to_nearest_even):
    """Bring a significand down to `width` bits, which is what the accumulator does
    once per addition."""
    if significand == 0:
        return 0, exponent
    sign = -1 if significand < 0 else 1
    magnitude = abs(significand)
    excess = magnitude.bit_length() - width
    if excess <= 0:
        return significand, exponent
    if to_nearest_even:
        dropped = magnitude & ((1 << excess) - 1)
        magnitude >>= excess
        half = 1 << (excess - 1)
        if dropped > half or (dropped == half and magnitude & 1):
            magnitude += 1
    else:
        magnitude >>= excess
    return sign * magnitude, exponent + excess


def _add(acc, term, spec):
    """Add one tree output into an accumulator.

    Both operands are brought onto the smaller of the two exponents, which is exact,
    and the sum is then rounded to the accumulator's width.  Aligning onto the smaller
    exponent rather than the larger one is what makes the accumulator's width mean
    something: a term far below the accumulator's current value survives if the width
    reaches down to it and is lost if it does not.  Aligning onto the larger exponent
    would throw the term away no matter how wide the accumulator was."""
    (am, ae), (tm, te) = acc, term
    width = spec.acc_mantissa_bits
    if am == 0:
        return _round_to_width(tm, te, width, spec.round_to_nearest_even)
    if tm == 0:
        return acc
    exponent = min(ae, te)
    total = (am << (ae - exponent)) + (tm << (te - exponent))
    return _round_to_width(total, exponent, width, spec.round_to_nearest_even)


def bank_mac(a_codes, b_codes, fmt, spec=UnitSpec(), scale_log2=None):
    """One bank's share of a dot product.

    a_codes and b_codes are the elements this bank sees, in the order the kernel feeds
    them.  They are split into passes of spec.lanes, each pass goes through the adder
    tree, and the passes land in the accumulators in turn.  scale_log2, when given, is
    one exponent per block: the product of the two blocks' shared scales, which is a
    power of two for a microscaling format and so is applied as a shift here, at the
    accumulator's input, before anything is added.

    Returns (signed integer, exponent)."""
    if len(a_codes) != len(b_codes):
        raise ValueError("the two operands have different lengths")

    accs = [(0, 0)] * spec.accumulators
    n_passes = (len(a_codes) + spec.lanes - 1) // spec.lanes

    for p in range(n_passes):
        lo, hi = p * spec.lanes, min((p + 1) * spec.lanes, len(a_codes))
        total, exponent = _pass_sum(a_codes[lo:hi], b_codes[lo:hi], fmt, spec)
        if scale_log2 is not None:
            exponent += scale_log2[p] if isinstance(scale_log2, (list, tuple)) else scale_log2
        accs[p % spec.accumulators] = _add(accs[p % spec.accumulators],
                                           (total, exponent), spec)

    out = (0, 0)
    for acc in accs:
        out = _add(out, acc, spec)
    return out


def combine(parts, spec=UnitSpec()):
    """Sum what the banks and channels produced.  The order is the order the kernel
    reads the results in, which is why it is passed in rather than sorted."""
    out = (0, 0)
    for part in parts:
        out = _add(out, part, spec)
    return out


def to_fraction(result):
    significand, exponent = result
    return Fraction(significand) * Fraction(2) ** exponent


def exact_dot(a_codes, b_codes, fmt):
    """The dot product with no rounding anywhere, for comparison."""
    total = Fraction(0)
    for a, b in zip(a_codes, b_codes):
        va, vb = decode(a, fmt), decode(b, fmt)
        if isinstance(va, str) or isinstance(vb, str):
            raise ValueError("exact_dot does not take Inf or NaN")
        total += va * vb
    return total
