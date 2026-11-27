#!/usr/bin/env python3
"""The distance measures a vector search needs, written as the one operation the AiM
unit has.

The unit multiplies element pairs and sums them.  Nothing else.  So the question for
every distance measure is whether it can be brought into that shape without changing
the unit, and the answer for the three measures a vector index uses is yes: the inner
product is already that shape, the cosine distance becomes it once both operands are
scaled to unit length, and the Euclidean distance becomes it once the square is
expanded.  The page score of a query-aware sparse attention does too, by way of the
identity max(a, b) = (a + b)/2 + |a - b|/2.

The functions below come in pairs.  One computes the measure the way its definition
reads, which is the reference; the other computes it out of a dot product, which is
what the device can do.  The tests compare the two over rationals, where there is no
rounding to hide behind, so a difference means the transform is wrong.

The second half of the file does the same transforms on the unit's own arithmetic, by
way of bank_mac, so that the value the device would produce can be compared with the
value the definition asks for.  Time is not modelled here and never was; that is the
simulator's side.
"""
from fractions import Fraction
from math import isqrt

import aim_mac as m
import mx_codec as c

BF16 = m.FORMATS["BF16"]


# ---------------------------------------------------------------- the transforms

def inner_product(a, b):
    """The reference dot product, with no rounding anywhere."""
    if len(a) != len(b):
        raise ValueError("the two operands have different lengths")
    return sum((Fraction(x) * Fraction(y) for x, y in zip(a, b)), Fraction(0))


def squared_norm(v):
    return inner_product(v, v)


def exact_sqrt(value):
    """The square root when it is rational, and None when it is not.  Used to build
    test vectors whose length is rational, so that a normalised vector can be compared
    exactly rather than to a tolerance."""
    value = Fraction(value)
    if value < 0:
        return None
    n, d = isqrt(value.numerator), isqrt(value.denominator)
    root = Fraction(n, d)
    return root if root * root == value else None


# Euclidean.  sum (q_i - v_i)^2 expands to |q|^2 + |v|^2 - 2 (q . v).  The index holds
# |v|^2 beside each vector, the search computes |q|^2 once, and the -2 is folded into
# the query so that what the unit returns is already the term the sum needs.

def l2_direct(q, v):
    return sum((((Fraction(x) - Fraction(y)) ** 2) for x, y in zip(q, v)), Fraction(0))


def scale_query_for_l2(q):
    return [Fraction(-2) * Fraction(x) for x in q]


def l2_from_dot(q_squared_norm, v_squared_norm, dot_of_scaled_query):
    """dot_of_scaled_query is (-2q) . v, which is what the unit returns once the query
    has been scaled.  v_squared_norm is the term the bias load puts in the accumulator."""
    return Fraction(q_squared_norm) + Fraction(v_squared_norm) + Fraction(dot_of_scaled_query)


# Cosine.  1 - (q . v) / (|q| |v|).  Scaling both operands to unit length at load time
# and at query time leaves 1 - (q . v), and the subtraction from one is a scalar the
# host does.

def normalise(v):
    length = exact_sqrt(squared_norm(v))
    if length is None:
        raise ValueError("this vector's length is not rational -- see normalise_inexact")
    if length == 0:
        raise ValueError("the zero vector has no direction")
    return [Fraction(x) / length for x in v]


def cosine_direct(q, v):
    lq, lv = exact_sqrt(squared_norm(q)), exact_sqrt(squared_norm(v))
    if lq is None or lv is None:
        raise ValueError("a length is not rational -- see the tolerance check instead")
    return Fraction(1) - inner_product(q, v) / (lq * lv)


def cosine_from_dot(dot_of_normalised):
    return Fraction(1) - Fraction(dot_of_normalised)


# The page score of a query-aware sparse attention.  Per element it takes whichever of
# the two products is larger, which the unit cannot do; max(a, b) = (a+b)/2 + |a-b|/2
# turns the pair of bounds into a centre and a half-width, and because the upper bound
# is never below the lower one the second term is |q_i| times the half-width.  Two dot
# products, and both operands of each are known before the query arrives or are a
# per-query host computation.

def page_bounds(keys):
    """Element-wise lowest and highest value over the keys of one page."""
    if not keys:
        raise ValueError("an empty page has no bounds")
    width = len(keys[0])
    lo = [min(Fraction(k[i]) for k in keys) for i in range(width)]
    hi = [max(Fraction(k[i]) for k in keys) for i in range(width)]
    return lo, hi


def page_score_direct(q, lo, hi):
    return sum((max(Fraction(x) * Fraction(a), Fraction(x) * Fraction(b))
                for x, a, b in zip(q, lo, hi)), Fraction(0))


def page_centre_radius(lo, hi):
    centre = [(Fraction(a) + Fraction(b)) / 2 for a, b in zip(lo, hi)]
    radius = [(Fraction(b) - Fraction(a)) / 2 for a, b in zip(lo, hi)]
    return centre, radius


def page_score_from_dots(dot_with_centre, dot_of_absolute_query_with_radius):
    return Fraction(dot_with_centre) + Fraction(dot_of_absolute_query_with_radius)


def absolute(q):
    return [abs(Fraction(x)) for x in q]


# ------------------------------------------------- the same thing on the unit itself

def encode_vector(values, fmt=BF16, mode=c.SATURATE):
    return [c.encode(Fraction(v), fmt, mode) for v in values]


def decode_vector(codes, fmt=BF16):
    return [m.decode(code, fmt) for code in codes]


def scale_codes_for_l2(codes, fmt=BF16):
    """The query, times -2.  A power of two times a finite value only moves the
    exponent, so this re-encoding is exact unless it leaves the format's range; the
    test checks that over every code the format has."""
    return [c.encode(Fraction(-2) * m.decode(code, fmt), fmt) for code in codes]


def pim_dot(a_codes, b_codes, fmt=BF16, spec=m.UnitSpec()):
    """What one bank returns: lanes at a time, through the tree, into the two
    accumulators.  Returns (significand, exponent)."""
    return m.bank_mac(a_codes, b_codes, fmt, spec)


def pim_l2(scaled_query_codes, v_codes, v_squared_norm_code,
           fmt=BF16, spec=m.UnitSpec()):
    """The Euclidean term the device produces: the bias load puts |v|^2 in the
    accumulator first, then the products land on top of it.  The query's own squared
    norm is a scalar the host adds afterwards and is not part of this."""
    bias = m._split(v_squared_norm_code, fmt)
    bias_term = (-bias[1] if bias[0] else bias[1], bias[2])
    return m.combine([bias_term, pim_dot(scaled_query_codes, v_codes, fmt, spec)], spec)


def pim_page_score(query_codes, absolute_query_codes, centre_codes, radius_codes,
                   fmt=BF16, spec=m.UnitSpec()):
    """Two dot products read out of the accumulators and summed in that order."""
    return m.combine([pim_dot(query_codes, centre_codes, fmt, spec),
                      pim_dot(absolute_query_codes, radius_codes, fmt, spec)], spec)


# ----------------------------------- the other way of putting a Euclidean distance on
# the unit

# The PIMVerse implementation does not expand the square.  It asks the unit for the
# elementwise absolute difference, which lands back in a bank as a stored element, and
# then asks it to square those stored values and sum them.  The two shapes compute the
# same distance and differ in two ways that matter.
#
#   Commands.  The difference is formed in the addressed bank, so a vector is a sequence
#   of its own rather than one lane of a batch, and the query has to move into the
#   global buffer once per element column instead of once per query.
#
#   Significant digits.  The expanded form adds |q|^2 and |v|^2 and subtracts 2(q.v).
#   For two close vectors those three terms are each far larger than their sum, so the
#   leading digits cancel and what is left is carried by the low end of the accumulator.
#   The difference form never forms them: its operands are differences, which are small
#   exactly when the vectors are close.

def l2_differences(q, v):
    """The elementwise differences, as the unit would store them before squaring."""
    return [Fraction(x) - Fraction(y) for x, y in zip(q, v)]


def encode_differences(q_codes, v_codes, fmt=BF16, mode=c.SATURATE):
    """What the unit writes back: |a - b| per element, rounded to the element format
    because it is stored in a bank like any other element."""
    return [c.encode(abs(m.decode(a, fmt) - m.decode(b, fmt)), fmt, mode)
            for a, b in zip(q_codes, v_codes)]


def pim_l2_differences(q_codes, v_codes, fmt=BF16, spec=m.UnitSpec()):
    """The Euclidean distance the difference mapping produces: the stored differences,
    squared and summed through the same tree and the same two accumulators."""
    differences = encode_differences(q_codes, v_codes, fmt)
    return pim_dot(differences, differences, fmt, spec)


def relative_error(got, want):
    """How far a computed distance is from the distance the stored elements define.
    Both arguments are Fractions; the reference is the one with no rounding after the
    elements were stored, so what this measures is the arithmetic and not the format."""
    want = Fraction(want)
    if want == 0:
        return abs(Fraction(got))
    return abs(Fraction(got) - want) / abs(want)


# ------------------------------------------------------------- embedding lookup

# The pooling an embedding lookup performs: the vectors a list of indices names, added
# element by element.  On the unit that is the element-wise addition command, which
# addresses a bank group, so the gathered vectors are written into the banks of one bank
# group and one command reduces them; the partial sums are reduced the same way, which
# makes the additions a tree whose fan-in is the number of banks in a bank group.
#
# Where the rounding is.  Every operand and every result is a stored element, so each
# level of the tree rounds its sum to the element format.  One command is one rounding:
# what it computes inside the bank group is not modelled, and the favourable reading is
# taken -- the group's values are summed and the sum rounded once.

def pool_direct(vectors):
    """The reference: the element-wise sum with no rounding anywhere."""
    width = len(vectors[0])
    return [sum((Fraction(v[i]) for v in vectors), Fraction(0)) for i in range(width)]


def pim_pool(code_vectors, fan_in, fmt=BF16, mode=c.SATURATE):
    """The pooled vector the unit produces, as stored codes.  `fan_in` is the number of
    banks one element-wise addition command covers."""
    level = [list(v) for v in code_vectors]
    while len(level) > 1:
        nxt = []
        for base in range(0, len(level), fan_in):
            group = level[base:base + fan_in]
            summed = []
            for i in range(len(group[0])):
                total = sum((m.decode(v[i], fmt) for v in group), Fraction(0))
                summed.append(c.encode(total, fmt, mode))
            nxt.append(summed)
        level = nxt
    return level[0]


def relative_l2(got, want):
    """The relative L2 error of a vector against its reference."""
    error = sum(((Fraction(a) - Fraction(b)) ** 2 for a, b in zip(got, want)), Fraction(0))
    norm = sum((Fraction(b) ** 2 for b in want), Fraction(0))
    if norm == 0:
        return Fraction(0)
    return _rational_sqrt_upper(error / norm)


def _rational_sqrt_upper(value, digits=12):
    """A decimal approximation of a square root, for reporting only."""
    value = Fraction(value)
    if value <= 0:
        return Fraction(0)
    scale = 10 ** digits
    root = isqrt(int(value * scale * scale))
    return Fraction(root, scale)
