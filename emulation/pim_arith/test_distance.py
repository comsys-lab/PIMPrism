#!/usr/bin/env python3
"""The distance transforms, checked over rationals.

Every comparison here is exact.  The transforms are algebra -- expanding a square,
scaling an operand, rewriting a maximum as a centre plus a half-width -- and algebra
either holds or does not, so a difference is a defect in the transform and not rounding
noise.  The last two sections leave algebra and check the device's own arithmetic: that
scaling the query by -2 is exact in the stored format, and that what the unit returns
with the bias load in place is the Euclidean term the search needs.
"""
import random
import sys
from fractions import Fraction

import aim_mac as m
import mx_codec as c
import distance as d

FAILED = []


def check(name, got, want):
    if got == want:
        print("  ok   %s" % name)
    else:
        print("  FAIL %s\n       got  %s\n       want %s" % (name, got, want))
        FAILED.append(name)


def rational_vector(rng, n, bound=1000):
    return [Fraction(rng.randrange(-bound, bound + 1), rng.randrange(1, 17))
            for _ in range(n)]


print("1. the Euclidean distance as a dot product")
# sum (q-v)^2 == |q|^2 + |v|^2 - 2 (q.v), with the -2 folded into the query.
rng = random.Random(20261105)
for trial in range(20):
    q = rational_vector(rng, 128)
    v = rational_vector(rng, 128)
    scaled = d.scale_query_for_l2(q)
    through = d.l2_from_dot(d.squared_norm(q), d.squared_norm(v),
                            d.inner_product(scaled, v))
    check("trial %d" % trial, through, d.l2_direct(q, v))
# The folded query is the only thing the device sees differently, so check it alone.
q = [Fraction(3, 4), Fraction(-5), Fraction(0)]
check("the query is scaled by -2", d.scale_query_for_l2(q),
      [Fraction(-3, 2), Fraction(10), Fraction(0)])

print("2. the cosine distance as a dot product")
# Vectors whose length is rational, so the comparison is exact rather than to a
# tolerance: (3,4) has length 5, (5,12) has length 13, and so on.
for a, b in [([3, 4], [5, 12]), ([8, 15], [7, 24]), ([20, 21], [9, 40]),
             ([1, 2, 2], [2, 3, 6]), ([2, 3, 6], [1, 4, 8])]:
    through = d.cosine_from_dot(d.inner_product(d.normalise(a), d.normalise(b)))
    check("%s and %s" % (a, b), through, d.cosine_direct(a, b))
check("a normalised vector has length one", d.squared_norm(d.normalise([3, 4])),
      Fraction(1))
# Scaling either operand must not move the distance -- that is what normalising buys.
check("scale invariance", d.cosine_direct([3, 4], [5, 12]),
      d.cosine_direct([30, 40], [5, 12]))

print("3. the page score as two dot products")
# max(q*lo, q*hi) summed over the elements == q.centre + |q|.radius.
for trial in range(20):
    keys = [rational_vector(rng, 64) for _ in range(16)]   # one page, 16 tokens
    q = rational_vector(rng, 64)
    lo, hi = d.page_bounds(keys)
    centre, radius = d.page_centre_radius(lo, hi)
    through = d.page_score_from_dots(d.inner_product(q, centre),
                                     d.inner_product(d.absolute(q), radius))
    check("trial %d" % trial, through, d.page_score_direct(q, lo, hi))
# The radius is never negative, which is why the second term needs only |q| and not a
# per-element choice.
lo, hi = d.page_bounds([rational_vector(rng, 32) for _ in range(16)])
_, radius = d.page_centre_radius(lo, hi)
check("the half-width is never negative", all(r >= 0 for r in radius), True)

print("4. the page score picks the same pages")
# The score is the thing selection reads, so identical scores mean identical choices.
# Checked as sets, because that is what the search uses, and as the ordering too.
for trial in range(5):
    q = rational_vector(rng, 64)
    pages = [[rational_vector(rng, 64) for _ in range(16)] for _ in range(256)]
    direct, through = [], []
    for page in pages:
        lo, hi = d.page_bounds(page)
        centre, radius = d.page_centre_radius(lo, hi)
        direct.append(d.page_score_direct(q, lo, hi))
        through.append(d.page_score_from_dots(d.inner_product(q, centre),
                                              d.inner_product(d.absolute(q), radius)))
    order_direct = sorted(range(256), key=lambda i: (-direct[i], i))
    order_through = sorted(range(256), key=lambda i: (-through[i], i))
    check("trial %d, the top 16 pages" % trial,
          set(order_through[:16]), set(order_direct[:16]))
    check("trial %d, the whole ranking" % trial, order_through, order_direct)

print("5. scaling the query by -2 is exact in the stored format")
# A power of two only moves the exponent, so re-encoding -2v must lose nothing.  Every
# code the format has is checked, not a sample.
limit = c.max_normal(d.BF16)              # the largest finite value the format holds
inexact, special, out_of_range = [], 0, 0
for code in range(1 << 16):
    value = m.decode(code, d.BF16)
    if isinstance(value, str):            # Inf and NaN are not operands here
        special += 1
        continue
    if abs(value) * 2 > limit:            # doubling would leave the format's range
        out_of_range += 1
        continue
    out = d.scale_codes_for_l2([code])[0]
    if m.decode(out, d.BF16) != Fraction(-2) * value:
        inexact.append(code)
check("every finite code that stays in range", inexact, [])
# The two sets set aside are the ones the index has to keep the query out of: the
# special values, and the top binade, whose doubling has nowhere to go.  Each is one
# exponent field across both signs, so 128 codes each way.
check("the codes set aside, and only those", (special, out_of_range), (256, 256))

print("6. what the unit returns with the bias load in place")
# Small integers, eight of them: one pass, exact products, and a tree field wide enough
# that nothing is dropped.  So the unit's value must be the exact Euclidean term.
q = [1, 2, 3, -1, -2, 2, 1, 3]
v = [2, -1, 1, 3, 2, -2, 1, 1]
v_sq = d.squared_norm(v)
scaled_codes = d.scale_codes_for_l2(d.encode_vector(q))
got = m.to_fraction(d.pim_l2(scaled_codes, d.encode_vector(v),
                             d.encode_vector([v_sq])[0]))
check("the bias plus the folded dot product", got,
      v_sq + d.inner_product(d.scale_query_for_l2(q), v))
check("the host's one addition completes the distance", d.squared_norm(q) + got,
      d.l2_direct(q, v))
# And the plain dot product, which is the inner-product measure with no transform.
check("the inner product needs no transform",
      m.to_fraction(d.pim_dot(d.encode_vector(q), d.encode_vector(v))),
      d.inner_product(q, v))
# The page score, same conditions.
lo = [-2, -1, 0, 1, -3, 2, 1, -1]
hi = [3, 1, 2, 4, -1, 3, 2, 0]
centre, radius = d.page_centre_radius(lo, hi)
got = m.to_fraction(d.pim_page_score(d.encode_vector(q), d.encode_vector(d.absolute(q)),
                                     d.encode_vector(centre), d.encode_vector(radius)))
check("two dot products summed in read order", got, d.page_score_direct(q, lo, hi))

print("7. the two ways of putting a Euclidean distance on the unit")
# Both shapes compute the same distance.  Over rationals that is algebra -- the
# difference form is the definition itself -- so what is worth checking is what each
# shape does once the elements are stored and the arithmetic is the unit's.  The
# reference is the distance the STORED elements define, so what is measured is the
# arithmetic and not the element format.
#
# The data is SIFT-like on purpose: integers 0..255 in 128 dimensions, which BF16 holds
# exactly.  Two populations, because they behave differently.  Unrelated vectors are far
# apart, so the expanded form's three terms do not cancel much.  Close vectors are what
# an index search actually compares, and there |q|^2 and |v|^2 are each thousands of
# times the distance, so their leading digits cancel and whatever the bias lost to the
# element format is left carrying the result.
SPEC = m.UnitSpec(lanes=16, acc_mantissa_bits=24)


def sift_like(rng, close):
    q = [rng.randrange(0, 256) for _ in range(128)]
    if close:
        v = [max(0, min(255, x + rng.randrange(-4, 5))) for x in q]
    else:
        v = [rng.randrange(0, 256) for _ in range(128)]
    return q, v


for close in (False, True):
    rng = random.Random(11051)
    worst_expanded = worst_exact_bias = worst_difference = Fraction(0)
    for trial in range(200):
        q, v = sift_like(rng, close)
        q_codes, v_codes = d.encode_vector(q), d.encode_vector(v)
        stored_q, stored_v = d.decode_vector(q_codes), d.decode_vector(v_codes)
        want = d.l2_direct(stored_q, stored_v)
        q_norm, v_norm = d.squared_norm(stored_q), d.squared_norm(stored_v)
        scaled = d.scale_codes_for_l2(q_codes)

        expanded = m.to_fraction(
            d.pim_l2(scaled, v_codes, d.encode_vector([v_norm])[0], spec=SPEC)) + q_norm
        # The same shape with the bias carried exactly, which is the one term the
        # element format rounds.  Separating it says whether the shape or the bias
        # register is responsible.
        exact_bias = v_norm + q_norm + m.to_fraction(
            d.pim_dot(scaled, v_codes, spec=SPEC))
        difference = m.to_fraction(d.pim_l2_differences(q_codes, v_codes, spec=SPEC))

        worst_expanded = max(worst_expanded, d.relative_error(expanded, want))
        worst_exact_bias = max(worst_exact_bias, d.relative_error(exact_bias, want))
        worst_difference = max(worst_difference, d.relative_error(difference, want))

    population = "close vectors" if close else "unrelated vectors"
    print("  %s, 200 pairs, worst relative error" % population)
    print("    expanded dot, bias in the element format : %.3e" % float(worst_expanded))
    print("    expanded dot, bias carried exactly       : %.3e" % float(worst_exact_bias))
    print("    squared differences                      : %.3e" % float(worst_difference))
    # The two claims this section exists for.
    check("%s: the squared-difference form is exact" % population,
          worst_difference, Fraction(0))
    check("%s: the expanded form is exact once the bias is" % population,
          worst_exact_bias, Fraction(0))

print("8. the pooling an embedding lookup performs")
# The sum of the vectors an index list names.  Every operand and every result is a
# stored element, so the element format rounds twice over: once when the embedding is
# stored and once at every level of the addition tree.  Separating the two says which
# one the error comes from.  The values are generated -- the published traces for this
# workload are PyTorch archives and there is no reader for them on this host -- and a
# standard normal is used because the relative error of a floating-point format does not
# depend on the scale, only on the spread.
FAN_IN = 4                 # banks in a bank group, which is what one command covers
BAG = 16

rng = random.Random(11052)
worst_stored_only = Fraction(0)
worst_with_tree = Fraction(0)
for trial in range(200):
    vectors = [[rng.gauss(0.0, 1.0) for _ in range(128)] for _ in range(BAG)]
    codes = [d.encode_vector(v) for v in vectors]
    want = d.pool_direct(vectors)
    stored_only = d.pool_direct([d.decode_vector(cv) for cv in codes])
    with_tree = d.decode_vector(d.pim_pool(codes, FAN_IN))
    worst_stored_only = max(worst_stored_only, d.relative_l2(stored_only, want))
    worst_with_tree = max(worst_with_tree, d.relative_l2(with_tree, want))

print("  bag of %d, 200 trials, worst relative L2 error against the unrounded sum" % BAG)
print("    the embeddings stored in the element format : %.4f per cent"
      % (float(worst_stored_only) * 100))
print("    and the addition tree rounding every level  : %.4f per cent"
      % (float(worst_with_tree) * 100))
# The tree can only add to what storing the embeddings already cost.
check("the addition tree does not reduce the error",
      worst_with_tree >= worst_stored_only, True)
# A pooled vector is a sum of stored elements, so with one vector there is nothing for
# the tree to round and the two have to agree.
single = d.encode_vector([rng.gauss(0.0, 1.0) for _ in range(128)])
check("a bag of one is the stored vector itself",
      d.pim_pool([single], FAN_IN), single)

print()
if FAILED:
    print("%d checks failed: %s" % (len(FAILED), ", ".join(FAILED)))
    sys.exit(1)
print("all distance transform checks passed")
