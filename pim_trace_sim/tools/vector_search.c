#include "vector_search.h"

#include <math.h>
#include <string.h>

/* ---------------------------------------------------------------- the format */

/* BF16 is the element the unit multiplies: one sign bit, eight exponent bits, seven
 * stored mantissa bits.  Rounding is to nearest, ties to even, which is what the
 * microscaling specification requires of a conversion. */
uint16_t vs_bf16(double value)
{
    float f = (float)value;
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);

    uint32_t lower = bits & 0xffffu;
    uint32_t upper = bits >> 16;
    if (lower > 0x8000u || (lower == 0x8000u && (upper & 1u))) {
        upper += 1;
    }
    return (uint16_t)upper;
}

double vs_value(uint16_t code)
{
    uint32_t bits = (uint32_t)code << 16;
    float f;
    memcpy(&f, &bits, sizeof f);
    return (double)f;
}

void vs_encode(const double *values, uint16_t *codes, int n)
{
    for (int i = 0; i < n; i++) {
        codes[i] = vs_bf16(values[i]);
    }
}

/* ------------------------------------------------- the unit's order of operations */

/* The fields the multiplier sees: an integer significand and an exponent such that the
 * value is sign * significand * 2^exponent.  BF16 keeps seven mantissa bits, so a
 * normal element's significand is eight bits wide and a product's is sixteen. */
static void split_bf16(uint16_t code, int *sign, long *significand, int *exponent)
{
    int field = (code >> 7) & 0xff;
    int mantissa = code & 0x7f;
    *sign = (code >> 15) & 1;
    if (field == 0) {                    /* subnormal: no implicit leading bit */
        *significand = mantissa;
        *exponent = 1 - 127 - 7;
    } else {
        *significand = mantissa | 0x80;
        *exponent = field - 127 - 7;
    }
}

/* Round a value to the accumulator's significand width, to nearest, ties to even. */
static double round_to_accumulator(double value)
{
    if (value == 0.0 || !isfinite(value)) {
        return value;
    }
    int e = ilogb(value);
    int shift = e - (ACC_MANTISSA_BITS_ - 1);
    return ldexp(nearbyint(ldexp(value, -shift)), shift);
}

/* One pass.  The products are formed exactly, the largest product's exponent sets the
 * tree's field, every other product is aligned onto that field and loses whatever
 * falls below it -- towards zero, so a negative product loses its low bits the same
 * way a positive one does -- and the aligned terms are summed.  The field is the
 * tree's, 23 bits below the largest product's exponent, which with a 16-bit product
 * significand is the whole of that product and 23 bits more.
 *
 * Every step is exact: aligned significands reach 2^39 and sixteen of them 2^43, well
 * inside a double's 53 bits.  What is modelled is the hardware's field width, not this
 * host's arithmetic. */
static double pass_sum(const uint16_t *a, const uint16_t *b, int n)
{
    long significand[WORD_SIZE];
    int exponent[WORD_SIZE];
    int top = 0, any = 0;

    for (int i = 0; i < n; i++) {
        int sa, sb;
        long ma, mb;
        int ea, eb;
        split_bf16(a[i], &sa, &ma, &ea);
        split_bf16(b[i], &sb, &mb, &eb);
        significand[i] = (sa ^ sb) ? -(ma * mb) : (ma * mb);
        exponent[i] = ea + eb;
        if (significand[i] != 0 && (!any || exponent[i] > top)) {
            top = exponent[i];
            any = 1;
        }
    }
    if (!any) {
        return 0.0;
    }

    int base = top - 23;                 /* the tree's field */
    long total = 0;
    for (int i = 0; i < n; i++) {
        int shift = base - exponent[i];
        if (shift <= 0) {
            total += significand[i] << (-shift);
        } else if (shift < 63) {
            long magnitude = significand[i] < 0 ? -significand[i] : significand[i];
            magnitude >>= shift;
            total += significand[i] < 0 ? -magnitude : magnitude;
        }
        /* Anything further down contributes nothing to this field. */
    }
    return ldexp((double)total, base);
}

double vs_dot(const uint16_t *a, const uint16_t *b, int n)
{
    double acc[2] = {0.0, 0.0};
    int passes = (n + WORD_SIZE - 1) / WORD_SIZE;

    for (int p = 0; p < passes; p++) {
        int lo = p * WORD_SIZE;
        int len = (n - lo < WORD_SIZE) ? (n - lo) : WORD_SIZE;
        double term = pass_sum(a + lo, b + lo, len);
        acc[p % 2] = round_to_accumulator(acc[p % 2] + term);
    }
    return round_to_accumulator(acc[0] + acc[1]);
}

/* The distance the difference mapping produces.  The unit writes the elementwise
 * absolute difference back into a bank, so that value is a stored element and rounds to
 * the element format; the compute command then squares those stored values and sums
 * them through the same tree and the same two accumulators vs_dot uses.  So the host
 * follows it by rounding the differences and asking vs_dot for their self-product. */
double vs_dot_difference(const uint16_t *a, const uint16_t *b, int n)
{
    uint16_t difference[VS_MAX_DIM];
    for (int i = 0; i < n; i++) {
        difference[i] = vs_bf16(fabs(vs_value(a[i]) - vs_value(b[i])));
    }
    return vs_dot(difference, difference, n);
}

double vs_dot_exact(const uint16_t *a, const uint16_t *b, int n)
{
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        total += vs_value(a[i]) * vs_value(b[i]);
    }
    return total;
}

/* ------------------------------------------------------------- the transforms */

static double squared_norm_of_codes(const uint16_t *codes, int n)
{
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        double x = vs_value(codes[i]);
        total += x * x;
    }
    return total;
}

uint16_t vs_store_vector(enum vs_metric metric, const double *v, int dim,
                         uint16_t *codes)
{
    if (metric == VS_COSINE) {
        double length = 0.0;
        for (int i = 0; i < dim; i++) {
            length += v[i] * v[i];
        }
        length = sqrt(length);
        if (length == 0.0) {
            length = 1.0;                /* the zero vector has no direction */
        }
        for (int i = 0; i < dim; i++) {
            codes[i] = vs_bf16(v[i] / length);
        }
        return 0;                        /* the cosine path loads no bias */
    }

    vs_encode(v, codes, dim);
    if (metric == VS_EUCLIDEAN) {
        /* |v|^2 of the stored values, not of the originals: the identity has to hold
         * for the numbers the unit actually multiplies.  It is kept in the bias
         * register, so it is a BF16 value like everything else. */
        return vs_bf16(squared_norm_of_codes(codes, dim));
    }
    return 0;
}

double vs_prepare_query(enum vs_metric metric, const double *q, int dim,
                        uint16_t *codes)
{
    if (metric == VS_INNER_PRODUCT) {
        vs_encode(q, codes, dim);
        return 0.0;
    }

    if (metric == VS_COSINE) {
        double length = 0.0;
        for (int i = 0; i < dim; i++) {
            length += q[i] * q[i];
        }
        length = sqrt(length);
        if (length == 0.0) {
            length = 1.0;
        }
        for (int i = 0; i < dim; i++) {
            codes[i] = vs_bf16(q[i] / length);
        }
        return 1.0;                      /* the distance is one minus the dot product */
    }

    /* Euclidean.  Encode the query, keep |q|^2 of the encoded values, then scale by
     * -2.  Scaling by a power of two only moves the exponent, so the second encoding
     * loses nothing as long as the value stays in range. */
    vs_encode(q, codes, dim);
    double q_squared = squared_norm_of_codes(codes, dim);
    for (int i = 0; i < dim; i++) {
        codes[i] = vs_bf16(-2.0 * vs_value(codes[i]));
    }
    return q_squared;
}

double vs_finish(enum vs_metric metric, double pim_value, double query_scalar)
{
    switch (metric) {
    case VS_COSINE:
        return query_scalar - pim_value;
    case VS_EUCLIDEAN:
        return pim_value + query_scalar;
    default:
        return pim_value;
    }
}

/* ------------------------------------------------------ the device's command stream */

void vs_index_init(struct vs_index *ix, PIM_MANAGER *manager, int dim,
                   int row_base, enum vs_layout layout)
{
    memset(ix, 0, sizeof *ix);
    ix->manager = manager;
    ix->dim = dim;
    ix->cols_per_vector = dim / WORD_SIZE;
    ix->banks = NUM_BGS * NUM_BANKS;
    ix->slots_per_row = ELEM_COLS / ix->cols_per_vector;
    ix->row_base = row_base;
    ix->layout = layout;
}

int vs_index_fits(const struct vs_index *ix, long slots)
{
    long rows = (slots + ix->slots_per_row - 1) / ix->slots_per_row;
    return ix->row_base + rows <= (1L << NUM_ROW_BIT_);
}

void vs_vector_difference(struct vs_index *ix, int vector, int query_row)
{
    PIM_MANAGER *manager = ix->manager;
    int channels = manager->ch_end - manager->ch_begin;
    int bank = vector % ix->banks;
    int slot = vector / ix->banks;
    int row = ix->row_base + slot / ix->slots_per_row;
    int col_base = (slot % ix->slots_per_row) * ix->cols_per_vector;
    int bg = bank / NUM_BANKS;
    int bk = bank % NUM_BANKS;

    /* The global buffer holds one burst at a time here, because the difference is formed
     * against whatever burst is in it.  So the query moves in once per element column
     * and not once per query. */
    for (int k = 0; k < ix->cols_per_vector; k++) {
        PIMloadInputColumn(manager, query_row, k);
        ix->counts.copy_bkgb += channels;
        PIMafSingleBank(manager, bg, bk, row, col_base + k);
        ix->counts.af_sbk += channels;
        PIMmacSingleBank(manager, bg, bk, row, col_base + k);
        ix->counts.mac_sbk += channels;
    }

    {
        uint16_t sink[16];
        PIMreadMacBank(manager, sink, 0, bg, bk, row, col_base);
        ix->counts.rd_mac += channels;
    }
}

void vs_batch(struct vs_index *ix, enum vs_metric metric, int slot,
              int query_already_loaded, int query_row)
{
    PIM_MANAGER *manager = ix->manager;
    int channels = manager->ch_end - manager->ch_begin;
    int row = ix->row_base + slot / ix->slots_per_row;
    int col_base = (slot % ix->slots_per_row) * ix->cols_per_vector;

    /* The query is the same for every batch of one search step, so it is moved into
     * the global buffer once and then reused. */
    if (!query_already_loaded) {
        PIMloadInput(manager, query_row, ix->cols_per_vector);
        ix->counts.copy_bkgb += (long)ix->cols_per_vector * channels;
    }

    /* The Euclidean term each bank starts from.  One command covers the banks of a
     * channel, so it is issued once per batch and not once per vector. */
    if (metric == VS_EUCLIDEAN) {
        PIMwriteBias(manager, row, col_base);
        ix->counts.wr_bias += channels;
    }

    for (int k = 0; k < ix->cols_per_vector; k++) {
        PIMmacAllBank(manager, row, col_base + k);
        ix->counts.mac_abk += channels;
    }

    {
        uint16_t sink[16];
        PIMreadMac(manager, sink, 0);
        ix->counts.rd_mac += channels;
    }
}
