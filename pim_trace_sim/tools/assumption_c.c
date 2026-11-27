#include "assumption_c.h"
#include <math.h>
#include <string.h>

#if ELEMENT_BITS_ != 16 || SCALE_BITS_ || LANES_ != 16 || NUM_COLS != 64 || NUM_OFFSET_BIT_ != 5 || NUM_BANK_BIT_ != 2 || NUM_BG_BIT_ != 2
#error "Assumption C requires BF16, 16 lanes, 16 banks and 32-byte columns"
#endif

static uint64_t bank_address(int bank, int row, int column)
{
    return addr_gen(0, 0, bank / NUM_BANKS, bank % NUM_BANKS, row, column);
}

int c_source_alloc(PIM_MANAGER *manager, CSource *s,
                   enum CFormat format, int size, int mode)
{
    if (format < 0 || format >= C_FORMAT_COUNT || size <= 0 ||
        (mode != 0 && mode != 2) || manager->ch_begin != 0 || manager->ch_end != 1)
        return 0;
    int banks = mode == 0 ? NUM_BGS * NUM_BANKS : 1;
    if (size % banks) return 0;
    s->format = format;
    s->bits = (format == C_E2M3 || format == C_E3M2) ? 6 :
              (format == C_E2M1 || format == C_NVFP4) ? 4 : 8;
    s->elements_per_column = s->bits == 4 ? 64 : 32;
    s->element_columns = format == C_INT8 ? 64 :
                         format == C_NVFP4 ? 56 : s->bits == 4 ? 60 : 62;
    s->blocks_per_column = format == C_INT8 ? 0 :
                           format == C_NVFP4 ? 4 : s->bits == 4 ? 2 : 1;
    s->size = size;
    s->size_per_bank = size / banks;
    s->mode = mode;
    s->row = manager->next_idx;
    int capacity = s->elements_per_column * s->element_columns;
    s->rows = (s->size_per_bank + capacity - 1) / capacity;
    s->metadata_row = -1;
    int end = s->row + s->rows + (format == C_NVFP4 || format == C_INT8);
    if (s->row < 0 || end > NUM_ROWS) return 0;
    if (format == C_NVFP4 || format == C_INT8) s->metadata_row = end - 1;
    manager->next_idx = end;
    return 1;
}

uint64_t c_element_address(const CSource *s, int bank, int element)
{
    int column = element / s->elements_per_column;
    int offset = (element % s->elements_per_column) * s->bits / 8;
    return bank_address(bank, s->row + column / s->element_columns,
                        column % s->element_columns) + offset;
}

uint64_t c_scale_address(const CSource *s, int bank, int element)
{
    if (!s->blocks_per_column) return bank_address(0, s->metadata_row, 0);
    int column = element / s->elements_per_column;
    int c = column % s->element_columns;
    int block_size = s->format == C_NVFP4 ? 16 : 32;
    int byte = c * s->blocks_per_column +
               (element % s->elements_per_column) / block_size;
    return bank_address(bank, s->row + column / s->element_columns,
                        s->element_columns + byte / 32) + byte % 32;
}

uint64_t c_bf16_address(const PIM_BUFFER *b, int bank, int element)
{
    int column = element / 16;
    return bank_address(bank, b->row_idx + column / 64, column % 64) +
           (element % 16) * 2;
}

static double fp_decode(unsigned code, int exponent_bits, int mantissa_bits)
{
    unsigned sign = code >> (exponent_bits + mantissa_bits);
    unsigned exponent = (code >> mantissa_bits) & ((1u << exponent_bits) - 1);
    unsigned mantissa = code & ((1u << mantissa_bits) - 1);
    if (exponent_bits == 5 && exponent == 31)
        return mantissa ? NAN : sign ? -INFINITY : INFINITY;
    if (exponent_bits == 4 && exponent == 15 && mantissa == 7) return NAN;
    int bias = (1 << (exponent_bits - 1)) - 1;
    double value = ldexp((double)(mantissa + (exponent ? 1u << mantissa_bits : 0)),
                         (exponent ? (int)exponent - bias : 1 - bias) - mantissa_bits);
    return sign ? -value : value;
}

/* Direct rounding of the exactly decoded MX value avoids an FP32 rounding
 * before BF16. FP32 profiles explicitly round each multiply below. */
static uint16_t round_bf16(double value)
{
    unsigned sign = signbit(value) ? 0x8000 : 0;
    if (isnan(value)) return 0x7fc0; /* canonical quiet NaN */
    if (isinf(value)) return sign | 0x7f80;
    value = fabs(value);
    if (value == 0) return sign;
    int exponent;
    frexp(value, &exponent);
    exponent = exponent - 1;
    if (exponent > 127) return sign | 0x7f80;
    int step = exponent < -126 ? -133 : exponent - 7;
    double units = ldexp(value, -step);
    unsigned rounded = (unsigned)units;
    double remainder = units - rounded;
    if (remainder > 0.5 || (remainder == 0.5 && (rounded & 1))) ++rounded;
    if (exponent < -126) return sign | rounded;
    if (rounded == 256) { rounded = 128; ++exponent; }
    if (exponent > 127) return sign | 0x7f80;
    return sign | ((exponent + 127) << 7) | (rounded - 128);
}

uint16_t c_decode_bf16(enum CFormat format, unsigned code,
                       unsigned scale, float global_scale)
{
    double value;
    if (format == C_MXINT8 || format == C_INT8) {
        int signed_code = code & 128 ? (int)code - 256 : (int)code;
        value = format == C_MXINT8 ? ldexp((double)signed_code, -6) : signed_code;
    } else {
        const int eb[] = {0, 4, 5, 2, 3, 2, 2};
        const int mb[] = {0, 3, 2, 3, 2, 1, 1};
        value = fp_decode(code, eb[format], mb[format]);
    }
    if (format == C_INT8) {
        volatile float product = (float)value * global_scale;
        return round_bf16(product);
    }
    if (format == C_NVFP4) {
        volatile float local = (float)value * (float)fp_decode(scale, 4, 3);
        volatile float product = local * global_scale;
        return round_bf16(product);
    }
    if (scale == 255) return 0x7fc0;
    return round_bf16(ldexp(value, (int)scale - 127));
}

#if defined(C_FAST_CONVERT) && C_FAST_CONVERT
/* Integer conversion path (C_FAST_CONVERT). Produces the same BF16 values and
 * issues the same PIM-window loads and stores as the path above, with three
 * changes: the decode works on exponent and mantissa fields instead of double
 * precision and library calls, the element and scale and destination addresses
 * advance by increments instead of being recomputed from the element index
 * with runtime divisors, and the per-format constants are read once before the
 * element loop. */

/* Bit width of a non-zero value below 256. __builtin_clz would become a
 * libgcc call here: the target is rv64gc, which has no count-leading-zeros
 * instruction. */
static unsigned fast_width(unsigned value)
{
    unsigned width = 1;
    if (value >> 4) { width += 4; value >>= 4; }
    if (value >> 2) { width += 2; value >>= 2; }
    if (value >> 1) { width += 1; }
    return width;
}

#if defined(C_LUT_DECODE) && C_LUT_DECODE
/* On the table path the arithmetic decode builds the table and then covers only
 * the blocks whose scale the table cannot fold in, so keeping it out of line
 * leaves the element loop holding the lookup alone. */
#define C_DECODE_OUTLINE __attribute__((noinline))
#else
#define C_DECODE_OUTLINE
#endif

/* value = m8 * 2^(e-7) with bit 7 of m8 set, so at most eight significant
 * bits; a BF16 significand holds eight, hence only the subnormal range below
 * rounds. sign is already placed at bit 15. */
static uint16_t fast_emit(unsigned sign, int e, unsigned m8)
{
    if (e > 127) return sign | 0x7f80;
    if (e >= -126) return sign | ((unsigned)(e + 127) << 7) | (m8 & 0x7f);
    int shift = -126 - e;
    if (shift > 8) return sign;
    unsigned rounded = m8 >> shift;
    unsigned low = m8 & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (low > half || (low == half && (rounded & 1))) ++rounded;
    return sign | rounded;
}

/* The top sixteen bits of a binary32 encoding are its BF16 encoding, so
 * round-to-nearest-even on the discarded low half is one add; quiet NaN is the
 * one pattern that needs the canonical result instead. */
static uint16_t fast_round(float value)
{
    union { float f; uint32_t u; } v = { .f = value };
    if ((v.u & 0x7f800000u) == 0x7f800000u && (v.u & 0x7fffffu)) return 0x7fc0;
    return (uint16_t)((v.u + 0x7fffu + ((v.u >> 16) & 1)) >> 16);
}

static float fast_binary32(unsigned sign, int e, unsigned m8)
{
    union { float f; uint32_t u; } v;
    v.u = ((uint32_t)sign << 16) | ((uint32_t)(e + 127) << 23) |
          ((uint32_t)(m8 & 0x7f) << 16);
    return v.f;
}

enum { FAST_INT_POW2, FAST_FLOAT_POW2, FAST_INT_TENSOR, FAST_FP4_FP8 };

typedef struct { int kind, bits, eb, mb, bias; unsigned mask; } CFast;

static void fast_setup(CFast *f, const CSource *s)
{
    static const int exponent_bits[] = { 0, 4, 5, 2, 3, 2, 2, 0 };
    static const int mantissa_bits[] = { 0, 3, 2, 3, 2, 1, 1, 0 };
    f->bits = s->bits;
    f->mask = (1u << s->bits) - 1;
    f->eb = exponent_bits[s->format];
    f->mb = mantissa_bits[s->format];
    f->bias = f->eb ? (1 << (f->eb - 1)) - 1 : 0;
    f->kind = s->format == C_MXINT8 ? FAST_INT_POW2 :
              s->format == C_INT8 ? FAST_INT_TENSOR :
              s->format == C_NVFP4 ? FAST_FP4_FP8 : FAST_FLOAT_POW2;
}

static C_DECODE_OUTLINE uint16_t fast_decode(const CFast *f, unsigned code,
                                             unsigned scale, float global)
{
    if (f->kind == FAST_INT_TENSOR)
        return fast_round((float)(int)(code - ((code & 128u) << 1)) * global);
    if (f->kind == FAST_INT_POW2) {
        if (scale == 255) return 0x7fc0;
        int value = (int)(code - ((code & 128u) << 1));
        if (!value) return 0;
        unsigned magnitude = (unsigned)(value < 0 ? -value : value);
        int width = (int)fast_width(magnitude);
        return fast_emit(value < 0 ? 0x8000 : 0,
                         width - 7 + (int)scale - 127, magnitude << (8 - width));
    }
    if (f->kind == FAST_FLOAT_POW2) {
        unsigned sign = (code >> (f->eb + f->mb)) ? 0x8000 : 0;
        unsigned exponent = (code >> f->mb) & ((1u << f->eb) - 1);
        unsigned mantissa = code & ((1u << f->mb) - 1);
        if (scale == 255) return 0x7fc0;
        if (f->eb == 5 && exponent == 31)
            return mantissa ? 0x7fc0 : (sign | 0x7f80);
        if (f->eb == 4 && exponent == 15 && mantissa == 7) return 0x7fc0;
        unsigned significand;
        int e;
        if (exponent) {
            significand = (1u << f->mb) | mantissa;
            e = (int)exponent - f->bias;
        } else {
            if (!mantissa) return sign;
            int width = (int)fast_width(mantissa);
            significand = mantissa << (f->mb + 1 - width);
            e = width - f->bias - f->mb;
        }
        return fast_emit(sign, e + (int)scale - 127,
                         significand << (7 - f->mb));
    }
    /* E2M1 element, E4M3 block scale and a binary32 tensor scale. The first
     * product is exact, so forming both factors and letting the hardware
     * multiply reproduces the rounding and the signed zeros of the path
     * above without a special case per sign. */
    unsigned element_sign = (code >> 3) ? 0x8000 : 0;
    unsigned element_exponent = (code >> 1) & 3, element_mantissa = code & 1;
    float element;
    if (element_exponent)
        element = fast_binary32(element_sign, (int)element_exponent - 1,
                                (2u | element_mantissa) << 6);
    else if (element_mantissa)
        element = fast_binary32(element_sign, -1, 128);
    else
        element = element_sign ? -0.0f : 0.0f;
    unsigned scale_sign = (scale >> 7) ? 0x8000 : 0;
    unsigned scale_exponent = (scale >> 3) & 15, scale_mantissa = scale & 7;
    if (scale_exponent == 15 && scale_mantissa == 7) return 0x7fc0;
    float block;
    if (scale_exponent)
        block = fast_binary32(scale_sign, (int)scale_exponent - 7,
                              (8u | scale_mantissa) << 4);
    else if (scale_mantissa) {
        int width = (int)fast_width(scale_mantissa);
        block = fast_binary32(scale_sign, width - 10,
                              scale_mantissa << (4 - width) << 4);
    } else
        block = scale_sign ? -0.0f : 0.0f;
    return fast_round(element * block * global);
}

uint16_t c_decode_bf16_fast(enum CFormat format, unsigned code,
                            unsigned scale, float global_scale)
{
    CSource s = { .format = format };
    s.bits = (format == C_E2M3 || format == C_E3M2) ? 6 :
             (format == C_E2M1 || format == C_NVFP4) ? 4 : 8;
    CFast f;
    fast_setup(&f, &s);
    return fast_decode(&f, code, scale, global_scale);
}

#if defined(C_LUT_DECODE) && C_LUT_DECODE
/* A table decode.  fast_decode() returns fast_emit(sign, e + scale - 127,
 * significand) for every format whose block scale is a power of two, and the
 * triple depends on the element code alone, so one table entry per code holds
 * the result at scale code 127 and applying the block scale is an add into the
 * exponent field.  The entry carries a mask in its upper half so that the codes
 * whose result does not move with the scale -- zero, infinity, NaN -- take the
 * add as zero without a branch.
 *
 * INT8 takes its scale from the tensor, which is constant for the whole
 * conversion, so its table is indexed by the code alone with a zero mask.
 * NVFP4's block scale is itself a floating-point number, so the add does not
 * apply and its table is indexed by scale and code together. */
static uint32_t c_lut32[256];
static uint16_t c_lut16[4096];
static int c_lut_field_lo, c_lut_field_hi;

static void lut_build(const CFast *f, enum CFormat format, float global)
{
    unsigned codes = f->mask + 1;
    if (format == C_NVFP4) {
        for (unsigned scale = 0; scale < 256; ++scale)
            for (unsigned code = 0; code < codes; ++code)
                c_lut16[(scale << 4) | code] = fast_decode(f, code, scale, global);
        return;
    }
    c_lut_field_lo = 255;
    c_lut_field_hi = 0;
    for (unsigned code = 0; code < codes; ++code) {
        uint16_t value = fast_decode(f, code, 127, global);
        unsigned mask = 0;
        /* A finite non-zero result is the one that moves with the exponent. */
        if (format != C_INT8 && (value & 0x7f80u) != 0x7f80u && (value & 0x7fffu)) {
            int field = (value >> 7) & 0xff;
            if (field < c_lut_field_lo) c_lut_field_lo = field;
            if (field > c_lut_field_hi) c_lut_field_hi = field;
            mask = 0xffffu;
        }
        c_lut32[code] = (uint32_t)value | ((uint32_t)mask << 16);
    }
    /* The add is only the whole of fast_emit() while both the stored exponent
     * field and the shifted one stay normal, so a block whose scale would push
     * either end out of [1, 254] falls back to fast_decode(). */
    if (c_lut_field_lo > c_lut_field_hi) { c_lut_field_lo = 127; c_lut_field_hi = 127; }
}
#endif
#endif

int c_convert(PIM_MANAGER *manager, const CSource *s, const PIM_BUFFER *dst)
{
    if (dst->size != s->size || dst->size_per_bank != s->size_per_bank ||
        dst->mode != s->mode || s->size_per_bank % 16) return 0;
    int dst_end = dst->row_idx + (dst->size_per_bank + ROW_SIZE - 1) / ROW_SIZE;
    int src_end = s->row + s->rows + (s->metadata_row >= 0);
    if (dst->row_idx < 0 || dst_end > NUM_ROWS ||
        (dst->row_idx < src_end && s->row < dst_end)) return 0;
    volatile uint8_t *base = (volatile uint8_t *)manager->pim_base;
    float global = 1;
    if (s->metadata_row >= 0) {
        global = *(volatile float *)(base + bank_address(0, s->metadata_row, 0));
        if (s->format == C_INT8 && (!isfinite(global) || global <= 0)) return 0;
    }
#if defined(C_FAST_CONVERT) && C_FAST_CONVERT
    CFast f;
    fast_setup(&f, s);
    int banks = s->mode == 0 ? NUM_BGS * NUM_BANKS : 1;
    int per_column = s->elements_per_column, element_columns = s->element_columns;
    int scale_bytes_per_column = s->blocks_per_column;
    int block_shift = s->format == C_NVFP4 ? 4 : 5;
    int count = s->size_per_bank;
#if defined(C_COLWISE_CONVERT) && C_COLWISE_CONVERT
    /* Column-granular source reads and BF16 writes.  The element loop below
     * touches one packed byte per element and stores one BF16 at a time, so a
     * 32-byte column access is re-fetched once per element it holds.  Here the
     * column arrives in four eight-byte loads, the element codes come out of
     * those four words by shifting, and the results leave in eight-byte stores.
     * Nothing is staged through memory, so the only loads and stores in the
     * loop are the ones that reach the device.
     *
     * Three decode steps share this loop so that the access pattern is the same
     * in all three: the arithmetic decode, the table decode (C_LUT_DECODE) and
     * no decode at all (C_DECODE_STUB, whose output is wrong on purpose and
     * only bounds the time the memory traffic takes). */
#if defined(C_LUT_DECODE) && C_LUT_DECODE
    lut_build(&f, s->format, global);
    const int lut_direct = s->format == C_NVFP4;
#endif
    for (int bank = 0; bank < banks; ++bank) {
        unsigned scale = 127;
        volatile uint64_t *out = (volatile uint64_t *)
            (base + bank_address(bank, dst->row_idx, 0));
        int row = s->row, column = 0;
        int cached_row = -1, cached_scale_word = -1;
        uint64_t scale_word = 0;
        int scale_shift = 0;
#if defined(C_LUT_DECODE) && C_LUT_DECODE
        /* A format whose scale comes from the tensor rather than from a block
         * never reaches the per-block update below, and its table entry is
         * already the final value with a zero mask, so the table applies from
         * the first element. */
        int delta = 0, scalable = !scale_bytes_per_column;
        unsigned lut_base = 0;
#endif
        for (int i = 0; i < count; ) {
            uint64_t row_base = bank_address(bank, row, 0);
            const volatile uint64_t *packed_words = (const volatile uint64_t *)
                (base + row_base + (unsigned)column * 32);
            uint64_t w0 = packed_words[0], w1 = packed_words[1];
            uint64_t w2 = packed_words[2], w3 = packed_words[3];
            if (scale_bytes_per_column) {
                /* One scale byte per block, byte per column after the element
                 * columns.  blocks_per_column is 1, 2 or 4 and the first byte of
                 * a column is a multiple of it, so every byte a column needs
                 * sits in one eight-byte word. */
                int scale_byte = column * scale_bytes_per_column;
                if (row != cached_row || (scale_byte >> 3) != cached_scale_word) {
                    scale_word = *(const volatile uint64_t *)
                        (base + row_base + (unsigned)element_columns * 32 +
                         (unsigned)(scale_byte & ~7));
                    cached_row = row;
                    cached_scale_word = scale_byte >> 3;
                }
                scale_shift = (scale_byte & 7) * 8;
            }
            int last = count - i < per_column ? count - i : per_column;
            /* Take f.bits at a time out of w0..w3.  A code crosses a word
             * boundary only when the format's width does not divide 64, which is
             * the six-bit case; the branch below joins the two words then. */
            uint64_t cur = w0;
            int avail = 64, next_word = 1;
            uint64_t result = 0;
            int lane = 0;
            for (int k = 0; k < last; ++k) {
                unsigned code;
                if (avail >= f.bits) {
                    code = (unsigned)cur & f.mask;
                    cur >>= f.bits;
                    avail -= f.bits;
                } else {
                    uint64_t next = next_word == 1 ? w1 : next_word == 2 ? w2 : w3;
                    ++next_word;
                    code = (unsigned)((cur | (next << avail)) & f.mask);
                    cur = next >> (f.bits - avail);
                    avail = 64 - (f.bits - avail);
                }
                if (scale_bytes_per_column && !(k & ((1 << block_shift) - 1))) {
                    scale = (unsigned)(scale_word >>
                                       (scale_shift + 8 * (k >> block_shift))) & 0xff;
#if defined(C_LUT_DECODE) && C_LUT_DECODE
                    if (lut_direct) {
                        lut_base = scale << 4;
                    } else {
                        delta = ((int)scale - 127) << 7;
                        scalable = scale != 255 &&
                                   (int)scale >= 128 - c_lut_field_lo &&
                                   (int)scale <= 381 - c_lut_field_hi;
                    }
#endif
                }
                uint16_t value;
#if defined(C_DECODE_STUB) && C_DECODE_STUB
                /* Not the converted value.  This path exists to time the loads
                 * and the stores with the decode taken out.  The block scale is
                 * still fetched, because that fetch is a device access. */
                (void)scale;
                value = (uint16_t)code;
#elif defined(C_LUT_DECODE) && C_LUT_DECODE
                if (lut_direct) {
                    value = c_lut16[lut_base | code];
                } else {
                    uint32_t entry = c_lut32[code];
                    value = scalable
                        ? (uint16_t)((unsigned)entry + ((unsigned)delta & (entry >> 16)))
                        : fast_decode(&f, code, scale, global);
                }
#else
                value = fast_decode(&f, code, scale, global);
#endif
                result |= (uint64_t)value << (16 * lane);
                if (++lane == 4) {
                    *out++ = result;
                    result = 0;
                    lane = 0;
                }
            }
            /* size_per_bank is a multiple of 16, so last is too and no partial
             * eight-byte store is left over. */
            i += last;
            if (++column == element_columns) { column = 0; ++row; }
        }
    }
#else
    for (int bank = 0; bank < banks; ++bank) {
        unsigned scale = 127;
        volatile uint16_t *out = (volatile uint16_t *)
            (base + bank_address(bank, dst->row_idx, 0));
        int row = s->row, column = 0;
        for (int i = 0; i < count; ) {
            uint64_t row_base = bank_address(bank, row, 0);
            volatile uint8_t *packed_bytes = base + row_base + (unsigned)column * 32;
            volatile uint8_t *scale_bytes = base + row_base +
                (unsigned)element_columns * 32 + (unsigned)column * scale_bytes_per_column;
            int last = count - i < per_column ? count - i : per_column;
            for (int k = 0, bit = 0; k < last; ++k, bit += f.bits) {
                if (scale_bytes_per_column && !(k & ((1 << block_shift) - 1)))
                    scale = scale_bytes[k >> block_shift];
                unsigned packed = packed_bytes[bit >> 3];
                if ((bit & 7) + f.bits > 8)
                    packed |= (unsigned)packed_bytes[(bit >> 3) + 1] << 8;
                *out++ = fast_decode(&f, (packed >> (bit & 7)) & f.mask,
                                     scale, global);
            }
            i += last;
            if (++column == element_columns) { column = 0; ++row; }
        }
    }
#endif
    return 1;
}
#else
    int banks = s->mode == 0 ? NUM_BGS * NUM_BANKS : 1;
    int block_size = s->format == C_NVFP4 ? 16 : 32;
    for (int bank = 0; bank < banks; ++bank) {
        unsigned scale = 127;
#if defined(C_PACKED_READ) && C_PACKED_READ
        uint64_t cached_addr = ~(uint64_t)0;
        unsigned cached_byte = 0;
#endif
        for (int i = 0; i < s->size_per_bank; ++i) {
            if (s->blocks_per_column && i % block_size == 0)
                scale = base[c_scale_address(s, bank, i)];
            int bit = (i % s->elements_per_column) * s->bits;
            uint64_t address = c_element_address(s, bank, i);
#if defined(C_PACKED_READ) && C_PACKED_READ
            if (address != cached_addr) {
                cached_byte = base[address];
                cached_addr = address;
            }
            unsigned packed = cached_byte;
            if (bit % 8 + s->bits > 8) {
                cached_byte = base[address + 1];
                cached_addr = address + 1;
                packed |= cached_byte << 8;
            }
#else
            unsigned packed = base[address];
            if (bit % 8 + s->bits > 8) packed |= (unsigned)base[address + 1] << 8;
#endif
            unsigned code = (packed >> (bit % 8)) & ((1u << s->bits) - 1);
            *(volatile uint16_t *)(base + c_bf16_address(dst, bank, i)) =
                c_decode_bf16(s->format, code, scale, global);
        }
    }
    return 1;
}
#endif
