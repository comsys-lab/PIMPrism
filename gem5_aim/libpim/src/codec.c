/*
 * Low-bit format codec and conversion path for PIM (Assumption C / M3).
 *
 * Implements double-precision arithmetic decode, integer fast decode,
 * and lookup-table decode, with column-wise 64-bit DRAM access.
 */

#include <gem5/pim/pim_codec.h>
#include <gem5/pim/pim_layout.h>
#include <gem5/pim/pim_addr.h>
#include <math.h>
#include <string.h>

int pim_c_format_bits(enum pim_cformat format)
{
    if (format == PIM_C_E2M3 || format == PIM_C_E3M2) return 6;
    if (format == PIM_C_E2M1 || format == PIM_C_NVFP4) return 4;
    return 8;
}

int pim_c_elements_per_column(enum pim_cformat format)
{
    return pim_c_format_bits(format) == 4 ? 64 : 32;
}

int pim_c_element_columns(enum pim_cformat format)
{
    if (format == PIM_C_INT8) return 64;
    if (format == PIM_C_NVFP4) return 56;
    if (pim_c_format_bits(format) == 4) return 60;
    return 62;
}

int pim_c_blocks_per_column(enum pim_cformat format)
{
    if (format == PIM_C_INT8) return 0;
    if (format == PIM_C_NVFP4) return 4;
    if (pim_c_format_bits(format) == 4) return 2;
    return 1;
}

int pim_c_source_init(pim_csource_t *s, enum pim_cformat format, int size,
                      int mode, int start_row, int *next_row)
{
    if (format < 0 || format >= PIM_C_FORMAT_COUNT || size <= 0 ||
        (mode != 0 && mode != 2))
        return 0;
    int banks = mode == 0 ? 16 : 1;
    if (size % banks) return 0;
    s->format = format;
    s->bits = pim_c_format_bits(format);
    s->elements_per_column = pim_c_elements_per_column(format);
    s->element_columns = pim_c_element_columns(format);
    s->blocks_per_column = pim_c_blocks_per_column(format);
    s->epc_shift = (s->elements_per_column == 64) ? 6 : 5;
    s->epc_mask = (1 << s->epc_shift) - 1;
    s->size = size;
    s->size_per_bank = size / banks;
    s->mode = mode;
    s->row = start_row;
    int capacity = s->elements_per_column * s->element_columns;
    s->rows = (s->size_per_bank + capacity - 1) / capacity;
    s->metadata_row = -1;
    int end = s->row + s->rows + (format == PIM_C_NVFP4 || format == PIM_C_INT8);
    if (s->row < 0 || end > (int)PIM_LAYOUT_ROWS) return 0;
    if (format == PIM_C_NVFP4 || format == PIM_C_INT8) s->metadata_row = end - 1;
    if (next_row) *next_row = end;
    return 1;
}

uint64_t pim_c_bank_offset(int bank, int row, int col)
{
    pim_coord_t c = {0};
    c.ch = 0;
    c.unit = 0;
#if PIM_LAYOUT_BANKS_PER_GROUP > 1
    c.bank = (uint32_t)bank & (PIM_LAYOUT_BANKS_PER_GROUP - 1);
    uint32_t bg_val = (uint32_t)bank >> pim__log2(PIM_LAYOUT_BANKS_PER_GROUP);
#else
    c.bank = 0;
    uint32_t bg_val = (uint32_t)bank;
#endif
#if PIM_LAYOUT_BANK_GROUPS > 1
    c.bg = bg_val & (PIM_LAYOUT_BANK_GROUPS - 1);
    c.sid = bg_val >> pim__log2(PIM_LAYOUT_BANK_GROUPS);
#else
    c.bg = 0;
    c.sid = bg_val;
#endif
    c.row = (uint32_t)row;
    c.col = (uint32_t)col;
    return pim_encode(&c);
}

uint64_t pim_c_element_offset(const pim_csource_t *s, int bank, int element)
{
    uint32_t elem = (uint32_t)element;
    uint32_t column = elem >> s->epc_shift;
    int offset = (int)(((elem & (uint32_t)s->epc_mask) * (uint32_t)s->bits) >> 3);
    int r = s->row;
    while (column >= (uint32_t)s->element_columns) {
        column -= (uint32_t)s->element_columns;
        r++;
    }
    return pim_c_bank_offset(bank, r, (int)column) + (uint64_t)offset;
}

uint64_t pim_c_scale_offset(const pim_csource_t *s, int bank, int element)
{
    if (!s->blocks_per_column) return pim_c_bank_offset(0, s->metadata_row, 0);
    uint32_t elem = (uint32_t)element;
    uint32_t column = elem >> s->epc_shift;
    int r = s->row;
    while (column >= (uint32_t)s->element_columns) {
        column -= (uint32_t)s->element_columns;
        r++;
    }
    int block_shift = (s->format == PIM_C_NVFP4) ? 4 : 5;
    uint32_t byte = column * (uint32_t)s->blocks_per_column +
                    ((elem & (uint32_t)s->epc_mask) >> block_shift);
    return pim_c_bank_offset(bank, r, s->element_columns + (int)(byte >> 5)) +
           (uint64_t)(byte & 31);
}

uint64_t pim_c_bf16_offset(uint32_t row_idx, int bank, int element)
{
    uint32_t elem = (uint32_t)element;
    uint32_t column = elem >> 4;
    return pim_c_bank_offset(bank, (int)(row_idx + (column >> 6)), (int)(column & 63)) +
           (uint64_t)((elem & 15) << 1);
}

static double fp_decode(unsigned code, int exponent_bits, int mantissa_bits)
{
    unsigned sign = code >> (exponent_bits + mantissa_bits);
    unsigned exponent = (code >> mantissa_bits) & ((1u << exponent_bits) - 1);
    unsigned mantissa = code & ((1u << mantissa_bits) - 1);
    if (exponent_bits == 5 && exponent == 31)
        return mantissa ? NAN : (sign ? -INFINITY : INFINITY);
    if (exponent_bits == 4 && exponent == 15 && mantissa == 7) return NAN;
    int bias = (1 << (exponent_bits - 1)) - 1;
    double value = ldexp((double)(mantissa + (exponent ? 1u << mantissa_bits : 0)),
                         (exponent ? (int)exponent - bias : 1 - bias) - mantissa_bits);
    return sign ? -value : value;
}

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

uint16_t pim_c_decode_bf16(enum pim_cformat format, unsigned code,
                           unsigned scale, float global_scale)
{
    double value;
    if (format == PIM_C_MXINT8 || format == PIM_C_INT8) {
        int signed_code = code & 128 ? (int)code - 256 : (int)code;
        value = format == PIM_C_MXINT8 ? ldexp((double)signed_code, -6) : (double)signed_code;
    } else {
        const int eb[] = {0, 4, 5, 2, 3, 2, 2};
        const int mb[] = {0, 3, 2, 3, 2, 1, 1};
        value = fp_decode(code, eb[format], mb[format]);
    }
    if (format == PIM_C_INT8) {
        volatile float product = (float)value * global_scale;
        return round_bf16((double)product);
    }
    if (format == PIM_C_NVFP4) {
        volatile float local = (float)value * (float)fp_decode(scale, 4, 3);
        volatile float product = local * global_scale;
        return round_bf16((double)product);
    }
    if (scale == 255) return 0x7fc0;
    return round_bf16(ldexp(value, (int)scale - 127));
}

static unsigned fast_width(unsigned value)
{
    unsigned width = 1;
    unsigned s4 = (unsigned)(value > 0xfu) << 2;
    width += s4;
    value >>= s4;
    unsigned s2 = (unsigned)(value > 0x3u) << 1;
    width += s2;
    value >>= s2;
    width += (unsigned)(value > 0x1u);
    return width;
}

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

static void fast_setup(CFast *f, const pim_csource_t *s)
{
    static const int exponent_bits[] = { 0, 4, 5, 2, 3, 2, 2, 0 };
    static const int mantissa_bits[] = { 0, 3, 2, 3, 2, 1, 1, 0 };
    f->bits = s->bits;
    f->mask = (1u << s->bits) - 1;
    f->eb = exponent_bits[s->format];
    f->mb = mantissa_bits[s->format];
    f->bias = f->eb ? (1 << (f->eb - 1)) - 1 : 0;
    f->kind = s->format == PIM_C_MXINT8 ? FAST_INT_POW2 :
              s->format == PIM_C_INT8 ? FAST_INT_TENSOR :
              s->format == PIM_C_NVFP4 ? FAST_FP4_FP8 : FAST_FLOAT_POW2;
}

static uint16_t fast_decode(const CFast *f, unsigned code,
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
    /* NVFP4: E2M1 element, E4M3 block scale, FP32 global tensor scale */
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

uint16_t pim_c_decode_bf16_fast(enum pim_cformat format, unsigned code,
                                unsigned scale, float global_scale)
{
    pim_csource_t s = { .format = format };
    s.bits = pim_c_format_bits(format);
    CFast f;
    fast_setup(&f, &s);
    return fast_decode(&f, code, scale, global_scale);
}

static uint32_t c_lut32[256];
static uint16_t c_lut16[4096];
static int c_lut_field_lo, c_lut_field_hi;
static volatile int c_lut_built = 0;

static void lut_build(const CFast *f, enum pim_cformat format, float global)
{
    unsigned codes = f->mask + 1;
    if (format == PIM_C_NVFP4) {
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
        if (format != PIM_C_INT8 && (value & 0x7f80u) != 0x7f80u && (value & 0x7fffu)) {
            int field = (value >> 7) & 0xff;
            if (field < c_lut_field_lo) c_lut_field_lo = field;
            if (field > c_lut_field_hi) c_lut_field_hi = field;
            mask = 0xffffu;
        }
        c_lut32[code] = (uint32_t)value | ((uint32_t)mask << 16);
    }
    if (c_lut_field_lo > c_lut_field_hi) { c_lut_field_lo = 127; c_lut_field_hi = 127; }
}

void pim_c_lut_build(enum pim_cformat format, float global)
{
    pim_csource_t s = { .format = format };
    s.bits = pim_c_format_bits(format);
    CFast f;
    fast_setup(&f, &s);
    lut_build(&f, format, global);
    c_lut_built = 1;
}

int pim_c_convert_range(uint8_t *base, const pim_csource_t *s, uint32_t dst_row,
                        int bank_begin, int bank_end)
{
    if (!base || !s || s->size_per_bank % 16 != 0) return 0;
    if (bank_end <= 0) {
        bank_begin = 0;
        bank_end = (s->mode == 0 ? 16 : 1);
    }
    float global = 1.0f;
    if (s->metadata_row >= 0) {
        global = *(const volatile float *)(base + pim_c_bank_offset(0, s->metadata_row, 0));
        if (s->format == PIM_C_INT8 && (!isfinite(global) || global <= 0.0f)) return 0;
    }
    CFast f;
    fast_setup(&f, s);
    int per_column = s->elements_per_column;
    int element_columns = s->element_columns;
    int scale_bytes_per_column = s->blocks_per_column;
    int block_shift = s->format == PIM_C_NVFP4 ? 4 : 5;
    int count = s->size_per_bank;

    for (int bank = bank_begin; bank < bank_end; ++bank) {
        unsigned scale = 127;
        volatile uint64_t *out = (volatile uint64_t *)
            (base + pim_c_bank_offset(bank, (int)dst_row, 0));
        int row = s->row, column = 0;
        int cached_row = -1, cached_scale_word = -1;
        uint64_t scale_word = 0;
        int scale_shift = 0;

        int out_words = 0;

        for (int i = 0; i < count; ) {
            uint64_t col_base = pim_c_bank_offset(bank, row, column);
            const volatile uint64_t *packed_words = (const volatile uint64_t *)(base + col_base);
            uint64_t w0 = packed_words[0], w1 = packed_words[1];
            uint64_t w2 = packed_words[2], w3 = packed_words[3];

            if (scale_bytes_per_column) {
                int scale_byte = column * scale_bytes_per_column;
                if (row != cached_row || (scale_byte >> 3) != cached_scale_word) {
                    uint64_t scale_col_base = pim_c_bank_offset(bank, row, element_columns);
                    scale_word = *(const volatile uint64_t *)
                        (base + scale_col_base + (unsigned)(scale_byte & ~7));
                    cached_row = row;
                    cached_scale_word = scale_byte >> 3;
                }
                scale_shift = (scale_byte & 7) * 8;
            }

            int last = count - i < per_column ? count - i : per_column;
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
                }

                uint16_t value = fast_decode(&f, code, scale, global);
                result |= (uint64_t)value << (16 * lane);
                if (++lane == 4) {
                    *out++ = result;
                    result = 0;
                    lane = 0;
                    if ((++out_words & 255) == 0) {
                        out = (volatile uint64_t *)
                            (base + pim_c_bank_offset(bank, (int)(dst_row + (out_words >> 8)), 0));
                    }
                }
            }
            i += last;
            if (++column == element_columns) { column = 0; ++row; }
        }
    }
    return 1;
}

static int convert_range_lut(uint8_t *base, const pim_csource_t *s, uint32_t dst_row,
                             int bank_begin, int bank_end)
{
    if (!base || !s || s->size_per_bank % 16 != 0) return 0;
    if (bank_end <= 0) {
        bank_begin = 0;
        bank_end = (s->mode == 0 ? 16 : 1);
    }
    float global = 1.0f;
    if (s->metadata_row >= 0) {
        global = *(const volatile float *)(base + pim_c_bank_offset(0, s->metadata_row, 0));
        if (s->format == PIM_C_INT8 && (!isfinite(global) || global <= 0.0f)) return 0;
    }
    CFast f;
    fast_setup(&f, s);
    int per_column = s->elements_per_column;
    int element_columns = s->element_columns;
    int scale_bytes_per_column = s->blocks_per_column;
    int block_shift = s->format == PIM_C_NVFP4 ? 4 : 5;
    int count = s->size_per_bank;

    if (!c_lut_built) {
        lut_build(&f, s->format, global);
        c_lut_built = 1;
    }
    const int lut_direct = s->format == PIM_C_NVFP4;

    for (int bank = bank_begin; bank < bank_end; ++bank) {
        unsigned scale = 127;
        volatile uint64_t *out = (volatile uint64_t *)
            (base + pim_c_bank_offset(bank, (int)dst_row, 0));
        int row = s->row, column = 0;
        int cached_row = -1, cached_scale_word = -1;
        uint64_t scale_word = 0;
        int scale_shift = 0;

        int delta = 0, scalable = !scale_bytes_per_column;
        unsigned lut_base = 0;

        int out_words = 0;

        for (int i = 0; i < count; ) {
            uint64_t col_base = pim_c_bank_offset(bank, row, column);
            const volatile uint64_t *packed_words = (const volatile uint64_t *)(base + col_base);
            uint64_t w0 = packed_words[0], w1 = packed_words[1];
            uint64_t w2 = packed_words[2], w3 = packed_words[3];

            if (scale_bytes_per_column) {
                int scale_byte = column * scale_bytes_per_column;
                if (row != cached_row || (scale_byte >> 3) != cached_scale_word) {
                    uint64_t scale_col_base = pim_c_bank_offset(bank, row, element_columns);
                    scale_word = *(const volatile uint64_t *)
                        (base + scale_col_base + (unsigned)(scale_byte & ~7));
                    cached_row = row;
                    cached_scale_word = scale_byte >> 3;
                }
                scale_shift = (scale_byte & 7) * 8;
            }

            int last = count - i < per_column ? count - i : per_column;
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
                    if (lut_direct) {
                        lut_base = scale << 4;
                    } else {
                        delta = ((int)scale - 127) << 7;
                        scalable = scale != 255 &&
                                   (int)scale >= 128 - c_lut_field_lo &&
                                   (int)scale <= 381 - c_lut_field_hi;
                    }
                }

                uint16_t value;
                if (lut_direct) {
                    value = c_lut16[lut_base | code];
                } else {
                    uint32_t entry = c_lut32[code];
                    value = scalable
                        ? (uint16_t)((unsigned)entry + ((unsigned)delta & (entry >> 16)))
                        : fast_decode(&f, code, scale, global);
                }
                result |= (uint64_t)value << (16 * lane);
                if (++lane == 4) {
                    *out++ = result;
                    result = 0;
                    lane = 0;
                    if ((++out_words & 255) == 0) {
                        out = (volatile uint64_t *)
                            (base + pim_c_bank_offset(bank, (int)(dst_row + (out_words >> 8)), 0));
                    }
                }
            }
            i += last;
            if (++column == element_columns) { column = 0; ++row; }
        }
    }
    return 1;
}

int pim_c_convert(uint8_t *base, const pim_csource_t *s, uint32_t dst_row)
{
    return pim_c_convert_range(base, s, dst_row, 0, 0);
}

int pim_c_convert_range_ext(uint8_t *base, const pim_csource_t *s, uint32_t dst_row,
                            int bank_begin, int bank_end, int lut_mode)
{
    if (lut_mode == 1)
        return convert_range_lut(base, s, dst_row, bank_begin, bank_end);
    if (lut_mode == 2)
        return pim_c_convert_range_rvv(base, s, dst_row, bank_begin, bank_end);
    return pim_c_convert_range(base, s, dst_row, bank_begin, bank_end);
}
