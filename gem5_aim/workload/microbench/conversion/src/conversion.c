/*
 * conversion: low-bit format conversion and PIM GEMV microbenchmark (M3).
 *
 * Evaluates the 8 low-bit formats (MXINT8, MXFP8-E4M3, MXFP8-E5M2,
 * MXFP6-E2M3, MXFP6-E3M2, MXFP4-E2M1, NVFP4, INT8) under input dimensions
 * (128, 1024) and reuse counts (1, 2, 4, 8).
 *
 * Regions (workload/common/bench.h):
 *   1 convert   CPU converts low-bit operands to BF16 in PIM DRAM
 *   2 pim       PIM issues BKGBUF -> MAC -> RD_REG commands
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>

#include "bench.h"
#include <gem5/pim/pim_codec.h>
#include "partition.h"

struct CEdge { unsigned code, scale; uint32_t global_bits; uint16_t expected; };
#ifdef PIM_USE_EXTERNAL_FIXTURE
#include <c_fixture.h>
#else
#include "c_fixture.h"
#endif

#define MAX_WORKERS 256

typedef struct {
    uint8_t *base;
    const pim_csource_t *weight;
    uint32_t bf_weight_row;
    uint32_t bf_input_row;
    int num_cores;
    int lut_mode;
    int reuse;
    int in_dim;
    int num_channels;
    int exp_mode;
    int banks_per_ch;
    _Atomic int phase; /* 0: convert, 1: pim */
} worker_arg_t;

static struct {
    int nworkers; /* num_cores - 1 */
    pthread_t th[MAX_WORKERS];
    _Atomic unsigned gen;
    _Atomic int done;
    _Atomic int stop;
    worker_arg_t *arg;
} c_pool;

static inline pim_coord_t
bank_coord_ch(uint32_t ch, uint32_t flat_bank, uint32_t slice, uint32_t col)
{
    pim_coord_t c = {0};
    c.ch = ch;
    c.unit = 0;
#if PIM_LAYOUT_BANKS_PER_GROUP > 1
    c.bank = flat_bank & (PIM_LAYOUT_BANKS_PER_GROUP - 1);
    uint32_t bg_val = flat_bank >> pim__log2(PIM_LAYOUT_BANKS_PER_GROUP);
#else
    c.bank = 0;
    uint32_t bg_val = flat_bank;
#endif
#if PIM_LAYOUT_BANK_GROUPS > 1
    c.bg = bg_val & (PIM_LAYOUT_BANK_GROUPS - 1);
    c.sid = bg_val >> pim__log2(PIM_LAYOUT_BANK_GROUPS);
#else
    c.bg = 0;
    c.sid = bg_val;
#endif
    c.row = slice;
    c.col = col;
    return c;
}

static inline uint64_t bank_offset_ch(int ch, int bank, int row, int col)
{
    pim_coord_t c = bank_coord_ch((uint32_t)ch, (uint32_t)bank, (uint32_t)row, (uint32_t)col);
    return pim_encode(&c);
}

static inline uint64_t bf16_offset_ch(int ch, uint32_t row_idx, int bank, int element)
{
    uint32_t elem = (uint32_t)element;
    uint32_t column = elem >> 4;
    return bank_offset_ch(ch, bank, (int)(row_idx + (column >> 6)), (int)(column & 63)) +
           (uint64_t)((elem & 15) << 1);
}

static inline uint64_t element_offset_ch(int ch, const pim_csource_t *s, int bank, int element)
{
    uint32_t elem = (uint32_t)element;
    uint32_t column = elem >> s->epc_shift;
    int offset = (int)(((elem & (uint32_t)s->epc_mask) * (uint32_t)s->bits) >> 3);
    int r = s->row;
    while (column >= (uint32_t)s->element_columns) {
        column -= (uint32_t)s->element_columns;
        r++;
    }
    return bank_offset_ch(ch, bank, r, (int)column) + (uint64_t)offset;
}

static inline uint64_t scale_offset_ch(int ch, const pim_csource_t *s, int bank, int element)
{
    if (!s->blocks_per_column) return bank_offset_ch(ch, 0, s->metadata_row, 0);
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
    return bank_offset_ch(ch, bank, r, s->element_columns + (int)(byte >> 5)) +
           (uint64_t)(byte & 31);
}

static inline void flush_bank_range(uint8_t *base, int bank, uint32_t start_row, int in_dim)
{
    int num_dst_rows = (in_dim + 1023) / 1024;
    for (int r = 0; r < num_dst_rows; ++r) {
        uint64_t a_row = pim_c_bank_offset(bank, (int)(start_row + r), 0);
        int elems = (r == num_dst_rows - 1 && (in_dim & 1023)) ? (in_dim & 1023) : 1024;
        pim_flush_range(base + a_row, elems * sizeof(uint16_t));
    }
}

static inline void convert_chunk(uint8_t *base, int ch, const pim_csource_t *s, uint32_t dst_row,
                                 int bank, int elem_offset, int lut_mode)
{
    (void)lut_mode;
    float global = 1.0f;
    if (s->metadata_row >= 0) {
        uint64_t ga = bank_offset_ch(ch, 0, s->metadata_row, 0);
        global = *(const volatile float *)(base + ga);
    }
    for (int k = 0; k < 32; ++k) {
        int i = elem_offset + k;
        int bit = (i % s->elements_per_column) * s->bits;
        uint64_t a = element_offset_ch(ch, s, bank, i);
        unsigned packed = (unsigned)base[a];
        if ((bit % 8) + s->bits > 8)
            packed |= ((unsigned)base[a + 1]) << 8;
        unsigned code = (packed >> (bit % 8)) & ((1u << s->bits) - 1);
        unsigned scale = 127;
        if (s->blocks_per_column) {
            uint64_t sa = scale_offset_ch(ch, s, bank, i);
            scale = (unsigned)base[sa];
        }
        uint16_t val = pim_c_decode_bf16_fast(s->format, code, scale, global);
        uint64_t ba = bf16_offset_ch(ch, dst_row, bank, i);
        *(volatile uint16_t *)(base + ba) = val;
    }
    pim_flush_range(base + bf16_offset_ch(ch, dst_row, bank, elem_offset), 32 * sizeof(uint16_t));
}

static void issue_pim_gemv_ch(uint8_t *base, int ch, uint32_t in_row, uint32_t w_row, int in_dim)
{
    int num_cols = in_dim >> 4; /* in_dim / 16 */
    /* 1. Copy input vector into Global Buffer */
    for (int col = 0; col < num_cols; col++) {
        pim_coord_t c = bank_coord_ch(ch, 0, in_row + (col >> 6), col & 63);
        void *p = (void *)(base + pim_encode(&c));
        pim_sb_mov_bkgbuf(p, 32);
    }
    /* 2. All-bank MAC against weights */
    for (int col = 0; col < num_cols; col++) {
        pim_coord_t c = bank_coord_ch(ch, 0, w_row + (col >> 6), col & 63);
        void *p = (void *)(base + pim_encode(&c));
        pim_ab_mac(p, 32);
    }
    /* 3. Read accumulator result */
    pim_coord_t reg_c = bank_coord_ch(ch, 0, PIM_LAYOUT_REG_ROW0, 0);
    void *reg_p = (void *)(base + pim_encode(&reg_c));
    uint8_t rx[32] = {0};
    pim_rd_reg_mem(reg_p, rx, 32);
}

static void do_core_work(int w, worker_arg_t *a)
{
    if (a->lut_mode == 3) {
        /* HW Codec: stream read compressed weights directly from DRAM for this core's assigned channel */
        int cores_per_ch = a->num_cores / a->num_channels;
        if (cores_per_ch < 1) cores_per_ch = 1;
        int my_ch = (a->num_channels == 1) ? 0 : (w / cores_per_ch);
        int local_w = (a->num_channels == 1) ? w : (w % cores_per_ch);
        if (local_w == 0 && my_ch < a->num_channels) {
            volatile uint64_t sum = 0;
            for (int b = 0; b < a->banks_per_ch; ++b) {
                uint64_t a_off = element_offset_ch(my_ch, a->weight, b, 0);
                int bytes = (a->in_dim * a->weight->bits) >> 3;
                volatile uint64_t *ptr = (volatile uint64_t *)(a->base + a_off);
                int words = bytes >> 3;
                for (int i = 0; i < words; ++i) {
                    sum += ptr[i];
                }
                if (a->weight->blocks_per_column) {
                    uint64_t sa = scale_offset_ch(my_ch, a->weight, b, 0);
                    int sbytes = (a->in_dim / (a->weight->format == PIM_C_NVFP4 ? 16 : 32));
                    volatile uint8_t *sptr = (volatile uint8_t *)(a->base + sa);
                    for (int s = 0; s < sbytes; ++s) {
                        sum += sptr[s];
                    }
                }
            }
            pim_fence();
        }
        return;
    }
    if (a->num_channels == 1) {
        if (a->num_cores <= 16) {
            const pim_c_partition_t *part = pim_c_get_partition(a->num_cores, w);
            if (part) {
                for (int v = 0; v < a->reuse; ++v) {
                    if (v == 0 && part->weight_bank_begin < part->weight_bank_end) {
                        pim_c_convert_range_ext(a->base, a->weight, a->bf_weight_row,
                                               part->weight_bank_begin, part->weight_bank_end,
                                               a->lut_mode);
                    }
                }
                if (part->weight_bank_begin < part->weight_bank_end) {
                    for (int b = part->weight_bank_begin; b < part->weight_bank_end; ++b) {
                        flush_bank_range(a->base, b, a->bf_weight_row, a->in_dim);
                    }
                }
                pim_fence();
            }
        } else {
            /* Chunk-based conversion for num_cores > 16 (32, 64, 128) */
            const pim_c_partition_t *part = pim_c_get_partition(a->num_cores, w);
            if (part) {
                int chunks_per_unit = a->in_dim / 32;
                int c_begin = (a->in_dim == 1024) ? part->chunk_begin_k1024 : part->chunk_begin_k128;
                int c_end = (a->in_dim == 1024) ? part->chunk_end_k1024 : part->chunk_end_k128;
                for (int v = 0; v < a->reuse; ++v) {
                    if (v == 0) {
                        for (int k = c_begin; k < c_end; ++k) {
                            int unit = k / chunks_per_unit;
                            int chunk_in_unit = k % chunks_per_unit;
                            int elem_offset = chunk_in_unit * 32;
                            convert_chunk(a->base, 0, a->weight, a->bf_weight_row, unit, elem_offset, a->lut_mode);
                        }
                    }
                }
                pim_fence();
            }
        }
    } else {
        /* Multi-channel conversion: cores distributed evenly across channels */
        int cores_per_ch = a->num_cores / a->num_channels;
        if (cores_per_ch < 1) cores_per_ch = 1;
        int my_ch = w / cores_per_ch;
        int local_w = w % cores_per_ch;
        if (my_ch < a->num_channels) {
            int chunks_per_unit = a->in_dim / 32;
            int total_units = a->banks_per_ch; /* weight banks only (input stays BF16) */
            int total_chunks = total_units * chunks_per_unit;
            int q = total_chunks / cores_per_ch;
            int r = total_chunks % cores_per_ch;
            int cnt = q + (local_w < r ? 1 : 0);
            int c_begin = local_w * q + (local_w < r ? local_w : r);
            int c_end = c_begin + cnt;

            for (int v = 0; v < a->reuse; ++v) {
                if (v == 0) {
                    for (int k = c_begin; k < c_end; ++k) {
                        int unit = k / chunks_per_unit;
                        int chunk_in_unit = k % chunks_per_unit;
                        int elem_offset = chunk_in_unit * 32;
                        convert_chunk(a->base, my_ch, a->weight, a->bf_weight_row, unit, elem_offset, a->lut_mode);
                    }
                }
            }
            pim_fence();
        }
    }
}

static void *c_worker_main(void *p)
{
    const int w = (int)(intptr_t)p; /* worker index 1 .. num_cores - 1 */
    unsigned seen = 0;
    for (;;) {
        unsigned g;
        while ((g = atomic_load_explicit(&c_pool.gen, memory_order_acquire)) == seen)
            ;
        seen = g;
        if (atomic_load_explicit(&c_pool.stop, memory_order_acquire))
            return NULL;

        worker_arg_t *a = c_pool.arg;
        int ph = atomic_load_explicit(&a->phase, memory_order_acquire);
        if (ph == 0) {
            do_core_work(w, a);
        } else if (ph == 1) {
            /* PIM region: leader core of each channel issues PIM commands */
            if (a->num_channels > 1) {
                int cores_per_ch = a->num_cores / a->num_channels;
                if (cores_per_ch < 1) cores_per_ch = 1;
                int my_ch = w / cores_per_ch;
                int local_w = w % cores_per_ch;
                if (local_w == 0 && my_ch < a->num_channels) {
                    for (int v = 0; v < a->reuse; ++v) {
                        issue_pim_gemv_ch(a->base, my_ch, a->bf_input_row, a->bf_weight_row, a->in_dim);
                    }
                }
            }
        }
        atomic_fetch_add_explicit(&c_pool.done, 1, memory_order_release);
    }
}

static void c_pool_start(int num_cores, worker_arg_t *arg)
{
    c_pool.nworkers = num_cores - 1;
    if (c_pool.nworkers <= 0) return;
    c_pool.arg = arg;
    atomic_store_explicit(&c_pool.gen, 0, memory_order_relaxed);
    atomic_store_explicit(&c_pool.done, 0, memory_order_relaxed);
    atomic_store_explicit(&c_pool.stop, 0, memory_order_relaxed);
    for (int w = 1; w < num_cores; ++w) {
        if (pthread_create(&c_pool.th[w - 1], NULL, c_worker_main, (void *)(intptr_t)w)) {
            fprintf(stderr, "pthread_create failed for worker %d\n", w);
            exit(2);
        }
    }
}

static void c_pool_run(void)
{
    if (c_pool.nworkers <= 0) return;
    atomic_store_explicit(&c_pool.done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&c_pool.gen, 1, memory_order_release);
}

static void c_pool_wait(void)
{
    if (c_pool.nworkers <= 0) return;
    while (atomic_load_explicit(&c_pool.done, memory_order_acquire) < c_pool.nworkers)
        ;
}

static void c_pool_stop(void)
{
    if (c_pool.nworkers <= 0) return;
    atomic_store_explicit(&c_pool.stop, 1, memory_order_release);
    atomic_fetch_add_explicit(&c_pool.gen, 1, memory_order_release);
    for (int i = 0; i < c_pool.nworkers; ++i)
        pthread_join(c_pool.th[i], NULL);
}

static int parse_format(const char *s)
{
    if (!s) return 0;
    if (strcmp(s, "mxint8") == 0 || strcmp(s, "0") == 0) return PIM_C_MXINT8;
    if (strcmp(s, "e4m3") == 0 || strcmp(s, "1") == 0) return PIM_C_E4M3;
    if (strcmp(s, "e5m2") == 0 || strcmp(s, "2") == 0) return PIM_C_E5M2;
    if (strcmp(s, "e2m3") == 0 || strcmp(s, "3") == 0) return PIM_C_E2M3;
    if (strcmp(s, "e3m2") == 0 || strcmp(s, "4") == 0) return PIM_C_E3M2;
    if (strcmp(s, "e2m1") == 0 || strcmp(s, "5") == 0) return PIM_C_E2M1;
    if (strcmp(s, "nvfp4") == 0 || strcmp(s, "6") == 0) return PIM_C_NVFP4;
    if (strcmp(s, "int8") == 0 || strcmp(s, "7") == 0) return PIM_C_INT8;
    return atoi(s);
}

static inline pim_coord_t
bank_coord(uint32_t flat_bank, uint32_t slice, uint32_t col)
{
    pim_coord_t c = {0};
    c.ch = 0;
    c.unit = 0;
#if PIM_LAYOUT_BANKS_PER_GROUP > 1
    c.bank = flat_bank & (PIM_LAYOUT_BANKS_PER_GROUP - 1);
    uint32_t bg_val = flat_bank >> pim__log2(PIM_LAYOUT_BANKS_PER_GROUP);
#else
    c.bank = 0;
    uint32_t bg_val = flat_bank;
#endif
#if PIM_LAYOUT_BANK_GROUPS > 1
    c.bg = bg_val & (PIM_LAYOUT_BANK_GROUPS - 1);
    c.sid = bg_val >> pim__log2(PIM_LAYOUT_BANK_GROUPS);
#else
    c.bg = 0;
    c.sid = bg_val;
#endif
    c.row = slice;
    c.col = col;
    return c;
}

static void prepare_ch(uint8_t *base, int ch, const pim_csource_t *s, int operand, int banks)
{
    for (int bank = 0; bank < banks; ++bank) {
        for (int row = 0; row < s->rows; ++row) {
            uint64_t a = bank_offset_ch(ch, bank, s->row + row, 0);
            memset(base + a, 0, 2048);
        }
        for (int i = 0; i < s->size_per_bank; ++i) {
            int bit = (i % s->elements_per_column) * s->bits;
            uint64_t a = element_offset_ch(ch, s, bank, i);
            unsigned packed = c_codes[s->format][operand][i % 128] << (bit % 8);
            base[a] |= packed & 255;
            if (bit % 8 + s->bits > 8) base[a + 1] |= packed >> 8;
            int block = s->format == PIM_C_NVFP4 ? 16 : 32;
            if (s->blocks_per_column && i % block == 0) {
                uint64_t sa = scale_offset_ch(ch, s, bank, i);
                base[sa] = c_scales[s->format][operand][(i % 128) / block];
            }
        }
        if (s->bits == 6) {
            int cols = (s->size_per_bank + 31) / 32;
            for (int col = 0; col < cols; ++col) {
                uint64_t a = element_offset_ch(ch, s, bank, col * 32);
                for (int byte = 24; byte < 32; ++byte) base[a + byte] = 0xa5;
            }
        }
    }
    if (s->metadata_row >= 0) {
        union { uint32_t bits; float value; } scale = { .bits = c_global[operand] };
        uint64_t a = bank_offset_ch(ch, 0, s->metadata_row, 0);
        *(volatile float *)(base + a) = scale.value;
    }
}

static void prepare_bf16_input_ch(uint8_t *base, int ch, uint32_t bf_input_row, int in_dim)
{
    int in_rows = (in_dim + 1023) / 1024;
    for (int r = 0; r < in_rows; ++r) {
        memset(base + bank_offset_ch(ch, 0, (int)(bf_input_row + r), 0), 0, 2048);
    }
    for (int i = 0; i < in_dim; ++i) {
        uint64_t ba = bf16_offset_ch(ch, bf_input_row, 0, i);
        *(volatile uint16_t *)(base + ba) = c_input_bf16[i % 128];
    }
}

static int verify_bf16_input_ch(const uint8_t *base, int ch, uint32_t bf_input_row, int in_dim)
{
    for (int i = 0; i < in_dim; ++i) {
        uint64_t ba = bf16_offset_ch(ch, bf_input_row, 0, i);
        uint16_t got = *(const volatile uint16_t *)(base + ba);
        uint16_t want = c_input_bf16[i % 128];
        if (got != want) {
            fprintf(stderr, "C_INPUT_MISMATCH ch=%d elem=%d got=%04x want=%04x\n",
                    ch, i, got, want);
            return 0;
        }
    }
    return 1;
}

static void prepare(uint8_t *base, const pim_csource_t *s, int operand)
{
    int banks = s->mode == 0 ? 16 : 1;
    prepare_ch(base, 0, s, operand, banks);
}

static int verify_ch(const uint8_t *base, int ch, const pim_csource_t *s, uint32_t dst_row, int operand, int banks)
{
    for (int bank = 0; bank < banks; ++bank) {
        for (int i = 0; i < s->size_per_bank; ++i) {
            uint64_t ba = bf16_offset_ch(ch, dst_row, bank, i);
            uint16_t got = *(const volatile uint16_t *)(base + ba);
            uint16_t want = c_expected[s->format][operand][i % 128];
            if (got != want) {
                fprintf(stderr, "C_MISMATCH ch=%d op=%d bank=%d elem=%d got=%04x want=%04x\n",
                        ch, operand, bank, i, got, want);
                return 0;
            }
        }
    }
    return 1;
}

static int verify(const uint8_t *base, const pim_csource_t *s, uint32_t dst_row, int operand)
{
    int banks = s->mode == 0 ? 16 : 1;
    return verify_ch(base, 0, s, dst_row, operand, banks);
}

static int verify_source_ch(const uint8_t *base, int ch, const pim_csource_t *s, int operand, int banks)
{
    for (int bank = 0; bank < banks; ++bank) {
        for (int i = 0; i < s->size_per_bank; ++i) {
            int bit = (i % s->elements_per_column) * s->bits;
            uint64_t a = element_offset_ch(ch, s, bank, i);
            unsigned packed = base[a];
            if (bit % 8 + s->bits > 8) packed |= (unsigned)base[a + 1] << 8;
            unsigned code = (packed >> (bit % 8)) & ((1u << s->bits) - 1);
            if (code != c_codes[s->format][operand][i % 128]) return 0;
            int block = s->format == PIM_C_NVFP4 ? 16 : 32;
            if (s->blocks_per_column && i % block == 0) {
                uint64_t sa = scale_offset_ch(ch, s, bank, i);
                if (base[sa] != c_scales[s->format][operand][(i % 128) / block]) return 0;
            }
        }
        if (s->bits == 6) {
            for (int col = 0; col < (s->size_per_bank + 31) / 32; ++col) {
                for (int byte = 24; byte < 32; ++byte) {
                    if (base[element_offset_ch(ch, s, bank, col * 32) + byte] != 0xa5) return 0;
                }
            }
        }
    }
    if (s->metadata_row >= 0) {
        uint64_t a = bank_offset_ch(ch, 0, s->metadata_row, 0);
        if (*(const volatile uint32_t *)(base + a) != c_global[operand]) return 0;
    }
    return 1;
}

static int verify_source(const uint8_t *base, const pim_csource_t *s, int operand)
{
    int banks = s->mode == 0 ? 16 : 1;
    return verify_source_ch(base, 0, s, operand, banks);
}

static void issue_pim_gemv(uint8_t *base, uint32_t in_row, uint32_t w_row, int in_dim)
{
    int num_cols = in_dim >> 4; /* in_dim / 16 */
    /* 1. Copy input vector into Global Buffer */
    for (int col = 0; col < num_cols; col++) {
        pim_coord_t c = bank_coord(0, in_row + (col >> 6), col & 63);
        void *p = (void *)(base + pim_encode(&c));
        pim_sb_mov_bkgbuf(p, 32);
    }
    /* 2. All-bank MAC against weights */
    for (int col = 0; col < num_cols; col++) {
        pim_coord_t c = bank_coord(0, w_row + (col >> 6), col & 63);
        void *p = (void *)(base + pim_encode(&c));
        pim_ab_mac(p, 32);
    }
    /* 3. Read accumulator result */
    pim_coord_t reg_c = bank_coord(0, PIM_LAYOUT_REG_ROW0, 0);
    void *reg_p = (void *)(base + pim_encode(&reg_c));
    uint8_t rx[32] = {0};
    pim_rd_reg_mem(reg_p, rx, 32);
}

int main(int argc, char **argv)
{
    int format = PIM_C_MXINT8;
    int in_dim = 128;
    int reuse = 1;
    int baseline = 0;
    int num_cores = 1;
    int lut_mode = 0;
    int num_channels = 1;
    int exp_mode = 1;

    if (argc > 1) format = parse_format(argv[1]);
    if (argc > 2) in_dim = atoi(argv[2]);
    if (argc > 3) reuse = atoi(argv[3]);
    if (argc > 4) baseline = atoi(argv[4]);
    if (argc > 5) num_cores = atoi(argv[5]);
    if (argc > 6) lut_mode = atoi(argv[6]);
    if (argc > 7) num_channels = atoi(argv[7]);
    if (argc > 8) exp_mode = atoi(argv[8]);
    if (num_cores < 1) num_cores = 1;
    if (num_channels < 1) num_channels = 1;
    if (exp_mode < 1) exp_mode = 1;

    if (num_cores > MAX_WORKERS) {
        fprintf(stderr, "Error: num_cores (%d) exceeds MAX_WORKERS (%d)\n", num_cores, MAX_WORKERS);
        return 2;
    }
    if (num_channels == 1 && !pim_c_get_partition(num_cores, 0)) {
        fprintf(stderr, "Error: unsupported core count %d for single channel\n", num_cores);
        return 2;
    }

    mb_check(pim_init(NULL), "pim_init");
    uint8_t *base = (uint8_t *)pim_region_base();

    int banks_per_ch = 16;
    if (num_channels > 1) {
        if (exp_mode == 1) {
            banks_per_ch = 16 / num_channels;
            if (banks_per_ch < 1) banks_per_ch = 1;
        } else {
            banks_per_ch = 16;
        }
    }

    pim_csource_t weight;
    int next_row = 0;
    if (!pim_c_source_init(&weight, (enum pim_cformat)format, in_dim * banks_per_ch, 0, next_row, &next_row)) {
        fprintf(stderr, "Failed to initialize source structures\n");
        pim_finalize();
        return 1;
    }

    int in_rows = (in_dim + 1023) / 1024;
    uint32_t bf_input_row = (uint32_t)next_row;
    next_row += in_rows;
    uint32_t bf_weight_row = (uint32_t)next_row;
    next_row += in_rows;
    if (next_row > (int)PIM_LAYOUT_ROWS) {
        fprintf(stderr, "Allocation exceeded PIM rows: %d > %d\n", next_row, (int)PIM_LAYOUT_ROWS);
        pim_finalize();
        return 1;
    }

    if (num_channels == 1) {
        prepare_bf16_input_ch(base, 0, bf_input_row, in_dim);
        prepare(base, &weight, 1);
    } else {
        for (int c = 0; c < num_channels; ++c) {
            prepare_bf16_input_ch(base, c, bf_input_row, in_dim);
            prepare_ch(base, c, &weight, 1, banks_per_ch);
        }
    }

    int ok = 1;

    if (lut_mode == 3) {
        /* HW Codec: Pre-populate decoded BF16 rows and flush compressed weight cache lines */
        if (num_channels == 1) {
            ok &= pim_c_convert(base, &weight, bf_weight_row);
            for (int b = 0; b < 16; ++b) {
                uint64_t a_off = element_offset_ch(0, &weight, b, 0);
                pim_flush_range(base + a_off, (in_dim * weight.bits) >> 3);
            }
        } else {
            for (int c = 0; c < num_channels; ++c) {
                for (int b = 0; b < banks_per_ch; ++b) {
                    for (int k = 0; k < in_dim; k += 32) {
                        convert_chunk(base, c, &weight, bf_weight_row, b, k, 0);
                    }
                    uint64_t a_off = element_offset_ch(c, &weight, b, 0);
                    pim_flush_range(base + a_off, (in_dim * weight.bits) >> 3);
                }
            }
        }
        pim_fence();
    }

    if (baseline == 1) {
        ok &= pim_c_convert(base, &weight, bf_weight_row);
        MB_REGION("pim") {
            for (int v = 0; v < reuse; ++v) {
                issue_pim_gemv(base, bf_input_row, bf_weight_row, in_dim);
            }
        }
    } else if (num_cores == 1 && num_channels == 1) {
        /* Single core execution (weight-only conversion; input activation stays BF16) */
        if (lut_mode == 0) {
            MB_REGION("convert") {
                ok &= pim_c_convert(base, &weight, bf_weight_row);
            }
        } else if (lut_mode == 1) {
            MB_REGION("convert") {
                float gval = 1.0f;
                if (format == PIM_C_INT8 || format == PIM_C_NVFP4) {
                    uint64_t ga = pim_c_bank_offset(0, weight.metadata_row, 0);
                    gval = *(const volatile float *)(base + ga);
                }
                pim_c_lut_build((enum pim_cformat)format, gval);
                ok &= pim_c_convert_range_ext(base, &weight, bf_weight_row, 0, 16, 1);
            }
        } else if (lut_mode == 2) {
            /* lut_mode == 2: RVV vector accelerated decode (M7) */
            MB_REGION("convert") {
                ok &= pim_c_convert_range_rvv(base, &weight, bf_weight_row, 0, 16);
            }
        } else {
            /* lut_mode == 3: HW Codec single core */
            worker_arg_t warg = {
                .base = base, .weight = &weight,
                .bf_weight_row = bf_weight_row, .bf_input_row = bf_input_row,
                .num_cores = 1, .lut_mode = 3, .reuse = reuse, .in_dim = in_dim,
                .num_channels = 1, .exp_mode = exp_mode, .banks_per_ch = 16, .phase = 0
            };
            MB_REGION("convert") {
                do_core_work(0, &warg);
            }
        }
        MB_REGION("pim") {
            for (int v = 0; v < reuse; ++v) {
                issue_pim_gemv(base, bf_input_row, bf_weight_row, in_dim);
            }
        }
    } else {
        /* Multi-core parallel bank/chunk conversion */
        worker_arg_t warg = {
            .base = base,
            .weight = &weight,
            .bf_weight_row = bf_weight_row,
            .bf_input_row = bf_input_row,
            .num_cores = num_cores,
            .lut_mode = lut_mode,
            .reuse = reuse,
            .in_dim = in_dim,
            .num_channels = num_channels,
            .exp_mode = exp_mode,
            .banks_per_ch = banks_per_ch,
            .phase = 0
        };
        c_pool_start(num_cores, &warg);

        MB_REGION("convert") {
            if (lut_mode == 1) {
                float gval = 1.0f;
                if (format == PIM_C_INT8 || format == PIM_C_NVFP4) {
                    uint64_t ga = pim_c_bank_offset(0, weight.metadata_row, 0);
                    gval = *(const volatile float *)(base + ga);
                }
                pim_c_lut_build((enum pim_cformat)format, gval);
            }
            c_pool_run();
            do_core_work(0, &warg);
            c_pool_wait();
        }

        MB_REGION("pim") {
            if (num_channels > 1) {
                atomic_store_explicit(&warg.phase, 1, memory_order_release);
                c_pool_run();
                for (int v = 0; v < reuse; ++v) {
                    issue_pim_gemv_ch(base, 0, bf_input_row, bf_weight_row, in_dim);
                }
                c_pool_wait();
            } else {
                for (int v = 0; v < reuse; ++v) {
                    issue_pim_gemv(base, bf_input_row, bf_weight_row, in_dim);
                }
            }
        }

        c_pool_stop();
    }

    if (num_channels == 1) {
        ok &= verify_bf16_input_ch(base, 0, bf_input_row, in_dim);
        ok &= verify(base, &weight, bf_weight_row, 1);
        ok &= verify_source(base, &weight, 1);
    } else {
        for (int c = 0; c < num_channels; ++c) {
            ok &= verify_bf16_input_ch(base, c, bf_input_row, in_dim);
            ok &= verify_ch(base, c, &weight, bf_weight_row, 1, banks_per_ch);
            ok &= verify_source_ch(base, c, &weight, 1, banks_per_ch);
        }
    }

    for (int i = 0; i < 16; ++i) {
        const struct CEdge *edge = &c_edges[format][i];
        union { uint32_t bits; float value; } g = { .bits = edge->global_bits };
        if (pim_c_decode_bf16((enum pim_cformat)format, edge->code, edge->scale, g.value) != edge->expected)
            ok = 0;
    }

    if (num_channels == 1) {
        for (int w = 0; w < num_cores; ++w) {
            const pim_c_partition_t *p = pim_c_get_partition(num_cores, w);
            if (p) {
                printf("CORE_PART core=%d units=%d elems=%d\n",
                       w, p->unit_count, p->unit_count * in_dim);
            }
        }
    } else {
        int cores_per_ch = num_cores / num_channels;
        for (int w = 0; w < num_cores; ++w) {
            int local_w = w % cores_per_ch;
            int chunks_per_unit = in_dim / 32;
            int total_units = banks_per_ch;
            int total_chunks = total_units * chunks_per_unit;
            int q = total_chunks / cores_per_ch;
            int r = total_chunks % cores_per_ch;
            int cnt = q + (local_w < r ? 1 : 0);
            printf("CORE_PART core=%d ch=%d units=%d chunks=%d elems=%d\n",
                   w, w / cores_per_ch, total_units, cnt, cnt * 32);
        }
    }

    printf("C_RUN profile=%d dim=%d out=%d reuse=%d baseline=%d cores=%d channels=%d lut=%d bits=%s\n",
           format, in_dim, banks_per_ch * num_channels, reuse, baseline, num_cores, num_channels, lut_mode, ok ? "PASS" : "FAIL");
    printf("wrong: %d\n", ok ? 0 : 1);

    pim_finalize();
    return !ok;
}
