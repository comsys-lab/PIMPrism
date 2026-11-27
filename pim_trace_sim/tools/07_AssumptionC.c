#include "assumption_c.h"
#include <string.h>
struct CEdge { unsigned code, scale; uint32_t global_bits; uint16_t expected; };
#include "c_fixture.h"

#ifndef C_PROFILE
#define C_PROFILE C_MXINT8
#endif
#ifndef C_IN_DIM
#define C_IN_DIM 128
#endif
#ifndef C_REUSE
#define C_REUSE 1
#endif
#ifndef C_RECONVERT_WEIGHT
#define C_RECONVERT_WEIGHT 0
#endif

static void prepare(PIM_MANAGER *m, const CSource *s, int operand)
{
    volatile uint8_t *base = (volatile uint8_t *)m->pim_base;
    int banks = s->mode == 0 ? NUM_BGS * NUM_BANKS : 1;
    for (int bank = 0; bank < banks; ++bank) {
        /* Include padding in preparation only, with a sentinel for FP6. */
        for (int row = 0; row < s->rows; ++row) {
            uint64_t a = addr_gen(0, 0, bank / NUM_BANKS, bank % NUM_BANKS, s->row + row, 0);
            for (int byte = 0; byte < 2048; ++byte) base[a + byte] = 0;
        }
        for (int i = 0; i < s->size_per_bank; ++i) {
            int bit = (i % s->elements_per_column) * s->bits;
            uint64_t a = c_element_address(s, bank, i);
            unsigned packed = c_codes[s->format][operand][i % 128] << (bit % 8);
            base[a] |= packed & 255;
            if (bit % 8 + s->bits > 8) base[a + 1] |= packed >> 8;
            int block = s->format == C_NVFP4 ? 16 : 32;
            if (s->blocks_per_column && i % block == 0)
                base[c_scale_address(s, bank, i)] = c_scales[s->format][operand][(i % 128) / block];
        }
        if (s->bits == 6) {
            int cols = (s->size_per_bank + 31) / 32;
            for (int col = 0; col < cols; ++col) {
                uint64_t a = c_element_address(s, bank, col * 32);
                for (int byte = 24; byte < 32; ++byte) base[a + byte] = 0xa5;
            }
        }
    }
    if (s->metadata_row >= 0) {
        union { uint32_t bits; float value; } scale = { .bits = c_global[operand] };
        uint64_t a = addr_gen(0, 0, 0, 0, s->metadata_row, 0);
        *(volatile float *)(base + a) = scale.value;
    }
}

static int verify(PIM_MANAGER *m, const CSource *s, const PIM_BUFFER *dst, int operand)
{
    volatile uint8_t *base = (volatile uint8_t *)m->pim_base;
    int banks = s->mode == 0 ? NUM_BGS * NUM_BANKS : 1;
    for (int bank = 0; bank < banks; ++bank)
        for (int i = 0; i < s->size_per_bank; ++i) {
            uint16_t got = *(volatile uint16_t *)(base + c_bf16_address(dst, bank, i));
            uint16_t want = c_expected[s->format][operand][i % 128];
            if (got != want) {
                printf("C_MISMATCH operand=%d bank=%d element=%d got=%04x expected=%04x\n",
                       operand, bank, i, got, want);
                return 0;
            }
        }
    return 1;
}

static int verify_source(PIM_MANAGER *m, const CSource *s, int operand)
{
    volatile uint8_t *base = (volatile uint8_t *)m->pim_base;
    int banks = s->mode == 0 ? NUM_BGS * NUM_BANKS : 1;
    for (int bank = 0; bank < banks; ++bank) {
        for (int i = 0; i < s->size_per_bank; ++i) {
            int bit = (i % s->elements_per_column) * s->bits;
            uint64_t a = c_element_address(s, bank, i);
            unsigned packed = base[a];
            if (bit % 8 + s->bits > 8) packed |= (unsigned)base[a + 1] << 8;
            unsigned code = (packed >> (bit % 8)) & ((1u << s->bits) - 1);
            if (code != c_codes[s->format][operand][i % 128]) return 0;
            int block = s->format == C_NVFP4 ? 16 : 32;
            if (s->blocks_per_column && i % block == 0 &&
                base[c_scale_address(s, bank, i)] != c_scales[s->format][operand][(i % 128) / block])
                return 0;
        }
        if (s->bits == 6)
            for (int col = 0; col < (s->size_per_bank + 31) / 32; ++col)
                for (int byte = 24; byte < 32; ++byte)
                    if (base[c_element_address(s, bank, col * 32) + byte] != 0xa5) return 0;
    }
    if (s->metadata_row >= 0 &&
        *(volatile uint32_t *)(base + addr_gen(0, 0, 0, 0, s->metadata_row, 0)) != c_global[operand])
        return 0;
    return 1;
}

int main(void)
{
    PIM_MANAGER *m = PIMregister(1);
    if (!m) return 1;
    const int banks = NUM_BGS * NUM_BANKS;
    CSource input, weight;
    if (!c_source_alloc(m, &input, C_PROFILE, C_IN_DIM, 2) ||
        !c_source_alloc(m, &weight, C_PROFILE, C_IN_DIM * banks, 0)) return 1;
    PIM_BUFFER *bf_input = PIMmalloc(m, C_IN_DIM, 2);
    PIM_BUFFER *bf_weight = PIMmalloc(m, C_IN_DIM * banks, 0);
    if (!bf_input || !bf_weight || m->next_idx > NUM_ROWS) return 1;
    prepare(m, &input, 0);
    prepare(m, &weight, 1);
    uint16_t output[16] = {0};
    int ok = 1;

    /* Tail padding is preparation; all valid elements are converted inside
     * the window. Existing input loading reads all 64 columns. */
    int input_capacity = ((C_IN_DIM + ROW_SIZE - 1) / ROW_SIZE) * ROW_SIZE;
    for (int i = C_IN_DIM; i < input_capacity; ++i)
        *(volatile uint16_t *)((volatile uint8_t *)m->pim_base +
                              c_bf16_address(bf_input, 0, i)) = 0;
#if defined(C_BF16_BASELINE) && C_BF16_BASELINE
    ok &= c_convert(m, &weight, bf_weight);
    ok &= c_convert(m, &input, bf_input);
    asm volatile("fence rw,rw" ::: "memory");
    SIM_START();
    for (int vector = 0; vector < C_REUSE; ++vector) {
        ok &= PIMgemv(m, bf_input, bf_weight, output, 1, 1, 1, C_IN_DIM, banks);
    }
    SIM_STOP();
#else
    SIM_START();
    for (int vector = 0; vector < C_REUSE; ++vector) {
        if (vector == 0 || C_RECONVERT_WEIGHT)
            ok &= c_convert(m, &weight, bf_weight);
        ok &= c_convert(m, &input, bf_input);
        asm volatile("fence rw,rw" ::: "memory");
        ok &= PIMgemv(m, bf_input, bf_weight, output, 1, 1, 1, C_IN_DIM, banks);
    }
    SIM_STOP();
#endif

#if defined(C_DECODE_STUB) && C_DECODE_STUB
    /* The stub decode writes a value that is not the converted one, so the
     * element check cannot run.  The source check still has to: the loop must
     * read the packed operands and leave them alone. */
    (void)verify;
#else
    ok &= verify(m, &input, bf_input, 0);
    ok &= verify(m, &weight, bf_weight, 1);
#endif
    ok &= verify_source(m, &input, 0);
    ok &= verify_source(m, &weight, 1);
    /* Functional RISC-V edge checks outside the measured window. Conversion
     * of both packed PIM operands above is the timed, ordinary-memory path. */
    for (int i = 0; i < 16; ++i) {
        const struct CEdge *edge = &c_edges[C_PROFILE][i];
        union { uint32_t bits; float value; } global = { .bits = edge->global_bits };
        if (c_decode_bf16(C_PROFILE, edge->code, edge->scale, global.value) != edge->expected)
            ok = 0;
    }
#if defined(C_DECODE_STUB) && C_DECODE_STUB
    const char *bits = ok ? "STUB" : "FAIL";   /* elements were not checked */
#else
    const char *bits = ok ? "PASS" : "FAIL";
#endif
    printf("C_RUN profile=%d dim=%d out=%d reuse=%d reconvert=%d colwise=%d baseline=%d "
           "lut=%d stub=%d bits=%s result=%04x\n",
           C_PROFILE, C_IN_DIM, banks, C_REUSE, C_RECONVERT_WEIGHT,
#if defined(C_COLWISE_CONVERT) && C_COLWISE_CONVERT
           1,
#else
           0,
#endif
#if defined(C_BF16_BASELINE) && C_BF16_BASELINE
           1,
#else
           0,
#endif
#if defined(C_LUT_DECODE) && C_LUT_DECODE
           1,
#else
           0,
#endif
#if defined(C_DECODE_STUB) && C_DECODE_STUB
           1,
#else
           0,
#endif
           bits, output[0]);
    printf("C_LAYOUT input_src=%d:%d weight_src=%d:%d input_meta=%d weight_meta=%d "
           "input_bf16=%d weight_bf16=%d scratch_reserved_bytes=%d "
           "scratch_payload_bytes=%d scratch_allocator_reserved_bytes=%d "
           "total_allocator_reserved_bytes=%d\n",
           input.row, input.rows, weight.row, weight.rows,
           input.metadata_row, weight.metadata_row, bf_input->row_idx, bf_weight->row_idx,
           ((C_IN_DIM + ROW_SIZE - 1) / ROW_SIZE) * 2048 * (banks + 1),
           C_IN_DIM * (banks + 1) * 2,
           (m->next_idx - bf_input->row_idx) * banks * 2048,
           m->next_idx * banks * 2048);
    PIMfree(bf_input);
    PIMfree(bf_weight);
    PIMremove(m);
    return !ok;
}
