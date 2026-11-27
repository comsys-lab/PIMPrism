/* Host-side check that every conversion path writes the same BF16 bits.  Build
 * once per path and compare the digests:
 *
 *   # element-granular reference, word-extraction column path, table decode
 *   for flags in "" "-DC_COLWISE_CONVERT=1" "-DC_COLWISE_CONVERT=1 -DC_LUT_DECODE=1"; do
 *     gcc -O2 -DC_FAST_CONVERT=1 $flags -Itools -o check_colwise \
 *         tests/check_colwise_convert.c tools/assumption_c.c \
 *         tools/pim_function.c tools/function.c -lm
 *     ./check_colwise
 *   done
 *
 * All three must print the same digest per format.  The path a build took is in
 * the first field, so a mistaken pair of identical builds is visible.
 * -DC_DECODE_STUB=1 is the exception: it writes a value that is not the decoded
 * one, so its digests are expected to differ. */
#include "assumption_c.h"
#include <stdio.h>
#include <sys/mman.h>

#define DIM 128
#define BANKS (NUM_BGS * NUM_BANKS)

static const char *name[] = { "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2",
                              "MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1",
                              "NVFP4", "INT8" };

/* FNV-1a over the converted BF16 bytes.  Any single flipped bit shows up. */
static unsigned long long digest(const unsigned char *p, int bytes)
{
    unsigned long long h = 1469598103934665603ULL;
    for (int i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int main(void)
{
    /* The flat address of the top bank's last row, with room for the rows the
     * conversion writes past the source. */
    size_t span = (size_t)5 << 30;
    void *map = mmap(NULL, span, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (map == MAP_FAILED) {
        printf("FAIL: cannot map %zu bytes\n", span);
        return 1;
    }
    PIM_MANAGER m = { .pim_base = (volatile uint16_t *)map, .ch_begin = 0,
                      .ch_end = 1, .next_idx = 0,
                      .map_base = map, .map_size = span };
#if defined(C_DECODE_STUB) && C_DECODE_STUB
    const char *path = "stub";    /* output is wrong on purpose; digests differ */
#elif defined(C_LUT_DECODE) && C_LUT_DECODE
    const char *path = "lut";
#elif defined(C_COLWISE_CONVERT) && C_COLWISE_CONVERT
    const char *path = "column";
#else
    const char *path = "element";
#endif
    for (int profile = 0; profile < C_FORMAT_COUNT; ++profile) {
        m.next_idx = 0;
        CSource input, weight;
        if (!c_source_alloc(&m, &input, profile, DIM, 2) ||
            !c_source_alloc(&m, &weight, profile, DIM * BANKS, 0)) {
            printf("FAIL: allocation, profile %d\n", profile);
            return 1;
        }
        PIM_BUFFER bf_input = { .size = DIM, .size_per_bank = DIM, .mode = 2,
                                .row_idx = m.next_idx++ };
        PIM_BUFFER bf_weight = { .size = DIM * BANKS, .size_per_bank = DIM,
                                 .mode = 0, .row_idx = m.next_idx++ };
        /* Fill every source row of every bank, element and scale columns
         * alike.  Both paths read the same bytes, so any fill compares them. */
        unsigned state = 0x12345678u + (unsigned)profile;
        for (int bank = 0; bank < BANKS; ++bank)
            for (int row = 0; row < m.next_idx; ++row) {
                unsigned char *p = (unsigned char *)map +
                    addr_gen(0, 0, bank / NUM_BANKS, bank % NUM_BANKS, row, 0);
                for (int byte = 0; byte < 2048; ++byte) {
                    state = state * 1103515245u + 12345u;
                    p[byte] = (unsigned char)(state >> 16);
                }
            }
        /* A tensor-scale format reads a binary32 from its metadata row, and
         * c_convert rejects a non-finite or non-positive one for INT8. */
        if (input.metadata_row >= 0)
            *(float *)((char *)map + addr_gen(0, 0, 0, 0, input.metadata_row, 0)) = 1.25f;
        if (weight.metadata_row >= 0)
            *(float *)((char *)map + addr_gen(0, 0, 0, 0, weight.metadata_row, 0)) = 0.75f;
        if (!c_convert(&m, &input, &bf_input) ||
            !c_convert(&m, &weight, &bf_weight)) {
            printf("FAIL: conversion, profile %d\n", profile);
            return 1;
        }
        unsigned long long h = 1469598103934665603ULL;
        for (int bank = 0; bank < BANKS; ++bank)
            h ^= digest((unsigned char *)map +
                        addr_gen(0, 0, bank / NUM_BANKS, bank % NUM_BANKS,
                                 bf_weight.row_idx, 0), DIM * 2);
        h ^= digest((unsigned char *)map +
                    addr_gen(0, 0, 0, 0, bf_input.row_idx, 0), DIM * 2);
        printf("%s %-11s %016llx\n", path, name[profile], h);
    }
    return 0;
}
