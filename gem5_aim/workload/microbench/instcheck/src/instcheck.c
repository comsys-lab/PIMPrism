/*
 * instcheck: issue every PIM instruction (including all 17 AiM commands)
 * with distinct request counts and verify the new AF / BG4 / bias / AFLUT
 * functional paths.
 *
 * Regions (one stats.txt block each, workload/common/bench.h):
 *   1 instcheck   issues all 25 PimOp instructions with distinct counts
 *                 (1..22, 26, 24, 25 -> 328 total requests) covering all
 *                 16 Ramulator2 PimClass counters with unique non-zero sums.
 * After the measured region closes, a separate functional check verifies
 * numerical results of WrBias, AbWrAflut, Bg4Mac, Bg4Af, SbAf, AbAf, and RdAf.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "bench.h"

/* Distinct issue counts per PimOp: count == enum index, except WrBias = 26
 * so every PimClass total (3, 7, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
 * 25, 38, 41, 44) is also pairwise distinct and strictly positive. */
enum {
    N_SB_EWADD = 1,
    N_SB_EWMUL = 2,
    N_SB_EWADD_GBUF = 3,
    N_SB_EWMUL_GBUF = 4,
    N_SB_MAC = 5,
    N_SB_MOV_BKGBUF = 6,
    N_SB_MOV_GBUFBK = 7,
    N_AB_EWADD = 8,
    N_AB_EWMUL = 9,
    N_AB_EWADD_GBUF = 10,
    N_AB_EWMUL_GBUF = 11,
    N_AB_MAC = 12,
    N_AB_MOV_REGBK = 13,
    N_AB_MOV_BKREG = 14,
    N_RD_GB = 15,
    N_WR_GB = 16,
    N_RD_REG = 17,
    N_WR_REG = 18,
    N_SB_AF = 19,
    N_AB_AF = 20,
    N_BG4_AF = 21,
    N_AB_WR_AFLUT = 22,
    N_WR_BIAS = 26,
    N_RD_AF = 24,
    N_BG4_MAC = 25,
};

#define STEP(name, count)                                                      \
    do {                                                                       \
        printf("[InstCheck] %-16s %d\n", (name), (count));                     \
        fflush(stdout);                                                        \
    } while (0)

static inline pim_coord_t
bank_coord(uint32_t flat_bank, uint32_t slice, uint32_t col)
{
    const uint32_t bpg = PIM_LAYOUT_BANKS_PER_GROUP;
    const uint32_t bgs = PIM_LAYOUT_BANK_GROUPS ? PIM_LAYOUT_BANK_GROUPS : 1;
    pim_coord_t c = {0};
    c.bank = flat_bank % bpg;
    c.bg = (flat_bank / bpg) % bgs;
    c.sid = flat_bank / (bpg * bgs);
    c.row = slice;
    c.col = col;
    return c;
}

static size_t
check_f32(const char *tag, float got, float want)
{
    if (fabsf(got - want) > 1e-6f) {
        fprintf(stderr, "instcheck %s: got %g want %g\n", tag, got, want);
        return 1;
    }
    return 0;
}

/*
 * Keep gb0 / reg0 / bk0 out of main()'s callee-saved registers across
 * printf(): O3 wrong-path speculation inside libc can dereference a stale
 * callee-saved register holding REG_ROW0, triggering PimRamulator2's fatal
 * normalInWindow guard.
 */
__attribute__((noinline)) static void
issue_all_ops(const pim_buf_t *buf, const uint8_t *tx, uint8_t *rx)
{
    const size_t cb = PIM_LAYOUT_COL_BYTES;
    const size_t accb = PIM_LAYOUT_ACC_BYTES;
    pim_coord_t c_s0_b0 = bank_coord(0, 0, 0);
    void *bk0 = pim_buf_addr(buf, &c_s0_b0);
    void *gb0 = pim_gb_addr(0, 0, 0);
    void *reg0 = pim_reg_addr(&c_s0_b0, 0);

    /* 1. Prepare GB, bias, register window, and AF LUT. */
    for (int i = 0; i < N_WR_GB; i++)
        pim_wr_gb_mem(gb0, tx, cb);
    for (int i = 0; i < N_WR_BIAS; i++)
        pim_wr_bias_mem(gb0, tx, accb);
    for (int i = 0; i < N_WR_REG; i++)
        pim_wr_reg_mem(reg0, tx, cb);
    for (int i = 0; i < N_AB_WR_AFLUT; i++)
        pim_ab_wr_aflut(bk0, cb);

    /* 2. Single-bank copy and arithmetic instructions. */
    for (int i = 0; i < N_SB_MOV_GBUFBK; i++)
        pim_sb_mov_gbufbk(bk0, cb);
    for (int i = 0; i < N_SB_MOV_BKGBUF; i++)
        pim_sb_mov_bkgbuf(bk0, cb);
    for (int i = 0; i < N_SB_EWADD; i++)
        pim_sb_ewadd(bk0, PIM_DESC(1));
    for (int i = 0; i < N_SB_EWMUL; i++)
        pim_sb_ewmul(bk0, PIM_DESC(1));
    for (int i = 0; i < N_SB_EWADD_GBUF; i++)
        pim_sb_ewadd_gbuf(bk0, PIM_DESC(1));
    for (int i = 0; i < N_SB_EWMUL_GBUF; i++)
        pim_sb_ewmul_gbuf(bk0, PIM_DESC(1));
    for (int i = 0; i < N_SB_MAC; i++)
        pim_sb_mac(bk0, PIM_DESC(1));
    for (int i = 0; i < N_SB_AF; i++)
        pim_sb_af(bk0, cb);

    /* 3. Intra-bank-group 4-bank instructions. */
    for (int i = 0; i < N_BG4_MAC; i++)
        pim_bg4_mac(bk0, cb);
    for (int i = 0; i < N_BG4_AF; i++)
        pim_bg4_af(bk0, cb);

    /* 4. All-bank EW, MAC, register movement, and AF instructions. */
    for (int i = 0; i < N_AB_EWADD; i++)
        pim_ab_ewadd(bk0, cb);
    for (int i = 0; i < N_AB_EWMUL; i++)
        pim_ab_ewmul(bk0, cb);
    for (int i = 0; i < N_AB_EWADD_GBUF; i++)
        pim_ab_ewadd_gbuf(bk0, cb);
    for (int i = 0; i < N_AB_EWMUL_GBUF; i++)
        pim_ab_ewmul_gbuf(bk0, cb);
    for (int i = 0; i < N_AB_MAC; i++)
        pim_ab_mac(bk0, cb);
    for (int i = 0; i < N_AB_AF; i++)
        pim_ab_af(bk0, cb);
    for (int i = 0; i < N_AB_MOV_BKREG; i++)
        pim_ab_mov_bkreg(bk0, cb);
    for (int i = 0; i < N_AB_MOV_REGBK; i++)
        pim_ab_mov_regbk(bk0, cb);

    /* 5. Read back GB, register window, and AF outputs. */
    for (int i = 0; i < N_RD_GB; i++)
        pim_rd_gb_mem(gb0, rx, cb);
    for (int i = 0; i < N_RD_REG; i++)
        pim_rd_reg_mem(reg0, rx, cb);
    for (int i = 0; i < N_RD_AF; i++)
        pim_rd_af_mem(gb0, rx, accb);

    pim_fence();
}

__attribute__((noinline)) static size_t
check_functional(const pim_buf_t *buf, const uint8_t *zero)
{
    size_t bad = 0;
#if PIM_LAYOUT_ACC_FMT == PIM_FMT_FP32
    const size_t cb = PIM_LAYOUT_COL_BYTES;
    const uint32_t nbanks = PIM_LAYOUT_BANKS_PER_UNIT;
    void *gb0 = pim_gb_addr(0, 0, 0);

    uint8_t gb_vec[PIM_LAYOUT_COL_BYTES];
    memset(gb_vec, 0, sizeof(gb_vec));
    pim_f32_to_elem(gb_vec + 0 * PIM_LAYOUT_ELEM_BYTES, 1.0f);
    pim_f32_to_elem(gb_vec + 1 * PIM_LAYOUT_ELEM_BYTES, 2.0f);

    const float w[4][2] = {
        {1.0f, 0.5f},
        {2.0f, 1.5f},
        {0.0f, 0.0f},
        {4.0f, -1.0f},
    };
    const float lut0 = 0.5f;
    for (uint32_t k = 0; k < nbanks; k++) {
        pim_coord_t c1 = bank_coord(k, 1, 0);
        pim_coord_t c2 = bank_coord(k, 2, 0);
        mb_check(pim_write_bank_row(buf, &c1, 0, zero, cb), "zero slice 1");
        if (k < 4)
            mb_check(pim_write_bank_row_f32(buf, &c1, 0, w[k], 2), "write w");
        mb_check(pim_write_bank_row(buf, &c2, 0, zero, cb), "zero slice 2");
        mb_check(pim_write_bank_row(buf, &c2, 0, &lut0, sizeof(lut0)),
                 "write lut0");
    }
    mb_check(pim_sync_to_device(buf), "sync functional inputs");

    pim_coord_t c_s1_b0 = bank_coord(0, 1, 0);
    pim_coord_t c_s2_b0 = bank_coord(0, 2, 0);
    void *bk_s1 = pim_buf_addr(buf, &c_s1_b0);
    void *bk_s2 = pim_buf_addr(buf, &c_s2_b0);

    float bias[4] = {1.0f, -6.0f, -2.0f, 0.5f};
    float got4[4] = {0};

    pim_wr_gb_mem(gb0, gb_vec, cb);
    pim_ab_wr_aflut(bk_s2, cb);
    pim_wr_bias_mem(gb0, bias, sizeof(bias));
    pim_bg4_mac(bk_s1, cb);
    pim_bg4_af(bk_s1, cb);
    pim_rd_af_mem(gb0, got4, sizeof(got4));
    pim_fence();

    bad += check_f32("bg4[0]", got4[0], 3.5f);
    bad += check_f32("bg4[1]", got4[1], 0.5f);
    bad += check_f32("bg4[2]", got4[2], 0.5f);
    bad += check_f32("bg4[3]", got4[3], 3.0f);

    float b0_new = 2.0f;
    float got0 = 0.0f;
    pim_wr_bias_mem(gb0, &b0_new, sizeof(b0_new));
    pim_sb_af(bk_s1, cb);
    pim_rd_af_mem(gb0, &got0, sizeof(got0));
    pim_fence();
    bad += check_f32("sb_af[0]", got0, 2.5f);

    const float lut1 = 1.25f;
    for (uint32_t k = 0; k < nbanks; k++) {
        pim_coord_t c2 = bank_coord(k, 2, 0);
        mb_check(pim_write_bank_row(buf, &c2, 0, &lut1, sizeof(lut1)),
                 "write lut1");
    }
    mb_check(pim_sync_to_device(buf), "sync lut1");

    float got4_ab[4] = {0};
    pim_ab_wr_aflut(bk_s2, cb);
    pim_ab_af(bk_s1, cb);
    pim_rd_af_mem(gb0, got4_ab, sizeof(got4_ab));
    pim_fence();

    bad += check_f32("ab_af[0]", got4_ab[0], 3.25f);
    bad += check_f32("ab_af[1]", got4_ab[1], 1.25f);
    bad += check_f32("ab_af[2]", got4_ab[2], 1.25f);
    bad += check_f32("ab_af[3]", got4_ab[3], 3.75f);
#endif
    return bad;
}

int
main(void)
{
    const size_t cb = PIM_LAYOUT_COL_BYTES;
    const uint32_t nbanks = PIM_LAYOUT_BANKS_PER_UNIT;

    mb_check(pim_init(NULL), "pim_init");

    pim_buf_t *buf = NULL;
    mb_check(pim_buf_alloc(&buf, 3), "pim_buf_alloc");

    uint8_t zero[PIM_LAYOUT_COL_BYTES];
    uint8_t tx[PIM_LAYOUT_COL_BYTES];
    uint8_t rx[PIM_LAYOUT_COL_BYTES];
    memset(zero, 0, sizeof(zero));
    memset(tx, 0, sizeof(tx));
    memset(rx, 0, sizeof(rx));

    for (uint32_t k = 0; k < nbanks; k++) {
        pim_coord_t c = bank_coord(k, 0, 0);
        mb_check(pim_write_bank_row(buf, &c, 0, zero, cb), "zero slice 0");
    }
    mb_check(pim_sync_to_device(buf), "sync slice 0");

    MB_REGION("instcheck") { issue_all_ops(buf, tx, rx); }

    STEP("WR_GB", N_WR_GB);
    STEP("WR_BIAS", N_WR_BIAS);
    STEP("WR_REG", N_WR_REG);
    STEP("AB_WR_AFLUT", N_AB_WR_AFLUT);
    STEP("SB_MOV_GBUFBK", N_SB_MOV_GBUFBK);
    STEP("SB_MOV_BKGBUF", N_SB_MOV_BKGBUF);
    STEP("SB_EWADD", N_SB_EWADD);
    STEP("SB_EWMUL", N_SB_EWMUL);
    STEP("SB_EWADD_GBUF", N_SB_EWADD_GBUF);
    STEP("SB_EWMUL_GBUF", N_SB_EWMUL_GBUF);
    STEP("SB_MAC", N_SB_MAC);
    STEP("SB_AF", N_SB_AF);
    STEP("BG4_MAC", N_BG4_MAC);
    STEP("BG4_AF", N_BG4_AF);
    STEP("AB_EWADD", N_AB_EWADD);
    STEP("AB_EWMUL", N_AB_EWMUL);
    STEP("AB_EWADD_GBUF", N_AB_EWADD_GBUF);
    STEP("AB_EWMUL_GBUF", N_AB_EWMUL_GBUF);
    STEP("AB_MAC", N_AB_MAC);
    STEP("AB_AF", N_AB_AF);
    STEP("AB_MOV_BKREG", N_AB_MOV_BKREG);
    STEP("AB_MOV_REGBK", N_AB_MOV_REGBK);
    STEP("RD_GB", N_RD_GB);
    STEP("RD_REG", N_RD_REG);
    STEP("RD_AF", N_RD_AF);

    const size_t bad = check_functional(buf, zero);
    printf("instcheck results wrong: %zu\n", bad);
    pim_buf_free(buf);
    pim_finalize();
    return bad ? 1 : 0;
}
