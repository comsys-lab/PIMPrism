/*
 * 05_InstCheck - checks that all 17 AiM instructions reach the device.
 *
 * AiM_asm.h defines 17 instructions, but the four existing kernels call only three of
 * them (COPY_BKGB, MAC_ABK, RD_MAC).  The path of the remaining fourteen, from the
 * decoder down to the DRAM spec, is in place but has never been exercised.
 *
 * This kernel checks the path rather than the values.  It issues each instruction and
 * only looks at whether the AiMulator statistics count that command.
 *
 * The design carries two properties.
 *
 * 1. Each instruction is issued a different number of times, from 1 to 17.
 *    With equal counts, a wrong mapping such as AF_4BK_INTRA_BG mapping to
 *    MAC_4BK_INTRA_BG still sums to the expected total and looks like a pass.  With all
 *    counts distinct, any command that receives the wrong instruction shows up as a
 *    mismatch.
 *
 * 2. Progress is printed just before each issue.
 *    The AiM device wrapper waits for a request to complete without a bound, so an
 *    instruction whose callback never arrives stalls the simulator.  The last line of
 *    console.log then names the instruction at which it stalled.
 *
 * This kernel is not for performance measurement.  The measured region contains printf
 * calls, which mix host instructions and ordinary memory accesses into it.  Its cycle
 * count is not comparable with that of another kernel.
 *
 * Note: EWMUL, EWADD, MAC_4BK_INTRA_BG, and AF_4BK_INTRA_BG require the four banks of a
 * bankgroup to hold the same row, so the allocation uses mode 0, which spreads across
 * every bank, and the same row index.
 */
#include "pim_function.h"
#include "function.h"
#include "AiM_asm.h"

/* While that defect is open, this switch allows a build without WR_AFLUT.  Leaving it
 * out lets the kernel run to completion, which produces the AiMulator statistics and
 * allows the issue counts of the other 16 instructions to be compared.
 *   -DSKIP_WR_AFLUT=1  checks 16 instructions (the current default)
 *   -DSKIP_WR_AFLUT=0  checks all 17 and aborts at WR_AFLUT */
#ifndef SKIP_WR_AFLUT
#define SKIP_WR_AFLUT 1
#endif

/* Every issue count is distinct, for a total of 153 issues. */
#define N_WR_GB       1
#define N_WR_BIAS     2
#define N_WR_AFLUT    3
#define N_WR_MAC      4
#define N_WR_BK       5
#define N_COPY_BKGB   6
#define N_COPY_GBBK   7
#define N_MAC_SBK     8
#define N_AF_SBK      9
#define N_MAC_4BK    10
#define N_AF_4BK     11
#define N_EWMUL      12
#define N_EWADD      13
#define N_MAC_ABK    14
#define N_AF_ABK     15
#define N_RD_MAC     16
#define N_RD_AF      17

#define STEP(name) do {                       \
        printf("[InstCheck] " name "\n");     \
        fflush(stdout);                       \
    } while (0)

int main(void)
{
#if TRACE_MODE
    int pim_base[100] = {0, };
    PIM_MANAGER *manager = (PIM_MANAGER*)malloc(sizeof(PIM_MANAGER));
    manager->map_base = pim_base;
    manager->ch_begin = 0;
    manager->ch_end = 1;
    manager->next_idx = 0;
#else
    PIM_MANAGER *manager = PIMregister(1);
    if (!manager) {
        return 0;
    }
#endif

    /* mode 0 spreads across 1 channel * 4 bankgroups * 4 banks = 16 banks.
     * The size is chosen so that at least one row lands in each bank. */
    const int n_bank = NUM_BGS * NUM_BANKS;
    const int elems  = n_bank * ROW_SIZE;

    uint16_t *host = (uint16_t *)malloc((size_t)elems * sizeof(uint16_t));
    PIM_BUFFER *buf = PIMmalloc(manager, elems, 0);

    if (!host || !buf) {
        fprintf(stderr, "alloc failed\n");
        return -1;
    }
    for (int i = 0; i < elems; i++) {
        host[i] = (uint16_t)(i & 0xffff);
    }

    /* Fill the target row of every bank.  This step is an ordinary write rather than an
     * AiM command, and it opens the rows that the 4-bank instructions require. */
    PIMmemcpy(manager, buf, host, elems);

    const int row = buf->row_idx;
    volatile void *base = (void *)manager->pim_base;

#if PIM_SIM
    SIM_START();
#endif

    /* --- 1. Setup group: write values into the registers and the global buffer --- */
    STEP("WR_GB");
    for (int i = 0; i < N_WR_GB; i++)
        aim_wr_gb(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    STEP("WR_BIAS");
    for (int i = 0; i < N_WR_BIAS; i++)
        aim_wr_bias(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    STEP("WR_MAC");
    for (int i = 0; i < N_WR_MAC; i++)
        aim_wr_mac(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    STEP("WR_BK");
    for (int i = 0; i < N_WR_BK; i++)
        aim_wr_bk(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    /* --- 2. Copy group: between a bank and the global buffer --- */
    STEP("COPY_BKGB");
    for (int i = 0; i < N_COPY_BKGB; i++)
        aim_copy_bkgb(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    STEP("COPY_GBBK");
    for (int i = 0; i < N_COPY_GBBK; i++)
        aim_copy_gbbk(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    /* --- 3. Single bank operations --- */
    STEP("MAC_SBK");
    for (int i = 0; i < N_MAC_SBK; i++)
        aim_mac_sbk(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    STEP("AF_SBK");
    for (int i = 0; i < N_AF_SBK; i++)
        aim_af_sbk(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    /* --- 4. Four-bank operations inside a bankgroup, which need the same row --- */
    STEP("MAC_4BK_INTRA_BG");
    for (int i = 0; i < N_MAC_4BK; i++)
        aim_mac_4bk_intra_bg(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    STEP("AF_4BK_INTRA_BG");
    for (int i = 0; i < N_AF_4BK; i++)
        aim_af_4bk_intra_bg(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    STEP("EWMUL");
    for (int i = 0; i < N_EWMUL; i++)
        aim_ewmul(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    STEP("EWADD");
    for (int i = 0; i < N_EWADD; i++)
        aim_ewadd(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    /* --- 5. All-bank operations --- */
    STEP("MAC_ABK");
    for (int i = 0; i < N_MAC_ABK; i++)
        aim_mac_abk(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    STEP("AF_ABK");
    for (int i = 0; i < N_AF_ABK; i++)
        aim_af_abk(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));

    /* --- 6. Result return group: the values are unused and only the issue is checked --- */
    STEP("RD_MAC");
    volatile uint16_t sink = 0;
    for (int i = 0; i < N_RD_MAC; i++)
        sink ^= aim_rd_mac((const void *)base, addr_gen(0, 0, 0, 0, 0, 0));

    STEP("RD_AF");
    for (int i = 0; i < N_RD_AF; i++)
        sink ^= aim_rd_af((const void *)base, addr_gen(0, 0, 0, 0, 0, 0));

    /* --- 7. WR_AFLUT comes last ---
     * The request of this command never completes, which starves the refresh of channel 0
     * and aborts the run with "Failed to send refresh!".  Placed earlier, it would leave
     * every other instruction unchecked, so it sits at the end and lets the first 16 pass
     * first.  Once that defect is fixed, it returns to the setup group. */
#if !SKIP_WR_AFLUT
    STEP("WR_AFLUT");
    for (int i = 0; i < N_WR_AFLUT; i++)
        aim_wr_aflut(base, addr_gen(0, 0, 0, 0, row, i % NUM_COLS));
#else
    STEP("WR_AFLUT (skipped)");
#endif

    STEP("done");

#if PIM_SIM
    SIM_STOP();
#endif

    printf("[InstCheck] sink=%u (the value carries no meaning)\n", (unsigned)sink);

    PIMfree(buf);
    free(host);

#if TRACE_MODE
    free(manager);
#else
    PIMremove(manager);
#endif

    return 0;
}
