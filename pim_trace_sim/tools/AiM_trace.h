#ifndef AIM_TEST_H
#define AIM_TEST_H

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "def.h"

/* Preloaded result bridge:
 * Results are loaded into memory BEFORE main()/SIM_START() via constructor so zero
 * file I/O occurs inside the measured region. Each aim_rd_mac verifies 1:1 sequence
 * index agreement and records the delivered BF16 bits for post-SIM_STOP verification. */
#define AIM_EMUL_MAX_RESULTS 65536
static uint16_t aim_emul_buf[AIM_EMUL_MAX_RESULTS];
static uint16_t aim_emul_delivered[AIM_EMUL_MAX_RESULTS];
static size_t aim_emul_count = 0;
static size_t aim_emul_cursor = 0;
static int aim_emul_active = 0;

__attribute__((constructor))
static void aim_emul_preload(void)
{
    const char *path = getenv("AIM_EMUL_RESULT_FILE");
    if (!path || !path[0]) {
        return;
    }
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "AiM_trace: failed to open AIM_EMUL_RESULT_FILE=%s\n", path);
        abort();
    }
    aim_emul_active = 1;
    size_t idx = 0;
    unsigned int val = 0;
    while (fscanf(fp, "%zu 0x%x", &idx, &val) == 2) {
        if (idx != aim_emul_count || aim_emul_count >= AIM_EMUL_MAX_RESULTS) {
            fprintf(stderr, "AiM_trace: RD_MAC preload index mismatch at %zu (got %zu)\n",
                    aim_emul_count, idx);
            fclose(fp);
            abort();
        }
        aim_emul_buf[aim_emul_count++] = (uint16_t)(val & 0xFFFFu);
    }
    fclose(fp);
}

__attribute__((destructor))
static void aim_emul_Verify_and_dump(void)
{
    if (!aim_emul_active) {
        return;
    }
    if (aim_emul_cursor != aim_emul_count) {
        fprintf(stderr, "AiM_trace: RD_MAC count mismatch: kernel read %zu results, file had %zu\n",
                aim_emul_cursor, aim_emul_count);
        abort();
    }
    const char *dump_path = getenv("AIM_EMUL_DUMP_FILE");
    if (dump_path && dump_path[0]) {
        FILE *fp = fopen(dump_path, "w");
        if (!fp) {
            abort();
        }
        for (size_t i = 0; i < aim_emul_cursor; i++) {
            fprintf(fp, "%zu 0x%04x\n", i, (unsigned int)aim_emul_delivered[i]);
        }
        fclose(fp);
    }
}

static inline uint16_t aim_emul_next_result(void)
{
    if (!aim_emul_active) {
        return 0;
    }
    if (aim_emul_cursor >= aim_emul_count) {
        fprintf(stderr, "AiM_trace: RD_MAC index %zu exceeds preloaded count %zu\n",
                aim_emul_cursor, aim_emul_count);
        abort();
    }
    uint16_t val = aim_emul_buf[aim_emul_cursor];
    aim_emul_delivered[aim_emul_cursor] = val;
    aim_emul_cursor++;
    return val;
}

// Debug AiM assembly functions

/* AiM: RD_AF  (LOAD_MASK, funct3=7) */
uint16_t aim_rd_af(const void *base, uint64_t offset)
{
    uint16_t value = 0;
    const char *addr = (const char *)base + offset;
    (void)addr;

    printf("aim_rd_af %lx\n", offset);
    return value;
}

/* AIM_MAC_SBK  (STORE_MASK, funct3 = 4) */
void aim_mac_sbk(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_mac_sbk %lx\n", offset);
}

/* AIM_AF_SBK   (STORE_MASK, funct3 = 5) */
void aim_af_sbk(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_af_sbk %lx\n", offset);
}

/* AIM_COPY_BKGB (STORE_MASK, funct3 = 6) */
void aim_copy_bkgb(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_copy_bkgb %lx\n", offset);
}

/* AIM_COPY_GBBK (STORE_MASK, funct3 = 7) */
void aim_copy_gbbk(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_copy_gbbk %lx\n", offset);
}

/* AiM: RD_MAC  (FLOAD_MASK, funct3 = 7) */
uint16_t aim_rd_mac(const void *base, uint64_t offset)
{
    uint16_t value = aim_emul_next_result();
    const char *addr = (const char *)base + offset;
    (void)addr;

    printf("aim_rd_mac %lx\n", offset);
    return value;
}

/* AIM_WR_GB (FLOAD_MASK, funct3 = 4) */
void aim_wr_gb(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_wr_gb %lx\n", offset);
}

/* AIM_WR_MAC (FLOAD_MASK, funct3 = 5) */
void aim_wr_mac(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_wr_mac %lx\n", offset);
}

/* AIM_WR_BIAS (FLOAD_MASK, funct3 = 6) */
void aim_wr_bias(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_wr_bias %lx\n", offset);
}

/* AIM_MAC_4BK_INTRA_BG (AIM_CUSTOM_1_MASK, funct3 = 0) */
void aim_mac_4bk_intra_bg(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_mac_4bk_intra_bg %lx\n", offset);
}

/* AIM_AF_4BK_INTRA_BG (AIM_CUSTOM_1_MASK, funct3 = 1) */
void aim_af_4bk_intra_bg(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_af_4bk_intra_bg %lx\n", offset);
}

/* AIM_EWMUL (AIM_CUSTOM_1_MASK, funct3 = 2) */
void aim_ewmul(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_ewmul %lx\n", offset);
}

/* AIM_EWADD (AIM_CUSTOM_1_MASK, funct3 = 3) */
void aim_ewadd(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_ewadd %lx\n", offset);
}

/* AIM_MAC_ABK (AIM_CUSTOM_1_MASK, funct3 = 4) */
void aim_mac_abk(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_mac_abk %lx\n", offset);
}

/* AIM_AF_ABK (AIM_CUSTOM_1_MASK, funct3 = 5) */
void aim_af_abk(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_af_abk %lx\n", offset);
}

/* AIM_WR_AFLUT (AIM_CUSTOM_1_MASK, funct3 = 6) */
void aim_wr_aflut(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_wr_aflut %lx\n", offset);
}

/* AIM_WR_BK (AIM_CUSTOM_1_MASK, funct3 = 7) */
void aim_wr_bk(void *base, uint64_t offset)
{
    char *addr = (char *)base + offset;
    (void)addr;
    printf("aim_wr_bk %lx\n", offset);
}

#endif // AIM_TEST_H
