#include "pim_function.h"
#include "AiM_asm.h"

#if ELEMENT_BITS_ != 16 || SCALE_BITS_ || LANES_ != 16
#error "Assumption C requires the existing BF16 device configuration"
#endif

/* Stage 0: ordinary accesses and AiM requests share this device column.
 * Preparation and verification are outside the measurement window. */
int main(void)
{
    PIM_MANAGER *manager = PIMregister(1);
    if (!manager) return 1;
    uint64_t address = addr_gen(0, 0, 0, 0, 4, 0);
    volatile uint64_t *column = (volatile uint64_t *)
        ((volatile uint8_t *)manager->pim_base + address);
    const uint64_t pattern = UINT64_C(0x40003f803f003e80);
    volatile uint64_t *other = (volatile uint64_t *)
        ((volatile uint8_t *)manager->pim_base + addr_gen(0, 0, 3, 3, 4, 0));
    uint64_t observed[4];
    for (int i = 0; i < 4; ++i) column[i] = pattern;

    SIM_START();
    for (int i = 0; i < 4; ++i) {
        observed[i] = column[i];
        column[i] = observed[i] ^ UINT64_C(0x0001000100010001);
    }
    /* Same page index in another bank evicts the cached store translation,
     * so the following PIM command also exercises the slow translation path. */
    other[0] = pattern;
    asm volatile("fence rw,rw" ::: "memory");
    aim_copy_bkgb((void *)manager->pim_base, address);
    aim_mac_sbk((void *)manager->pim_base, address);
    uint16_t result = aim_rd_mac((void *)manager->pim_base, address);
    SIM_STOP();

    int failed = 0;
    for (int i = 0; i < 4; ++i) {
        if (observed[i] != pattern ||
            column[i] != (pattern ^ UINT64_C(0x0001000100010001)))
            failed = 1;
    }
    printf("C_PROBE address=0x%lx bytes=32 byte_check=%s result=0x%04x\n",
           address, failed ? "FAIL" : "PASS", result);
    PIMremove(manager);
    return failed;
}
