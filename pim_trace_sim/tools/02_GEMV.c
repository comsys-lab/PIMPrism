#include "pim_function.h"
#include "function.h"

#ifndef GEMV_IN_DIM
#define GEMV_IN_DIM 128
#endif
#ifndef GEMV_OUT_DIM
#define GEMV_OUT_DIM 1024
#endif
#ifndef GEMV_BATCH
#define GEMV_BATCH 4
#endif
#ifndef GEMV_IN_HEAD
#define GEMV_IN_HEAD 4
#endif
#ifndef GEMV_W_HEAD
#define GEMV_W_HEAD 1
#endif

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

    int in_dim = GEMV_IN_DIM;
    int out_dim = GEMV_OUT_DIM;
    int b = GEMV_BATCH;
    int in_h = GEMV_IN_HEAD;
    int w_h = GEMV_W_HEAD;

    uint16_t *output = (uint16_t *)calloc((size_t)(out_dim * w_h + 64), sizeof(uint16_t));
    if (!output) {
        fprintf(stderr, "output alloc failed\n");
        return -1;
    }

    PIM_BUFFER *pim_input = PIMmalloc(manager, in_dim * b * in_h, 2);
    PIM_BUFFER *pim_weight = PIMmalloc(manager, in_dim * out_dim * b * w_h, 0);

    if (!pim_input || !pim_weight) {
        fprintf(stderr, "PIMmalloc failed\n");
        return -1;
    }

#if PIM_SIM
    SIM_START();
#endif

    PIMgemv(manager, pim_input, pim_weight, output, b, in_h, w_h, in_dim, out_dim);

#if SCALE_BITS_
    /* the output has to be turned back into a block-scaled format
     * before it can be fed to the next layer, and the PIM cannot produce the block
     * scale itself, so the host does it inside the measured region. */
    {
        static uint8_t out_scales[1024 / BLOCK_SIZE_];
        static uint16_t out_q[1024];
        requantize_blocks(output, out_dim, out_scales, out_q);
    }
#endif

#if PIM_SIM
    SIM_STOP();
#endif

    PIMfree(pim_input);
    PIMfree(pim_weight);
    free(output);

#if TRACE_MODE
    free(manager);
#else
    PIMremove(manager);
#endif
    return 0;
}
