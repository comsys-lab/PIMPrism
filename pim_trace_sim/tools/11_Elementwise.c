/* The element-wise kernels an LLM layer needs beside its matrix-vector products, and
 * the activation function.
 *
 * WHY THESE THREE.  A decoder layer is not only matrix-vector products.  It adds the
 * residual, it multiplies two projections element by element in its gated feed-forward
 * network, and it applies an activation function.  The reference implementation has a
 * command for each: element-wise addition, element-wise multiplication, and the three
 * that make up a table lookup -- write the table, apply it over the banks, read the
 * result.  So these need no new command either, and what is open is how many commands
 * a vector of a given length costs and what that costs in cycles on each device.
 *
 * SCOPE OF EACH COMMAND, FROM THE DEVICE MODEL.  The element-wise commands address a
 * bank group, which is four banks here, and the activation commands address all
 * sixteen (tools/trace_to_packet.py).  So a vector laid across the banks is covered by
 * one addition command per bank group per element column, and by one activation command
 * per element column.
 *
 * THE ACTIVATION PATH IS ISSUED BUT NOT MEASURED BY DEFAULT.  Repeating the activation
 * table lookup makes the first channel's refresh pile up unprocessed until the
 * simulator stops. Build with -DEW_ACTIVATION=1 once that is fixed.
 */
#include "pim_function.h"
#include "vector_search.h"

#include <stdio.h>
#include <stdlib.h>

#ifndef EW_DIM
#define EW_DIM 5120              /* elements in the vector, Llama2-13B's hidden size */
#endif
#ifndef EW_STEPS
#define EW_STEPS 4               /* decode steps traced */
#endif
#ifndef EW_FFN_DIM
#define EW_FFN_DIM 13824         /* the gated feed-forward network's width */
#endif
#ifndef EW_ACTIVATION
#define EW_ACTIVATION 0          /* 1 once that is fixed */
#endif

#define ROW_A    1
#define ROW_B    64
#define ROW_AFLUT 0

int main(void)
{
#if TRACE_MODE
    static int pim_base[100];
    PIM_MANAGER *manager = (PIM_MANAGER *)malloc(sizeof(PIM_MANAGER));
    manager->map_base = pim_base;
    manager->pim_base = (volatile uint16_t *)pim_base;
    manager->ch_begin = 0;
    manager->ch_end = 1;
    manager->next_idx = 0;
#else
    PIM_MANAGER *manager = PIMregister(1);
    if (!manager) return 0;
#endif

    int channels = manager->ch_end - manager->ch_begin;
    int banks = NUM_BGS * NUM_BANKS;
    int banks_per_group = 1 << NUM_BANK_BIT_;
    int groups = banks / banks_per_group;

    /* A vector of EW_DIM elements laid across the banks: each bank holds EW_DIM/banks
     * of them, which is that many divided by the elements one column access carries,
     * columns of work. */
    int add_columns = EW_DIM / banks / WORD_SIZE;
    int mul_columns = EW_FFN_DIM / banks / WORD_SIZE;
    if (add_columns < 1 || mul_columns < 1) {
        fprintf(stderr, "\nlayout_fits 0\n");
        fprintf(stderr, "a vector of %d elements over %d banks does not fill one column "
                        "access of %d elements\n", EW_DIM, banks, WORD_SIZE);
        return 2;
    }
    if (ROW_B + 1 > (1 << NUM_ROW_BIT_)) {
        fprintf(stderr, "\nlayout_fits 0\n");
        return 2;
    }
    fprintf(stderr, "layout_fits 1  columns per bank: add %d  multiply %d\n",
            add_columns, mul_columns);

#if PIM_SIM
    SIM_START();
#endif

    long ewadd = 0, ewmul = 0, wr_aflut = 0, af_abk = 0, rd_af = 0;

    for (int step = 0; step < EW_STEPS; step++) {
        /* The residual addition, over the hidden vector. */
        for (int g = 0; g < groups; g++) {
            for (int k = 0; k < add_columns; k++) {
                PIMelementwiseAdd(manager, g, ROW_A, k);
                ewadd += channels;
            }
        }

        /* The gated feed-forward network's element-wise product, over its own width. */
        for (int g = 0; g < groups; g++) {
            for (int k = 0; k < mul_columns; k++) {
                PIMelementwiseMultiply(manager, g, ROW_B, k);
                ewmul += channels;
            }
        }

#if EW_ACTIVATION
        /* The table once, then one application and one read per element column. */
        PIMwriteActivationTable(manager, ROW_AFLUT, 0);
        wr_aflut += channels;
        for (int k = 0; k < mul_columns; k++) {
            PIMactivateAllBank(manager, ROW_B, k);
            af_abk += channels;
            uint16_t sink[16];
            PIMreadActivation(manager, sink, 0, ROW_B, k);
            rd_af += channels;
        }
#endif
    }

#if PIM_SIM
    SIM_STOP();
#endif

    fprintf(stderr, "\n== element-wise kernels%s\n",
            EW_ACTIVATION ? " and the activation function" : "");
    fprintf(stderr, "hidden %d  feed-forward %d  steps %d  banks %d  bank groups %d\n",
            EW_DIM, EW_FFN_DIM, EW_STEPS, banks, groups);
    fprintf(stderr, "issued_EWADD %ld\n", ewadd);
    fprintf(stderr, "issued_EWMUL %ld\n", ewmul);
    fprintf(stderr, "issued_WR_AFLUT %ld\n", wr_aflut);
    fprintf(stderr, "issued_AF_ABK %ld\n", af_abk);
    fprintf(stderr, "issued_RD_AF %ld\n", rd_af);

#if !TRACE_MODE
    PIMremove(manager);
#endif
    return 0;
}
