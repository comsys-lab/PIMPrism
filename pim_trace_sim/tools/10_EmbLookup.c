/* Embedding lookup: the vectors a list of indices names, added together.
 *
 * WHY THIS IS A PIM WORKLOAD AND WHY IT NEEDS NO NEW COMMAND.  A recommendation model
 * reads a handful of rows out of a table far too large for a cache and adds them, so
 * the time is the time to read the rows and nothing else -- the same reason a
 * matrix-vector product belongs here.  And an AiM instruction carries an address and
 * nothing else, with the host computing that address, so "read the rows this index
 * array names" is already expressible: the host issues one copy command per index.
 * The addition is the element-wise addition command the reference implementation
 * already has.
 *
 * THE POOLING CONVENTION, STATED BECAUSE THE DEVICE MODEL DOES NOT CARRY VALUES.  The
 * element-wise addition command addresses a bank group, which on these three devices
 * is four banks (tools/org_def.h), and the device model counts it as a four-bank
 * command (tools/trace_to_packet.py).  So this kernel stages four gathered vectors into
 * the four banks of a bank group and reduces them with one addition command per element
 * column, then reduces the partial sums the same way.  The additions therefore form a
 * four-way tree over the bag.  What the command computes inside the bank group is not
 * modelled here; the addresses and the counts are.
 *
 * WHAT IS MEASURED AND WHAT IS NOT.  The commands below are the device's work.  Turning
 * an index into an address is the host's work.  Reading the pooled vector back out is
 * not issued -- that is a plain read, and which of the ways to do it a real system
 * would use is a separate question from the pooling.
 */
#include "pim_function.h"
#include "vector_search.h"

#include <stdio.h>
#include <stdlib.h>

#ifndef EL_ROWS
#define EL_ROWS 262144           /* embedding table rows */
#endif
#ifndef EL_DIM
#define EL_DIM 128               /* elements per embedding */
#endif
#ifndef EL_BAG
#define EL_BAG 16                /* indices pooled into one output */
#endif
#ifndef EL_BAGS
#define EL_BAGS 64               /* bags in the traced batch */
#endif
#ifndef EL_HOT
#define EL_HOT 1024              /* rows that take most of the lookups */
#endif
#ifndef EL_HOT_SHARE
#define EL_HOT_SHARE 80          /* percent of lookups that fall in those rows */
#endif

#define ROW_TABLE   1            /* the table's rows */
#define ROW_STAGING 0            /* where a gathered vector is put to be added */

static unsigned int seed = 20261105u;

static unsigned int next_random(void)
{
    seed = seed * 1103515245u + 12345u;
    return seed >> 16;
}

/* The index distribution.  Real traces are far from uniform -- a few rows take most of
 * the lookups -- and the distribution decides how many distinct rows a bag touches,
 * which is what the command count follows.  The published traces for this workload are
 * PyTorch archives and there is no reader for them on this host, so the shape is
 * generated: EL_HOT_SHARE percent of the lookups fall in the first EL_HOT rows and the
 * rest are uniform over the table.  Stated in the report, because it is an assumption
 * and not a measurement. */
static int next_index(void)
{
    if ((int)(next_random() % 100u) < EL_HOT_SHARE) {
        return (int)(next_random() % (unsigned)EL_HOT);
    }
    return (int)(next_random() % (unsigned)EL_ROWS);
}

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

    /* The table's placement, so that an index becomes a row and a column span.  The
     * same arithmetic the vector index uses, reused rather than rewritten. */
    struct vs_index table;
    vs_index_init(&table, manager, EL_DIM, ROW_TABLE, VS_LAYOUT_INDEX);

    long slots = ((long)EL_ROWS + table.banks - 1) / table.banks;
    if (!vs_index_fits(&table, slots)) {
        fprintf(stderr, "\nlayout_fits 0\n");
        fprintf(stderr, "a table of %d rows needs %ld rows of the device, which has %ld\n",
                EL_ROWS, (slots + table.slots_per_row - 1) / table.slots_per_row,
                (long)1 << NUM_ROW_BIT_);
        return 2;
    }
    fprintf(stderr, "layout_fits 1  table rows %ld of %ld\n",
            (slots + table.slots_per_row - 1) / table.slots_per_row,
            (long)1 << NUM_ROW_BIT_);

#if PIM_SIM
    SIM_START();
#endif

    long copy_bkgb = 0, copy_gbbk = 0, ewadd = 0;
    long distinct_total = 0;
    int channels = manager->ch_end - manager->ch_begin;
    int columns = table.cols_per_vector;
    int banks_per_group = 1 << NUM_BANK_BIT_;

    for (int bag = 0; bag < EL_BAGS; bag++) {
        int index[EL_BAG];
        for (int i = 0; i < EL_BAG; i++) index[i] = next_index();

        /* A row read twice is read once.  Repeats are the point of the distribution
         * above, so the saving belongs in the count rather than beside it. */
        int distinct = 0;
        for (int i = 0; i < EL_BAG; i++) {
            int seen = 0;
            for (int j = 0; j < distinct; j++) {
                if (index[j] == index[i]) { seen = 1; break; }
            }
            if (!seen) index[distinct++] = index[i];
        }
        distinct_total += distinct;

        /* The gather: each distinct row into the global buffer and from there into a
         * staging bank, one element column at a time. */
        for (int i = 0; i < distinct; i++) {
            int slot = index[i] / table.banks;
            int row = table.row_base + slot / table.slots_per_row;
            int col_base = (slot % table.slots_per_row) * columns;
            for (int k = 0; k < columns; k++) {
                PIMloadInputColumn(manager, row, col_base + k);
                copy_bkgb += channels;
                PIMcopyGlobalToBank(manager, i / banks_per_group,
                                    i % banks_per_group, ROW_STAGING, k);
                copy_gbbk += channels;
            }
        }

        /* The reduction: one addition command per bank group per element column, then
         * the same over the partial sums. */
        for (int remaining = distinct; remaining > 1;
             remaining = (remaining + banks_per_group - 1) / banks_per_group) {
            int groups = (remaining + banks_per_group - 1) / banks_per_group;
            for (int g = 0; g < groups; g++) {
                for (int k = 0; k < columns; k++) {
                    PIMelementwiseAdd(manager, g, ROW_STAGING, k);
                    ewadd += channels;
                }
            }
        }
    }

#if PIM_SIM
    SIM_STOP();
#endif

    fprintf(stderr, "\n== embedding lookup\n");
    fprintf(stderr, "table rows %d  dimension %d  bag %d  bags %d  "
                    "hot rows %d  hot share %d percent\n",
            EL_ROWS, EL_DIM, EL_BAG, EL_BAGS, EL_HOT, EL_HOT_SHARE);
    fprintf(stderr, "distinct_rows_per_bag %.3f\n",
            (double)distinct_total / (double)EL_BAGS);
    fprintf(stderr, "issued_COPY_BKGB %ld\n", copy_bkgb);
    fprintf(stderr, "issued_COPY_GBBK %ld\n", copy_gbbk);
    fprintf(stderr, "issued_EWADD %ld\n", ewadd);
    fprintf(stderr, "columns_per_vector %d  banks %d  banks_per_group %d\n",
            columns, table.banks, banks_per_group);

#if !TRACE_MODE
    PIMremove(manager);
#endif
    return 0;
}
