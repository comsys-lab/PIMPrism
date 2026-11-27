/* The host's copy of the unit's order of operations, dumped so that the Python model
 * can be asked whether it agrees.
 *
 * The search in tools/08_VecSearch.c has to know each distance before it can decide
 * which vertex to visit next, so it computes the distance itself rather than reading it
 * back from the device -- the device model carries no data.  That makes this C routine,
 * and not the Python model, the thing that decides the executed path, so the two have
 * to be shown to be the same computation.  This prints operand codes and the value the
 * C routine produced; tests/check_distance_order.py recomputes each one with
 * emulation/pim_arith and fails on any disagreement.
 *
 *   gcc -O2 -DPIM_SIM=0 -DTRACE_MODE=1 -Itools -o check tests/check_distance_order.c \
 *       tools/vector_search.c tools/pim_function.c tools/function.c -lm
 */
#include "vector_search.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef CASES
#define CASES 200
#endif
#ifndef DIM
#define DIM 128
#endif

int main(void)
{
    unsigned int seed = 20261105u;
    uint16_t a[DIM], b[DIM];

    printf("dim %d\n", DIM);
    for (int c = 0; c < CASES; c++) {
        /* A spread of exponents, both signs, and some zeros: the tree's alignment and
         * the accumulator's width only show up when the terms differ in size. */
        for (int i = 0; i < DIM; i++) {
            seed = seed * 1103515245u + 12345u;
            int e = (int)((seed >> 16) % 40u) - 20;
            seed = seed * 1103515245u + 12345u;
            double m = 1.0 + ((seed >> 16) & 0x7fffu) / 32768.0;
            seed = seed * 1103515245u + 12345u;
            double sign = ((seed >> 20) & 1u) ? -1.0 : 1.0;
            double value = ((seed >> 21) % 17u == 0u) ? 0.0 : sign * m * ldexp(1.0, e);
            a[i] = vs_bf16(value);

            seed = seed * 1103515245u + 12345u;
            e = (int)((seed >> 16) % 40u) - 20;
            seed = seed * 1103515245u + 12345u;
            m = 1.0 + ((seed >> 16) & 0x7fffu) / 32768.0;
            seed = seed * 1103515245u + 12345u;
            sign = ((seed >> 20) & 1u) ? -1.0 : 1.0;
            value = ((seed >> 21) % 19u == 0u) ? 0.0 : sign * m * ldexp(1.0, e);
            b[i] = vs_bf16(value);
        }

        printf("case");
        for (int i = 0; i < DIM; i++) printf(" %04x", a[i]);
        for (int i = 0; i < DIM; i++) printf(" %04x", b[i]);
        printf(" %.17g\n", vs_dot(a, b, DIM));
    }
    return 0;
}
