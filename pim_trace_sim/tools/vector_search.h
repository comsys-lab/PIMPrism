#ifndef VECTOR_SEARCH_H
#define VECTOR_SEARCH_H

/* The distance measures a vector index needs, expressed as the dot product the AiM
 * unit already performs.
 *
 * The unit multiplies element pairs and sums them, and that is all it does.  Every
 * measure below is therefore brought into that shape before it reaches the device:
 *
 *   inner product    nothing to do.
 *   cosine           the vectors are scaled to unit length when the index is built
 *                    and the query is scaled when it arrives, which leaves one minus
 *                    the dot product.  The subtraction is a host scalar.
 *   Euclidean        the square is expanded into |q|^2 + |v|^2 - 2 (q . v).  |v|^2 is
 *                    computed once per vector when the index is built and goes into
 *                    the accumulator through the bias load; the query is scaled by -2
 *                    when it arrives, which is exact because -2 only moves a BF16
 *                    exponent; |q|^2 is one host scalar per query.
 *
 * No PIM command is added and none is changed.  The transforms live here, above the
 * layer that splits a matrix-vector product into banks and commands.
 *
 * The same reasoning in Python, checked over rationals, is emulation/pim_arith/
 * distance.py and test_distance.py.  That file is the reference this one follows. */

#include <stdint.h>
#include "pim_function.h"

/* The longest vector these routines hold in an automatic array.  A vector has to fit
 * one bank row for the slot arithmetic below to work, and a row holds ELEM_COLS columns
 * of WORD_SIZE elements, so that bound is the same one. */
#define VS_MAX_DIM (ELEM_COLS * WORD_SIZE)

enum vs_metric {
    VS_INNER_PRODUCT = 0,
    VS_COSINE        = 1,
    VS_EUCLIDEAN     = 2
};

/* Where a vector sits.  Layout INDEX puts vector i in bank (i % banks) at slot
 * (i / banks), which stores each vector once.  Layout NEIGHBOUR stores, for every
 * vertex, that vertex's own neighbour vectors in consecutive slots across the banks,
 * so expanding a vertex addresses full banks at a time; it costs as many copies of a
 * vector as the vertex degree. */
enum vs_layout {
    VS_LAYOUT_INDEX     = 0,
    VS_LAYOUT_NEIGHBOUR = 1
};

/* How a Euclidean distance is put onto the unit.  EXPANDED is the transform this file
 * describes above: the square is expanded, so one all-bank command computes a dot
 * product in every bank at once and a batch covers as many vectors as there are banks.
 * DIFFERENCE is the shape the PIMVerse implementation uses: the unit is asked for the
 * elementwise absolute difference first and then for the sum of its squares, which
 * needs no bias and no scaling of the query but addresses one bank at a time, so a
 * vector is a sequence of its own.  Both compute the same distance; they differ in how
 * many commands it takes and in how many significant digits survive -- the expanded
 * form subtracts two large numbers, the difference form never forms them. */
enum vs_mapping {
    VS_MAP_EXPANDED   = 0,
    VS_MAP_DIFFERENCE = 1
};

/* One command of each kind the measures issue.  Counted here so that the count the
 * workload meant to issue can be compared with the count the device received. */
struct vs_counts {
    long copy_bkgb;   /* the query moving into the global buffer */
    long wr_bias;     /* |v|^2 going into the accumulators, Euclidean only */
    long mac_abk;     /* one per element column of one batch */
    long rd_mac;      /* one per batch, per channel */
    long af_sbk;      /* the elementwise difference, the difference mapping only */
    long mac_sbk;     /* the sum of squares of that difference, same mapping */
};

struct vs_index {
    PIM_MANAGER *manager;
    int dim;                /* elements per vector */
    int cols_per_vector;    /* dim / WORD_SIZE */
    int banks;              /* banks the all-bank command covers, per channel */
    int slots_per_row;
    int row_base;
    enum vs_layout layout;
    struct vs_counts counts;
};

void vs_index_init(struct vs_index *ix, PIM_MANAGER *manager, int dim,
                   int row_base, enum vs_layout layout);

/* Does a region of `slots` slots fit in the device's rows?  The neighbour-major layout
 * holds as many copies of a vector as the vertex degree, and a device whose rows are
 * few enough cannot hold that -- the row index would run past the end and addresses
 * would collide, which the device model reports as an implausible number of row
 * openings rather than as an error.  So it is asked here, before anything is issued. */
int vs_index_fits(const struct vs_index *ix, long slots);

/* --- the unit's arithmetic, so the host can follow the same order ------------- */

uint16_t vs_bf16(double value);
double   vs_value(uint16_t code);
void     vs_encode(const double *values, uint16_t *codes, int n);
/* The dot product in the order the unit performs it: WORD_SIZE lanes to a pass, each
 * pass into one of two accumulators in turn, each accumulator addition rounded to the
 * accumulator's width. */
double   vs_dot(const uint16_t *a, const uint16_t *b, int n);
/* The same dot product with nothing rounded, for comparison. */
double   vs_dot_exact(const uint16_t *a, const uint16_t *b, int n);

/* --- the transforms ---------------------------------------------------------- */

/* Index side, once per vector.  Writes the stored codes and returns |v|^2 as the bias
 * code the Euclidean path loads.  For the cosine measure the vector is scaled to unit
 * length first. */
uint16_t vs_store_vector(enum vs_metric metric, const double *v, int dim,
                         uint16_t *codes);
/* Query side, once per query.  Writes the codes the device is given and returns the
 * scalar the host adds to whatever the device returns. */
double   vs_prepare_query(enum vs_metric metric, const double *q, int dim,
                          uint16_t *codes);
/* Host side, once per distance: the device's value plus that scalar. */
double   vs_finish(enum vs_metric metric, double pim_value, double query_scalar);

/* --- one batch of distances on the device ------------------------------------ */

/* Issues the commands one all-bank batch needs: the query into the global buffer when
 * it is not there already, the biases when the measure needs them, one compute command
 * per element column, and one result read.  `slot` selects the column span, so the
 * batch covers the vectors of that slot in every bank.  Nothing is read back here --
 * the device model carries no data - so the values come from vs_dot on the host. */
void vs_batch(struct vs_index *ix, enum vs_metric metric, int slot,
              int query_already_loaded, int query_row);

/* One distance in the difference mapping.  The query burst is moved into the global
 * buffer, the unit is asked for the elementwise absolute difference against the stored
 * burst, then for the sum of its squares, and that repeats over the vector's element
 * columns before the accumulator is read.  The commands address the one bank the vector
 * sits in, so unlike vs_batch this is one vector and not one vector per bank.  Euclidean
 * only -- the shape exists because the operands are differences. */
void vs_vector_difference(struct vs_index *ix, int vector, int query_row);

/* The same distance the difference mapping computes, in the unit's order of operations,
 * so the host can follow it.  Squares of absolute differences, summed the way vs_dot
 * sums products. */
double vs_dot_difference(const uint16_t *a, const uint16_t *b, int n);

#endif /* VECTOR_SEARCH_H */
