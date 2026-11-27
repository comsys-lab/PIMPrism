/* Query-aware sparse attention: the page scores and the attention over the pages the
 * scores selected, with both brought down to the dot product the AiM unit performs.
 *
 * WHAT THE METHOD DOES.  The key vectors are grouped into pages of a fixed number of
 * tokens.  Each page keeps, per element, the lowest and the highest value any of its
 * keys has.  A page's score is the sum over the elements of whichever of the two
 * products with the query is larger, which is an upper bound on any single key's
 * contribution; the pages with the highest scores are the ones attention is actually
 * computed over, and the rest are skipped.  Which pages those are is decided by values
 * computed at run time, so this is the second workload whose command stream cannot be
 * written down before it runs.
 *
 * WHY IT FITS THE UNIT UNCHANGED.  Taking the larger of two products per element is
 * not something the unit can do.  But max(a, b) = (a + b)/2 + |a - b|/2, and the upper
 * bound is never below the lower one, so
 *
 *     score = sum max(q_i lo_i, q_i hi_i) = q . centre + |q| . radius
 *
 * with centre = (lo + hi)/2 and radius = (hi - lo)/2.  Both of those are properties of
 * the page and are computed when the page is written, and |q| is one pass over the
 * query on the host.  The element-wise choice disappears and two dot products remain.
 *
 * The same identity checked over rationals is emulation/pim_arith/test_distance.py
 * section 3, and the page selection it implies is section 4.
 *
 * WHAT THE INPUT IS.  The shapes follow the published configuration -- the head width,
 * the tokens per page, the context length and the resulting page count -- but the keys
 * and values are generated here rather than taken from a model, so what this reports is
 * the selection behaviour and the command counts, not a language model's quality.
 */
#include "pim_function.h"
#include "vector_search.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef QS_DIM
#define QS_DIM 128               /* elements per head */
#endif
#ifndef QS_PAGE
#define QS_PAGE 16               /* tokens per page */
#endif
#ifndef QS_CONTEXT
#define QS_CONTEXT 4096          /* tokens held */
#endif
#ifndef QS_SELECT
#define QS_SELECT 16             /* pages attention is computed over */
#endif
#ifndef QS_HEADS
#define QS_HEADS 8               /* key and value heads */
#endif
#ifndef QS_STEPS
#define QS_STEPS 4               /* decode steps traced */
#endif

#define QS_PAGES (QS_CONTEXT / QS_PAGE)
#define QS_SELECTED_TOKENS (QS_SELECT * QS_PAGE)

/* Row bands.  Each region is addressed on its own rows so that one region's slots
 * cannot be read as another's.  The three operands a step loads into the global buffer
 * get a row each as well: the query, the query's elementwise absolute value, and the
 * attention weights.  They are distinct operands, so they cannot share a row -- the
 * address a load issues is what names the operand. */
#define ROW_QUERY     0
#define ROW_QUERY_ABS 1
#define ROW_WEIGHT    2
#define ROW_CENTRE    4
#define ROW_RADIUS    64
#define ROW_KEYS      128
#define ROW_VALUES    1024
#define ROW_HEAD_STRIDE 2048

static double *keys;             /* QS_HEADS * QS_CONTEXT * QS_DIM */
static double *values;
static uint16_t *key_codes;
static uint16_t *value_codes;
static double *lo, *hi;          /* QS_HEADS * QS_PAGES * QS_DIM */
static uint16_t *centre_codes, *radius_codes;

static unsigned int seed = 20261105u;

/* The generated element.  Three uniforms added together give a rough bell; the scale
 * is chosen so that the attention logits over this many elements spread by a few units,
 * which is the range at which a softmax concentrates on a small number of tokens.  A
 * narrower spread would make attention almost uniform, and then skipping most of the
 * context would be wrong for reasons that have nothing to do with the method. */
#define QS_SCALE 2.0

static double next_value(void)
{
    double total = 0.0;
    for (int i = 0; i < 3; i++) {
        seed = seed * 1103515245u + 12345u;
        total += ((seed >> 8) & 0xffffu) / 65536.0 - 0.5;
    }
    return QS_SCALE * total;
}

/* ----------------------------------------------------------------- the page bounds */

static void build_pages(void)
{
    for (int h = 0; h < QS_HEADS; h++) {
        for (int p = 0; p < QS_PAGES; p++) {
            double *page_lo = lo + ((long)h * QS_PAGES + p) * QS_DIM;
            double *page_hi = hi + ((long)h * QS_PAGES + p) * QS_DIM;
            for (int i = 0; i < QS_DIM; i++) {
                page_lo[i] = 1e30;
                page_hi[i] = -1e30;
            }
            for (int j = 0; j < QS_PAGE; j++) {
                const double *k = keys + ((long)h * QS_CONTEXT + p * QS_PAGE + j) * QS_DIM;
                for (int i = 0; i < QS_DIM; i++) {
                    if (k[i] < page_lo[i]) page_lo[i] = k[i];
                    if (k[i] > page_hi[i]) page_hi[i] = k[i];
                }
            }
            /* The two operands the unit is given.  Halving is exact in binary, so the
             * only rounding here is the one every stored element has. */
            uint16_t *c = centre_codes + ((long)h * QS_PAGES + p) * QS_DIM;
            uint16_t *r = radius_codes + ((long)h * QS_PAGES + p) * QS_DIM;
            for (int i = 0; i < QS_DIM; i++) {
                c[i] = vs_bf16((page_lo[i] + page_hi[i]) / 2.0);
                r[i] = vs_bf16((page_hi[i] - page_lo[i]) / 2.0);
            }
        }
    }
}

/* ------------------------------------------------------------------- the two scores */

/* The definition: per element, the larger of the two products. */
static double score_direct(const double *q, int head, int page)
{
    const double *page_lo = lo + ((long)head * QS_PAGES + page) * QS_DIM;
    const double *page_hi = hi + ((long)head * QS_PAGES + page) * QS_DIM;
    double total = 0.0;
    for (int i = 0; i < QS_DIM; i++) {
        double a = q[i] * page_lo[i];
        double b = q[i] * page_hi[i];
        total += a > b ? a : b;
    }
    return total;
}

/* The definition again, but over the bounds as they are stored: the centre and the
 * half-width are what the device holds, and the two bounds come back out of them
 * exactly.  Comparing against this isolates the unit's order of operations from the
 * cost of storing the bounds as elements of the device's format. */
static double score_direct_stored(const double *q, int head, int page)
{
    const uint16_t *c = centre_codes + ((long)head * QS_PAGES + page) * QS_DIM;
    const uint16_t *r = radius_codes + ((long)head * QS_PAGES + page) * QS_DIM;
    double total = 0.0;
    for (int i = 0; i < QS_DIM; i++) {
        double centre = vs_value(c[i]), radius = vs_value(r[i]);
        double a = q[i] * (centre - radius);
        double b = q[i] * (centre + radius);
        total += a > b ? a : b;
    }
    return total;
}

/* The transform: two dot products, in the unit's order of operations. */
static double score_pim(const uint16_t *q_codes, const uint16_t *absolute_codes,
                        int head, int page)
{
    const uint16_t *c = centre_codes + ((long)head * QS_PAGES + page) * QS_DIM;
    const uint16_t *r = radius_codes + ((long)head * QS_PAGES + page) * QS_DIM;
    return vs_dot(q_codes, c, QS_DIM) + vs_dot(absolute_codes, r, QS_DIM);
}

/* -------------------------------------------------------------------- the selection */

static void top_pages(const double *score, int n, int keep, int *out)
{
    for (int i = 0; i < keep; i++) {
        int best = -1;
        for (int p = 0; p < n; p++) {
            int taken = 0;
            for (int j = 0; j < i; j++) {
                if (out[j] == p) { taken = 1; break; }
            }
            if (taken) continue;
            if (best < 0 || score[p] > score[best]) best = p;
        }
        out[i] = best;
    }
}

static int same_set(const int *a, const int *b, int n)
{
    for (int i = 0; i < n; i++) {
        int found = 0;
        for (int j = 0; j < n; j++) {
            if (a[i] == b[j]) { found = 1; break; }
        }
        if (!found) return 0;
    }
    return 1;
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

    size_t per_head = (size_t)QS_CONTEXT * QS_DIM;
    size_t bounds = (size_t)QS_HEADS * QS_PAGES * QS_DIM;
    keys = (double *)malloc(QS_HEADS * per_head * sizeof(double));
    values = (double *)malloc(QS_HEADS * per_head * sizeof(double));
    key_codes = (uint16_t *)malloc(QS_HEADS * per_head * sizeof(uint16_t));
    value_codes = (uint16_t *)malloc(QS_HEADS * per_head * sizeof(uint16_t));
    lo = (double *)malloc(bounds * sizeof(double));
    hi = (double *)malloc(bounds * sizeof(double));
    centre_codes = (uint16_t *)malloc(bounds * sizeof(uint16_t));
    radius_codes = (uint16_t *)malloc(bounds * sizeof(uint16_t));
    if (!keys || !values || !key_codes || !value_codes || !lo || !hi
            || !centre_codes || !radius_codes) {
        fprintf(stderr, "[!] out of memory\n");
        return 1;
    }

    /* The keys of one page share a direction and differ by a smaller amount around it.
     * Real keys have that property -- neighbouring tokens are alike -- and it is what
     * makes a page's bound tight enough to be worth testing: bounds over sixteen
     * unrelated vectors are wide and nearly equal from page to page, and then the
     * selection carries no information and the error below would be a property of the
     * generated input rather than of the method.  The values are drawn independently. */
    for (int h = 0; h < QS_HEADS; h++) {
        for (int p = 0; p < QS_PAGES; p++) {
            double direction[QS_DIM];
            for (int i = 0; i < QS_DIM; i++) direction[i] = next_value();
            for (int j = 0; j < QS_PAGE; j++) {
                long token = (long)p * QS_PAGE + j;
                for (int i = 0; i < QS_DIM; i++) {
                    size_t at = ((size_t)h * QS_CONTEXT + token) * QS_DIM + i;
                    keys[at] = direction[i] + 0.4 * next_value();
                    values[at] = next_value();
                    key_codes[at] = vs_bf16(keys[at]);
                    value_codes[at] = vs_bf16(values[at]);
                }
            }
        }
    }
    build_pages();

    /* Four regions, each on its own rows.  The key region's page size equals the number
     * of banks an all-bank command covers, so one page is exactly one batch: the tokens
     * of a page land one per bank and the slot index is the page index. */
    struct vs_index centre_ix, radius_ix, key_ix, value_ix;
    vs_index_init(&centre_ix, manager, QS_DIM, ROW_CENTRE, VS_LAYOUT_INDEX);
    vs_index_init(&radius_ix, manager, QS_DIM, ROW_RADIUS, VS_LAYOUT_INDEX);
    vs_index_init(&key_ix, manager, QS_DIM, ROW_KEYS, VS_LAYOUT_INDEX);
    /* The value side contracts over the selected tokens, so its vector length is the
     * number of those tokens and its outputs are the head's elements. */
    vs_index_init(&value_ix, manager, QS_SELECTED_TOKENS, ROW_VALUES, VS_LAYOUT_INDEX);

    /* Does every region of every head fit the device's rows?  A region is placed at its
     * own row band and the band is shifted once per head, so the last head is the one
     * that can run past the end.  Asked before anything is issued, because a row index
     * that overflows does not fail -- it wraps, and two regions then name the same
     * address, which the device model reports as an implausible number of row openings
     * rather than as an error. */
    {
        struct { const char *name; struct vs_index *ix; int base; long slots; } region[] = {
            { "centre", &centre_ix, ROW_CENTRE, QS_PAGES / centre_ix.banks },
            { "radius", &radius_ix, ROW_RADIUS, QS_PAGES / radius_ix.banks },
            { "keys",   &key_ix,    ROW_KEYS,   QS_CONTEXT / key_ix.banks },
            { "values", &value_ix,  ROW_VALUES, QS_DIM / value_ix.banks },
        };
        int last = (QS_HEADS - 1) * ROW_HEAD_STRIDE;
        for (unsigned r = 0; r < sizeof region / sizeof region[0]; r++) {
            struct vs_index probe = *region[r].ix;
            probe.row_base = region[r].base + last;
            if (!vs_index_fits(&probe, region[r].slots)) {
                fprintf(stderr, "\nlayout_fits 0\n");
                fprintf(stderr, "the %s region of the last head starts at row %d and "
                                "needs %ld more, and the device has %ld\n",
                        region[r].name, probe.row_base,
                        (region[r].slots + probe.slots_per_row - 1) / probe.slots_per_row,
                        (long)1 << NUM_ROW_BIT_);
                fprintf(stderr, "the row band is shifted by %d per head over %d heads\n",
                        ROW_HEAD_STRIDE, QS_HEADS);
                return 2;
            }
        }
        fprintf(stderr, "layout_fits 1  last head value rows %d of %ld\n",
                ROW_VALUES + last + QS_DIM / value_ix.banks / value_ix.slots_per_row,
                (long)1 << NUM_ROW_BIT_);
    }

#if PIM_SIM
    SIM_START();
#endif

    long identical = 0, identical_original = 0, trials = 0;
    double worst_relative = 0.0;           /* against the stored bounds */
    double worst_relative_unrounded = 0.0; /* against the definition in full precision */
    double error_sum = 0.0, reference_sum = 0.0;

    for (int step = 0; step < QS_STEPS; step++) {
        for (int head = 0; head < QS_HEADS; head++) {
            double q[QS_DIM], absolute[QS_DIM];
            for (int i = 0; i < QS_DIM; i++) {
                q[i] = next_value();
                absolute[i] = fabs(q[i]);
            }
            uint16_t q_codes[QS_DIM], absolute_codes[QS_DIM];
            vs_encode(q, q_codes, QS_DIM);
            for (int i = 0; i < QS_DIM; i++) {
                absolute_codes[i] = vs_bf16(fabs(vs_value(q_codes[i])));
            }

            int row_offset = head * ROW_HEAD_STRIDE;
            centre_ix.row_base = ROW_CENTRE + row_offset;
            radius_ix.row_base = ROW_RADIUS + row_offset;
            key_ix.row_base = ROW_KEYS + row_offset;
            value_ix.row_base = ROW_VALUES + row_offset;

            /* The scores.  The query goes into the global buffer, every centre slot is
             * computed against it, then the absolute query replaces it and every radius
             * slot is computed.  Two operands, two loads. */
            static double direct[QS_PAGES], stored[QS_PAGES], through[QS_PAGES];
            int slots = QS_PAGES / centre_ix.banks;
            for (int s = 0; s < slots; s++) {
                vs_batch(&centre_ix, VS_INNER_PRODUCT, s, s != 0, ROW_QUERY + row_offset);
            }
            for (int s = 0; s < slots; s++) {
                vs_batch(&radius_ix, VS_INNER_PRODUCT, s, s != 0,
                         ROW_QUERY_ABS + row_offset);
            }
            for (int p = 0; p < QS_PAGES; p++) {
                direct[p] = score_direct(q, head, p);
                stored[p] = score_direct_stored(q, head, p);
                through[p] = score_pim(q_codes, absolute_codes, head, p);
                double scale = fabs(stored[p]) > 1e-12 ? fabs(stored[p]) : 1.0;
                double relative = fabs(stored[p] - through[p]) / scale;
                if (relative > worst_relative) worst_relative = relative;
                /* The same difference against the definition evaluated in full
                 * precision on the original values, which is the figure to report when
                 * the question is how far the device's page score is from the score the
                 * algorithm defines.  It includes what the element format costs, and the
                 * one above does not. */
                double scale_unrounded = fabs(direct[p]) > 1e-12 ? fabs(direct[p]) : 1.0;
                double relative_unrounded = fabs(direct[p] - through[p]) / scale_unrounded;
                if (relative_unrounded > worst_relative_unrounded) {
                    worst_relative_unrounded = relative_unrounded;
                }
            }

            int chosen_direct[QS_SELECT], chosen_stored[QS_SELECT], chosen[QS_SELECT];
            top_pages(direct, QS_PAGES, QS_SELECT, chosen_direct);
            top_pages(stored, QS_PAGES, QS_SELECT, chosen_stored);
            top_pages(through, QS_PAGES, QS_SELECT, chosen);
            trials++;
            if (same_set(chosen, chosen_stored, QS_SELECT)) identical++;
            if (same_set(chosen, chosen_direct, QS_SELECT)) identical_original++;

            /* Attention over the pages that were chosen.  One batch per page, because a
             * page's tokens are one per bank. */
            static double logit[QS_SELECTED_TOKENS];
            int n_tokens = 0;
            for (int i = 0; i < QS_SELECT; i++) {
                int page = chosen[i];
                /* The global buffer still holds the absolute query from the radius
                 * pass, so the query itself has to be put back before the keys. */
                vs_batch(&key_ix, VS_INNER_PRODUCT, page, i != 0,
                         ROW_QUERY + row_offset);
                for (int j = 0; j < QS_PAGE; j++) {
                    long token = (long)page * QS_PAGE + j;
                    logit[n_tokens++] = vs_dot(q_codes,
                        key_codes + ((long)head * QS_CONTEXT + token) * QS_DIM, QS_DIM);
                }
            }

            /* The weights are a host computation: the unit has no exponential. */
            double top = logit[0];
            for (int t = 1; t < n_tokens; t++) if (logit[t] > top) top = logit[t];
            double total = 0.0;
            static double weight[QS_SELECTED_TOKENS];
            for (int t = 0; t < n_tokens; t++) {
                weight[t] = exp(logit[t] - top);
                total += weight[t];
            }
            for (int t = 0; t < n_tokens; t++) weight[t] /= total;

            /* The weighted sum of the values: the weights are the operand in the global
             * buffer and the values are the stored matrix, one output element per bank. */
            uint16_t weight_codes[QS_SELECTED_TOKENS];
            vs_encode(weight, weight_codes, n_tokens);
            int value_slots = QS_DIM / value_ix.banks;
            for (int s = 0; s < value_slots; s++) {
                vs_batch(&value_ix, VS_INNER_PRODUCT, s, s != 0, ROW_WEIGHT + row_offset);
            }

            static double out[QS_DIM];
            for (int i = 0; i < QS_DIM; i++) {
                out[i] = 0.0;
                int t = 0;
                for (int c = 0; c < QS_SELECT; c++) {
                    int page = chosen[c];
                    for (int j = 0; j < QS_PAGE; j++, t++) {
                        long token = (long)page * QS_PAGE + j;
                        out[i] += weight[t]
                                * values[((long)head * QS_CONTEXT + token) * QS_DIM + i];
                    }
                }
            }

            /* Attention over every token, for the error the skipping costs. */
            static double dense_logit[QS_CONTEXT];
            top = -1e30;
            for (long t = 0; t < QS_CONTEXT; t++) {
                dense_logit[t] = 0.0;
                const double *k = keys + ((long)head * QS_CONTEXT + t) * QS_DIM;
                for (int i = 0; i < QS_DIM; i++) dense_logit[t] += q[i] * k[i];
                if (dense_logit[t] > top) top = dense_logit[t];
            }
            total = 0.0;
            for (long t = 0; t < QS_CONTEXT; t++) {
                dense_logit[t] = exp(dense_logit[t] - top);
                total += dense_logit[t];
            }
            static double dense_out[QS_DIM];
            for (int i = 0; i < QS_DIM; i++) dense_out[i] = 0.0;
            for (long t = 0; t < QS_CONTEXT; t++) {
                double w = dense_logit[t] / total;
                const double *v = values + ((long)head * QS_CONTEXT + t) * QS_DIM;
                for (int i = 0; i < QS_DIM; i++) dense_out[i] += w * v[i];
            }
            for (int i = 0; i < QS_DIM; i++) {
                double diff = out[i] - dense_out[i];
                error_sum += diff * diff;
                reference_sum += dense_out[i] * dense_out[i];
            }
        }
    }

#if PIM_SIM
    SIM_STOP();
#endif

    long copy_bkgb = centre_ix.counts.copy_bkgb + radius_ix.counts.copy_bkgb
                   + key_ix.counts.copy_bkgb + value_ix.counts.copy_bkgb;
    long mac_abk = centre_ix.counts.mac_abk + radius_ix.counts.mac_abk
                 + key_ix.counts.mac_abk + value_ix.counts.mac_abk;
    long rd_mac = centre_ix.counts.rd_mac + radius_ix.counts.rd_mac
                + key_ix.counts.rd_mac + value_ix.counts.rd_mac;
    long wr_bias = centre_ix.counts.wr_bias + radius_ix.counts.wr_bias
                 + key_ix.counts.wr_bias + value_ix.counts.wr_bias;

    fprintf(stderr, "\n== sparse attention\n");
    fprintf(stderr, "head width %d  tokens per page %d  context %d  pages %d  "
                    "pages kept %d  heads %d  steps %d\n",
            QS_DIM, QS_PAGE, QS_CONTEXT, QS_PAGES, QS_SELECT, QS_HEADS, QS_STEPS);
    fprintf(stderr, "sparsity %.4f\n", 1.0 - (double)QS_SELECT / (double)QS_PAGES);
    fprintf(stderr, "identical_page_sets %.4f\n", (double)identical / (double)trials);
    fprintf(stderr, "identical_page_sets_against_unrounded %.4f\n",
            (double)identical_original / (double)trials);
    fprintf(stderr, "worst_relative_score_difference %.3e\n", worst_relative);
    fprintf(stderr, "worst_relative_score_difference_against_unrounded %.3e\n",
            worst_relative_unrounded);

    /* What dense attention would issue, for the same traced steps and heads.  Computed
     * from the same quantities the selective path uses rather than measured, because
     * running it is not the point: the key side covers every page instead of the chosen
     * ones, the value side contracts over every token instead of the chosen ones, and
     * there is no page score to compute.
     *
     * Note what this says and what it does not.  The saving is not the sparsity: the
     * page score itself costs compute commands, and at these sizes it costs as much as
     * the attention over the chosen pages. */
    {
        long trials = (long)QS_STEPS * QS_HEADS;
        long key_columns = QS_DIM / WORD_SIZE;
        long dense_key = (long)QS_PAGES * key_columns;
        long dense_value = (long)(QS_DIM / key_ix.banks) * (QS_CONTEXT / WORD_SIZE);
        long dense = trials * (dense_key + dense_value);
        long selective = key_ix.counts.mac_abk + centre_ix.counts.mac_abk
                       + radius_ix.counts.mac_abk + value_ix.counts.mac_abk;
        long scoring = centre_ix.counts.mac_abk + radius_ix.counts.mac_abk;
        fprintf(stderr, "dense_MAC_ABK %ld\n", dense);
        fprintf(stderr, "selective_MAC_ABK %ld\n", selective);
        fprintf(stderr, "page_scoring_MAC_ABK %ld\n", scoring);
        fprintf(stderr, "MAC_ABK_saving %.4f\n",
                1.0 - (double)selective / (double)dense);
        fprintf(stderr, "MAC_ABK_saving_without_page_scoring %.4f\n",
                1.0 - (double)(selective - scoring) / (double)dense);
    }
    fprintf(stderr, "relative_l2_error_against_dense %.4f\n",
            sqrt(error_sum / reference_sum));
    fprintf(stderr, "issued_COPY_BKGB %ld\n", copy_bkgb);
    fprintf(stderr, "issued_WR_BIAS %ld\n", wr_bias);
    fprintf(stderr, "issued_MAC_ABK %ld\n", mac_abk);
    fprintf(stderr, "issued_RD_MAC %ld\n", rd_mac);

#if !TRACE_MODE
    PIMremove(manager);
#endif
    return 0;
}
