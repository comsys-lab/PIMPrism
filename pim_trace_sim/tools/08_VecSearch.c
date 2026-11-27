/* Approximate nearest-neighbour search over a navigable small-world index, with the
 * distances computed by the PIM.
 *
 * WHY THIS KERNEL LOOKS DIFFERENT FROM THE OTHERS.  A matrix-vector product knows
 * every address it will touch before it starts.  This search does not: which vertex it
 * visits next, and whether it stops at all, is decided by distances that are only known
 * once they have been computed.  So the program computes the distances as it goes, in
 * the order and with the field widths the unit uses, decides the path from those
 * values, and issues a PIM command only for work that is actually performed.  The
 * trace that comes out therefore contains the executed path and nothing else.
 *
 * WHAT IS MEASURED AND WHAT IS NOT.  The commands below are the device's work.  The
 * priority queues, the visited set and the one scalar each distance needs afterwards
 * are the host's work and are not in the trace.
 *
 * The distance transforms are in vector_search.c; the same transforms checked over
 * rationals are in emulation/pim_arith/test_distance.py.
 */
#include "pim_function.h"
#include "vector_search.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef VS_N
#define VS_N 100000              /* vertices in the index */
#endif
#ifndef VS_DIM
#define VS_DIM 128
#endif
#ifndef VS_M
#define VS_M 32                  /* neighbours per vertex */
#endif
#ifndef VS_EF_CONSTRUCTION
#define VS_EF_CONSTRUCTION 40
#endif
#ifndef VS_EF
#define VS_EF 16                 /* the search width */
#endif
#ifndef VS_QUEUE
#define VS_QUEUE 256             /* the priority queue's capacity */
#endif
#ifndef VS_K
#define VS_K 10                  /* neighbours returned */
#endif
#ifndef VS_QUERIES
#define VS_QUERIES 100           /* queries used for the recall comparison */
#endif
#ifndef VS_TRACE_QUERIES
#define VS_TRACE_QUERIES 4       /* queries whose commands go into the trace */
#endif
#ifndef VS_METRIC
#define VS_METRIC 2              /* 0 inner product, 1 cosine, 2 Euclidean */
#endif
#ifndef VS_LAYOUT
#define VS_LAYOUT 0              /* 0 index order, 1 neighbour-major */
#endif
#ifndef VS_MODE
#define VS_MODE 0                /* 0 index search, 1 exhaustive search */
#endif
#ifndef VS_MAPPING
#define VS_MAPPING 0             /* 0 expanded dot product, 1 squared differences */
#endif
#ifndef VS_BRUTE_N
#define VS_BRUTE_N VS_N          /* vectors the exhaustive search compares */
#endif
#ifndef VS_MAX_LEVEL
#define VS_MAX_LEVEL 8
#endif
#ifndef VS_BASE_PATH
#define VS_BASE_PATH "/sub_storage/choi_sub_storage/bigann/bigann_base.bvecs"
#endif
#ifndef VS_QUERY_PATH
#define VS_QUERY_PATH "/sub_storage/choi_sub_storage/bigann/bigann_learn.bvecs"
#endif

static const enum vs_metric METRIC = (enum vs_metric)VS_METRIC;

/* ------------------------------------------------------------------- the data */

static float *base_vectors;      /* VS_N * VS_DIM */
static float *query_vectors;     /* VS_QUERIES * VS_DIM */
static uint16_t *base_codes;     /* the stored elements, as the unit sees them */
static uint16_t *base_bias;      /* |v|^2 per vector, the Euclidean path's bias */

/* One vector out of a file of (int32 dimension, dimension bytes) records. */
static int read_bvecs(const char *path, long skip, long count, int dim, float *out)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[!] cannot open %s\n", path);
        return 0;
    }
    long record = 4 + dim;
    if (fseek(f, skip * record, SEEK_SET) != 0) {
        fclose(f);
        return 0;
    }
    unsigned char *raw = (unsigned char *)malloc(dim);
    for (long i = 0; i < count; i++) {
        int32_t d = 0;
        if (fread(&d, 4, 1, f) != 1 || d != dim || fread(raw, 1, dim, f) != (size_t)dim) {
            fprintf(stderr, "[!] %s ended after %ld records\n", path, i);
            free(raw);
            fclose(f);
            return 0;
        }
        for (int j = 0; j < dim; j++) {
            out[i * dim + j] = (float)raw[j];
        }
    }
    free(raw);
    fclose(f);
    return 1;
}

/* ------------------------------------------------------------- the two distances */

/* The reference: full host precision, no transform.  Smaller is closer. */
static double distance_exact(const float *q, int id)
{
    const float *v = base_vectors + (long)id * VS_DIM;
    double total = 0.0;
    if (METRIC == VS_EUCLIDEAN) {
        for (int i = 0; i < VS_DIM; i++) {
            double t = (double)q[i] - (double)v[i];
            total += t * t;
        }
        return total;
    }
    double dot = 0.0, nq = 0.0, nv = 0.0;
    for (int i = 0; i < VS_DIM; i++) {
        dot += (double)q[i] * (double)v[i];
        nq += (double)q[i] * (double)q[i];
        nv += (double)v[i] * (double)v[i];
    }
    if (METRIC == VS_COSINE) {
        double len = sqrt(nq) * sqrt(nv);
        return len == 0.0 ? 1.0 : 1.0 - dot / len;
    }
    return -dot;                 /* the inner-product measure: larger dot, closer */
}

/* The device's: the transform, the unit's order of operations, and the host's one
 * scalar afterwards. */
static double distance_pim(const uint16_t *query_codes, double query_scalar, int id)
{
    const uint16_t *v = base_codes + (long)id * VS_DIM;
    double value = vs_dot(query_codes, v, VS_DIM);
    if (METRIC == VS_EUCLIDEAN) {
        value += vs_value(base_bias[id]);          /* the bias load's contribution */
    }
    double out = vs_finish(METRIC, value, query_scalar);
    return METRIC == VS_INNER_PRODUCT ? -out : out;
}

/* The same distance in the difference mapping: the unit is asked for the elementwise
 * absolute difference and then for the sum of its squares, so there is no bias to add
 * and the query is the plain one -- the -2 scaling exists only to make the expanded
 * form's cross term come out of a dot product. */
static double distance_pim_difference(const uint16_t *query_codes, int id)
{
    const uint16_t *v = base_codes + (long)id * VS_DIM;
    return vs_dot_difference(query_codes, v, VS_DIM);
}

/* ------------------------------------------------------------------- the graph */

static int *neighbours[VS_MAX_LEVEL];
static unsigned char *degree[VS_MAX_LEVEL];
static signed char *top_level;
static int entry_point = -1;
static int entry_level = 0;

static int *nbr_of(int level, int id) { return neighbours[level] + (long)id * VS_M; }

/* ------------------------------------------------------- heaps over (distance, id) */

struct item { double d; int id; };

/* A fixed-capacity heap.  `far` chooses the ordering and what happens when it is
 * full.  A result set keeps the farthest at the root, so filling it evicts the root
 * and the ef nearest survive.  A candidate set keeps the nearest at the root, and a
 * binary heap cannot find its farthest cheaply, so filling it turns the new candidate
 * away instead: the queue's capacity is a hard limit on how much of the frontier the
 * search carries, which is what the published configuration's queue size is. */
struct heap { struct item *a; int n, cap, far; };

static void heap_init(struct heap *h, struct item *storage, int cap, int far)
{
    h->a = storage; h->n = 0; h->cap = cap; h->far = far;
}

static int worse(struct heap *h, struct item x, struct item y)
{
    return h->far ? (x.d < y.d) : (x.d > y.d);
}

static void heap_push(struct heap *h, double d, int id)
{
    struct item x = { d, id };
    if (h->n == h->cap) {
        if (!h->far) {
            return;                      /* the frontier is as wide as it may get */
        }
        if (!worse(h, x, h->a[0])) {
            return;                      /* the root is already better than this */
        }
        h->a[0] = x;
        int i = 0;
        for (;;) {
            int l = 2 * i + 1, r = l + 1, best = i;
            if (l < h->n && worse(h, h->a[best], h->a[l])) best = l;
            if (r < h->n && worse(h, h->a[best], h->a[r])) best = r;
            if (best == i) break;
            struct item t = h->a[i]; h->a[i] = h->a[best]; h->a[best] = t;
            i = best;
        }
        return;
    }
    int i = h->n++;
    h->a[i] = x;
    while (i > 0) {
        int p = (i - 1) / 2;
        if (!worse(h, h->a[p], h->a[i])) break;
        struct item t = h->a[p]; h->a[p] = h->a[i]; h->a[i] = t;
        i = p;
    }
}

static struct item heap_pop(struct heap *h)
{
    struct item out = h->a[0];
    h->a[0] = h->a[--h->n];
    int i = 0;
    for (;;) {
        int l = 2 * i + 1, r = l + 1, best = i;
        if (l < h->n && worse(h, h->a[best], h->a[l])) best = l;
        if (r < h->n && worse(h, h->a[best], h->a[r])) best = r;
        if (best == i) break;
        struct item t = h->a[i]; h->a[i] = h->a[best]; h->a[best] = t;
        i = best;
    }
    return out;
}

/* ------------------------------------------------------------- the search itself */

/* The visited set, as a stamped array so it need not be cleared between searches. */
static int *visit_stamp;
static int stamp = 0;

/* Everything the search needs to know about how distances are obtained.  Whichever
 * path is in use, the algorithm below is the same; that is the point of the
 * comparison. */
struct probe {
    const float *q;              /* the query, for the reference path */
    const uint16_t *codes;       /* the query's codes, for the device path */
    double scalar;               /* the host's scalar for the device path */
    int use_pim;
    int emit;                    /* issue PIM commands for the work performed */
    struct vs_index *ix;
    int query_loaded;
    int query_row;
    long distances;              /* distances computed */
    /* What a vertex expansion costs in lanes.  One all-bank batch computes one vector
     * per bank, but an expansion wants only the neighbours of one vertex, so in index
     * order the lanes a batch computes and the lanes the expansion uses are not the
     * same number.  Both are counted so the difference can be reported rather than
     * inferred. */
    long expansions;             /* vertex expansions that issued commands */
    long batches;                /* all-bank batches issued */
};

static double probe_distance(struct probe *p, int id)
{
    p->distances++;
    if (!p->use_pim) {
        return distance_exact(p->q, id);
    }
    return VS_MAPPING == VS_MAP_DIFFERENCE ? distance_pim_difference(p->codes, id)
                                           : distance_pim(p->codes, p->scalar, id);
}

/* The commands one vertex expansion needs.  In index order a vector sits in one bank,
 * so a batch covers the vectors that share a slot across the banks and only the slots
 * the wanted vectors fall in are addressed.  In neighbour-major order a vertex's own
 * neighbours occupy whole slots, so the batches are known from the vertex alone. */
static void emit_expansion(struct probe *p, int vertex, const int *wanted, int count)
{
    if (!p->emit || count == 0) {
        return;
    }
    struct vs_index *ix = p->ix;
    int banks = ix->banks;
    p->expansions++;

    if (VS_LAYOUT == VS_LAYOUT_NEIGHBOUR) {
        int slots_per_vertex = (VS_M + banks - 1) / banks;
        int base = vertex * slots_per_vertex;
        for (int s = 0; s < slots_per_vertex; s++) {
            vs_batch(ix, METRIC, base + s, p->query_loaded, p->query_row);
            p->query_loaded = 1;
            p->batches++;
        }
        return;
    }

    /* Index order: collect the slots, in ascending order, without repeats. */
    int slots[VS_M];
    int n = 0;
    for (int i = 0; i < count; i++) {
        int slot = wanted[i] / banks;
        int seen = 0;
        for (int j = 0; j < n; j++) {
            if (slots[j] == slot) { seen = 1; break; }
        }
        if (!seen) {
            slots[n++] = slot;
        }
    }
    for (int i = 1; i < n; i++) {                /* ascending, as the rows are walked */
        int key = slots[i], j = i - 1;
        while (j >= 0 && slots[j] > key) { slots[j + 1] = slots[j]; j--; }
        slots[j + 1] = key;
    }
    for (int i = 0; i < n; i++) {
        vs_batch(ix, METRIC, slots[i], p->query_loaded, p->query_row);
        p->query_loaded = 1;
        p->batches++;
    }
}

/* One layer of the greedy search.  `results` comes back holding the ef nearest found,
 * farthest at the root. */
static void search_layer(struct probe *p, int level, const int *entries, int n_entries,
                         int ef, struct heap *results)
{
    static struct item candidate_storage[VS_QUEUE];
    struct heap candidates;
    heap_init(&candidates, candidate_storage, VS_QUEUE, 0);

    stamp++;
    for (int i = 0; i < n_entries; i++) {
        int id = entries[i];
        if (visit_stamp[id] == stamp) continue;
        visit_stamp[id] = stamp;
        double d = probe_distance(p, id);
        heap_push(&candidates, d, id);
        heap_push(results, d, id);
    }

    while (candidates.n > 0) {
        struct item nearest = heap_pop(&candidates);
        /* The stop test reads a distance that was computed at run time; this is the
         * branch a trace generated ahead of time cannot resolve. */
        if (results->n >= ef && nearest.d > results->a[0].d) {
            break;
        }

        int wanted[VS_M];
        int n_wanted = 0;
        const int *nbr = nbr_of(level, nearest.id);
        int deg = degree[level][nearest.id];
        for (int i = 0; i < deg; i++) {
            int id = nbr[i];
            if (visit_stamp[id] == stamp) continue;
            visit_stamp[id] = stamp;
            wanted[n_wanted++] = id;
        }

        emit_expansion(p, nearest.id, wanted, n_wanted);

        for (int i = 0; i < n_wanted; i++) {
            int id = wanted[i];
            double d = probe_distance(p, id);
            if (results->n < ef || d < results->a[0].d) {
                heap_push(&candidates, d, id);
                heap_push(results, d, id);
            }
        }
    }
}

/* The descent above the layer being searched: one nearest vertex, no queue. */
static int greedy_descend(struct probe *p, int from, int from_level, int to_level)
{
    int current = from;
    double best = probe_distance(p, current);
    for (int level = from_level; level > to_level; level--) {
        int moved = 1;
        while (moved) {
            moved = 0;
            const int *nbr = nbr_of(level, current);
            int deg = degree[level][current];
            int wanted[VS_M];
            int n_wanted = 0;
            for (int i = 0; i < deg; i++) {
                wanted[n_wanted++] = nbr[i];
            }
            emit_expansion(p, current, wanted, n_wanted);
            for (int i = 0; i < deg; i++) {
                double d = probe_distance(p, nbr[i]);
                if (d < best) {
                    best = d;
                    current = nbr[i];
                    moved = 1;
                }
            }
        }
    }
    return current;
}

/* The exhaustive search.  Every stored vector is compared, so unlike the index search
 * the work is known before the run: the commands are one sweep over the stored slots
 * rather than a sequence the distances decide.  That is what makes this the workload to
 * measure first -- it shows the distance running on a device without the graph's
 * data-dependent control flow in the way. */
static void scan(struct probe *p, int n, int k, int *out, int *n_out)
{
    static struct item result_storage[VS_K];
    struct heap results;
    heap_init(&results, result_storage, k, 1);

    for (int id = 0; id < n; id++) {
        heap_push(&results, probe_distance(p, id), id);
    }

    if (p->emit) {
        struct vs_index *ix = p->ix;
        if (VS_MAPPING == VS_MAP_DIFFERENCE) {
            /* One bank at a time, so one sequence per vector. */
            for (int id = 0; id < n; id++) {
                vs_vector_difference(ix, id, p->query_row);
            }
        } else {
            /* One all-bank batch covers the vectors that share a slot across the banks,
             * and the sweep wants all of them, so no lane is discarded here. */
            long slots = ((long)n + ix->banks - 1) / ix->banks;
            for (long slot = 0; slot < slots; slot++) {
                vs_batch(ix, METRIC, (int)slot, p->query_loaded, p->query_row);
                p->query_loaded = 1;
                p->batches++;
            }
        }
    }

    *n_out = 0;
    while (results.n > 0) out[(*n_out)++] = heap_pop(&results).id;
    for (int i = 0; i < *n_out / 2; i++) {
        int t = out[i];
        out[i] = out[*n_out - 1 - i];
        out[*n_out - 1 - i] = t;
    }
}

static void search(struct probe *p, int ef, int k, int *out, int *n_out)
{
    static struct item result_storage[VS_QUEUE];
    struct heap results;
    heap_init(&results, result_storage, ef, 1);

    if (entry_point < 0) { *n_out = 0; return; }
    int start = greedy_descend(p, entry_point, entry_level, 0);
    int entries[1] = { start };
    search_layer(p, 0, entries, 1, ef, &results);

    /* The ef found, nearest first, cut to k. */
    struct item taken[VS_QUEUE];
    int n = 0;
    while (results.n > 0) {
        taken[n++] = heap_pop(&results);          /* farthest first */
    }
    *n_out = 0;
    for (int i = n - 1; i >= 0 && *n_out < k; i--) {
        out[(*n_out)++] = taken[i].id;
    }
}

/* ------------------------------------------------------------------- the build */

/* The index is built once, on the host, at full precision -- a one-off job that is not
 * part of a query's work and not part of what the device is measured on.  Neighbour
 * selection keeps the M nearest rather than the published heuristic; that makes the
 * graph slightly worse and both search paths walk the same graph, so the comparison
 * between them is unaffected. */
static void connect(int level, int id, struct item *found, int n_found)
{
    int *nbr = nbr_of(level, id);
    int deg = 0;
    for (int i = n_found - 1; i >= 0 && deg < VS_M; i--) {
        if (found[i].id != id) {
            nbr[deg++] = found[i].id;
        }
    }
    degree[level][id] = (unsigned char)deg;

    for (int i = 0; i < deg; i++) {
        int other = nbr[i];
        int *their = nbr_of(level, other);
        int their_deg = degree[level][other];
        int present = 0;
        for (int j = 0; j < their_deg; j++) {
            if (their[j] == id) { present = 1; break; }
        }
        if (present) continue;

        if (their_deg < VS_M) {
            their[their_deg] = id;
            degree[level][other] = (unsigned char)(their_deg + 1);
            continue;
        }
        /* Full: keep the M nearest to `other`, which may or may not include `id`. */
        const float *anchor = base_vectors + (long)other * VS_DIM;
        double d_new = distance_exact(anchor, id);
        int worst = -1;
        double worst_d = d_new;
        for (int j = 0; j < their_deg; j++) {
            double d = distance_exact(anchor, their[j]);
            if (d > worst_d) { worst_d = d; worst = j; }
        }
        if (worst >= 0) {
            their[worst] = id;
        }
    }
}

static void build(void)
{
    unsigned int seed = 20261105u;
    double mL = 1.0 / log((double)VS_M);

    for (int id = 0; id < VS_N; id++) {
        seed = seed * 1103515245u + 12345u;
        double u = ((seed >> 8) & 0xffffffu) / (double)0x1000000u;
        if (u <= 0.0) u = 1e-9;
        int level = (int)(-log(u) * mL);
        if (level >= VS_MAX_LEVEL) level = VS_MAX_LEVEL - 1;
        top_level[id] = (signed char)level;

        if (entry_point < 0) {
            entry_point = id;
            entry_level = level;
            for (int l = 0; l <= level; l++) degree[l][id] = 0;
            continue;
        }

        const float *v = base_vectors + (long)id * VS_DIM;
        struct probe p = { v, NULL, 0.0, 0, 0, NULL, 0, 0, 0, 0, 0 };
        int start = greedy_descend(&p, entry_point, entry_level,
                                   level < entry_level ? level : entry_level);

        for (int l = (level < entry_level ? level : entry_level); l >= 0; l--) {
            static struct item found_storage[VS_QUEUE];
            struct heap found;
            heap_init(&found, found_storage, VS_EF_CONSTRUCTION, 1);
            int entries[1] = { start };
            search_layer(&p, l, entries, 1, VS_EF_CONSTRUCTION, &found);

            struct item ordered[VS_QUEUE];
            int n = 0;
            while (found.n > 0) ordered[n++] = heap_pop(&found);   /* farthest first */
            connect(l, id, ordered, n);
            if (n > 0) start = ordered[n - 1].id;
        }
        for (int l = (level < entry_level ? level : entry_level) + 1; l <= level; l++) {
            degree[l][id] = 0;
        }
        if (level > entry_level) {
            entry_point = id;
            entry_level = level;
        }
        if ((id + 1) % 20000 == 0) {
            fprintf(stderr, "    built %d of %d\n", id + 1, VS_N);
        }
    }
}

/* ------------------------------------------------------------------- the report */

static int in_list(const int *list, int n, int id)
{
    for (int i = 0; i < n; i++) if (list[i] == id) return 1;
    return 0;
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

    base_vectors = (float *)malloc((size_t)VS_N * VS_DIM * sizeof(float));
    query_vectors = (float *)malloc((size_t)VS_QUERIES * VS_DIM * sizeof(float));
    base_codes = (uint16_t *)malloc((size_t)VS_N * VS_DIM * sizeof(uint16_t));
    base_bias = (uint16_t *)malloc((size_t)VS_N * sizeof(uint16_t));
    visit_stamp = (int *)calloc(VS_N, sizeof(int));
    top_level = (signed char *)calloc(VS_N, 1);
    for (int l = 0; l < VS_MAX_LEVEL; l++) {
        neighbours[l] = (int *)calloc((size_t)VS_N * VS_M, sizeof(int));
        degree[l] = (unsigned char *)calloc(VS_N, 1);
    }
    if (!base_vectors || !query_vectors || !base_codes || !base_bias) {
        fprintf(stderr, "[!] out of memory\n");
        return 1;
    }

    fprintf(stderr, "  reading %d base vectors and %d queries\n", VS_N, VS_QUERIES);
    if (!read_bvecs(VS_BASE_PATH, 0, VS_N, VS_DIM, base_vectors) ||
        !read_bvecs(VS_QUERY_PATH, 0, VS_QUERIES, VS_DIM, query_vectors)) {
        return 1;
    }

    /* The index side of the transform: the stored elements, and the bias the Euclidean
     * path needs beside each vector. */
    const char *env_codes = getenv("AIM_BASE_CODES");
    const char *env_bias = getenv("AIM_BASE_BIAS");
    if (env_codes && env_bias) {
        FILE *fc = fopen(env_codes, "rb");
        if (fc) {
            size_t nread = fread(base_codes, sizeof(uint16_t), (size_t)VS_N * VS_DIM, fc);
            fclose(fc);
            (void)nread;
        }
        FILE *fb = fopen(env_bias, "rb");
        if (fb) {
            size_t nread = fread(base_bias, sizeof(uint16_t), (size_t)VS_N, fb);
            fclose(fb);
            (void)nread;
        }
    } else {
        double v[VS_DIM];
        for (int id = 0; id < VS_N; id++) {
            for (int i = 0; i < VS_DIM; i++) v[i] = base_vectors[(long)id * VS_DIM + i];
            base_bias[id] = vs_store_vector(METRIC, v, VS_DIM,
                                            base_codes + (long)id * VS_DIM);
        }
    }

#if VS_MODE == 0
    fprintf(stderr, "  building the index\n");
    build();
#else
    fprintf(stderr, "  exhaustive search over %d vectors, no index\n", VS_BRUTE_N);
#endif

    struct vs_index ix;
    vs_index_init(&ix, manager, VS_DIM, 1, (enum vs_layout)VS_LAYOUT);

    /* The slots the layout asks for.  In index order a vector is stored once; in
     * neighbour-major order each vertex carries its own copies of its neighbours. */
    long stored = (VS_MODE == 1) ? (long)VS_BRUTE_N : (long)VS_N;
    long slots_needed = (VS_LAYOUT == VS_LAYOUT_NEIGHBOUR)
        ? stored * ((VS_M + ix.banks - 1) / ix.banks)
        : (stored + ix.banks - 1) / ix.banks;
    if (!vs_index_fits(&ix, slots_needed)) {
        fprintf(stderr, "\nlayout_fits 0\n");
        fprintf(stderr, "this layout needs %ld slots, which is %ld rows, and the device "
                        "has %ld\n", slots_needed,
                (slots_needed + ix.slots_per_row - 1) / ix.slots_per_row,
                (long)1 << NUM_ROW_BIT_);
        fprintf(stderr, "the neighbour-major layout stores one copy of a vector per "
                        "vertex that has it as a neighbour, so it needs the degree "
                        "times the space\n");
        return 2;
    }
    fprintf(stderr, "layout_fits 1  slots %ld  rows %ld of %ld\n", slots_needed,
            (slots_needed + ix.slots_per_row - 1) / ix.slots_per_row,
            (long)1 << NUM_ROW_BIT_);

#if PIM_SIM
    SIM_START();
#endif

    /* Recall, both paths, against the exact nearest neighbours. */
    int cur_ef = VS_EF;
    const char *env_ef = getenv("AIM_EF_SEARCH");
    if (env_ef && atoi(env_ef) > 0) cur_ef = atoi(env_ef);

    int cur_k = VS_K;
    const char *env_k = getenv("AIM_K");
    if (env_k && atoi(env_k) > 0) cur_k = atoi(env_k);
    if (cur_k > VS_QUEUE) cur_k = VS_QUEUE;

    long agree = 0, hits_exact = 0, hits_pim = 0, total = 0;
    long distances_exact = 0, distances_pim = 0;
    long expansions = 0, batches = 0;
    for (int qi = 0; qi < VS_QUERIES; qi++) {
        const float *q = query_vectors + (long)qi * VS_DIM;

        /* The exact nearest neighbours, by brute force. */
        struct item truth_storage[VS_QUEUE];
        struct heap truth;
        heap_init(&truth, truth_storage, cur_k, 1);
        for (int id = 0; id < ((VS_MODE == 1) ? VS_BRUTE_N : VS_N); id++) {
            heap_push(&truth, distance_exact(q, id), id);
        }
        int truth_ids[VS_QUEUE];
        int n_truth = 0;
        while (truth.n > 0) truth_ids[n_truth++] = heap_pop(&truth).id;

        int out_exact[VS_QUEUE], out_pim[VS_QUEUE], n_exact = 0, n_pim = 0;

        struct probe pe = { q, NULL, 0.0, 0, 0, &ix, 0, 0, 0, 0, 0 };
#if VS_MODE == 1
        scan(&pe, VS_BRUTE_N, cur_k, out_exact, &n_exact);
#else
        search(&pe, cur_ef, cur_k, out_exact, &n_exact);
#endif
        distances_exact += pe.distances;

        uint16_t query_codes[VS_DIM];
        double scalar = 0.0;
        const char *env_qcodes = getenv("AIM_QUERY_CODES");
        if (env_qcodes) {
            FILE *fq = fopen(env_qcodes, "rb");
            if (fq) {
                fseek(fq, (long)qi * VS_DIM * sizeof(uint16_t), SEEK_SET);
                size_t nr = fread(query_codes, sizeof(uint16_t), VS_DIM, fq);
                fclose(fq);
                (void)nr;
            }
            if (METRIC == VS_EUCLIDEAN) {
                scalar = 0.0;
                for (int i = 0; i < VS_DIM; i++) {
                    double val = vs_value(query_codes[i]);
                    scalar += val * val;
                    query_codes[i] = vs_bf16(-2.0 * val);
                }
            }
        } else {
            double qd[VS_DIM];
            for (int i = 0; i < VS_DIM; i++) qd[i] = q[i];
            /* The difference mapping forms the differences in the unit, so it takes the
             * plain query; the expanded form takes the query the transform prepared. */
            if (VS_MAPPING == VS_MAP_DIFFERENCE) {
                vs_encode(qd, query_codes, VS_DIM);
            } else {
                scalar = vs_prepare_query(METRIC, qd, VS_DIM, query_codes);
            }
        }

        struct probe pp = { q, query_codes, scalar, 1, qi < VS_TRACE_QUERIES,
                            &ix, 0, 0, 0, 0, 0 };
#if VS_MODE == 1
        scan(&pp, VS_BRUTE_N, cur_k, out_pim, &n_pim);
#else
        search(&pp, cur_ef, cur_k, out_pim, &n_pim);
#endif
        distances_pim += pp.distances;
        expansions += pp.expansions;
        batches += pp.batches;

        for (int i = 0; i < n_truth; i++) {
            total++;
            if (in_list(out_exact, n_exact, truth_ids[i])) hits_exact++;
            if (in_list(out_pim, n_pim, truth_ids[i])) hits_pim++;
        }
        for (int i = 0; i < n_pim; i++) {
            if (in_list(out_exact, n_exact, out_pim[i])) agree++;
        }
    }

#if PIM_SIM
    SIM_STOP();
#endif

    fprintf(stderr, "\n== %s, %s, %s mapping, %s layout\n",
            VS_MODE == 1 ? "exhaustive search" : "index search",
            METRIC == VS_EUCLIDEAN ? "Euclidean" :
            METRIC == VS_COSINE ? "cosine" : "inner product",
            VS_MAPPING == VS_MAP_DIFFERENCE ? "squared-difference" : "expanded-dot",
            VS_LAYOUT == VS_LAYOUT_NEIGHBOUR ? "neighbour-major" : "index-order");
#if VS_MODE == 1
    fprintf(stderr, "vectors %d  dimension %d  returned %d  queries %d  traced %d\n",
            VS_BRUTE_N, VS_DIM, VS_K, VS_QUERIES, VS_TRACE_QUERIES);
#else
    fprintf(stderr, "vertices %d  dimension %d  neighbours %d  search width %d  "
                    "queue %d  returned %d  queries %d  traced %d\n",
            VS_N, VS_DIM, VS_M, VS_EF, VS_QUEUE, VS_K, VS_QUERIES, VS_TRACE_QUERIES);
#endif
    fprintf(stderr, "recall_exact %.4f\n", (double)hits_exact / (double)total);
    fprintf(stderr, "recall_pim %.4f\n", (double)hits_pim / (double)total);
    fprintf(stderr, "recall_difference %.4f\n",
            fabs((double)hits_exact - (double)hits_pim) / (double)total);
    fprintf(stderr, "same_results %.4f\n", (double)agree / (double)total);
    fprintf(stderr, "distances_exact_path %ld\n", distances_exact);
    fprintf(stderr, "distances_pim_path %ld\n", distances_pim);
    fprintf(stderr, "issued_COPY_BKGB %ld\n", ix.counts.copy_bkgb);
    fprintf(stderr, "issued_WR_BIAS %ld\n", ix.counts.wr_bias);
    fprintf(stderr, "issued_MAC_ABK %ld\n", ix.counts.mac_abk);
    fprintf(stderr, "issued_RD_MAC %ld\n", ix.counts.rd_mac);
    fprintf(stderr, "issued_AF_SBK %ld\n", ix.counts.af_sbk);
    fprintf(stderr, "issued_MAC_SBK %ld\n", ix.counts.mac_sbk);
    fprintf(stderr, "columns_per_vector %d  banks %d  slots_per_row %d\n",
            ix.cols_per_vector, ix.banks, ix.slots_per_row);
    /* What one vertex expansion costs.  An expansion wants the neighbours of one
     * vertex, and an all-bank batch computes one vector in every bank, so in index
     * order the batches an expansion needs is the number of distinct slots its
     * neighbours fall in -- and every batch computes banks vectors to use the few that
     * were wanted.  Reported rather than inferred, because it is the price of storing
     * each vector once instead of once per vertex that has it as a neighbour. */
    if (VS_MODE == 0 && expansions > 0) {
        fprintf(stderr, "expansions %ld  batches %ld  batches_per_expansion %.3f\n",
                expansions, batches, (double)batches / (double)expansions);
        fprintf(stderr, "lanes_computed_per_expansion %.1f  neighbours %d\n",
                (double)batches * (double)ix.banks / (double)expansions, VS_M);
    }

    fprintf(stdout, "HNSW_METRICS:{\"recall_exact\":%.6f,\"recall_pim\":%.6f,\"same_results\":%.6f,\"distances_exact\":%ld,\"distances_pim\":%ld,\"batches\":%ld,\"expansions\":%ld,\"total_hits_pim\":%ld,\"total_hits_exact\":%ld,\"total_queries\":%d,\"k\":%d,\"ef\":%d}\n",
            total > 0 ? (double)hits_exact / (double)total : 0.0,
            total > 0 ? (double)hits_pim / (double)total : 0.0,
            total > 0 ? (double)agree / (double)total : 0.0,
            distances_exact, distances_pim, batches, expansions,
            hits_pim, hits_exact, VS_QUERIES, cur_k, cur_ef);

#if !TRACE_MODE
    PIMremove(manager);
#endif
    return 0;
}
