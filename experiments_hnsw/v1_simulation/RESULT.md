# HNSW Simulation Validation

## 1. Purpose

- This validation checks whether the `LPDDR5-AiM`, `HBM3-AiM`, and `GDDR6-AiM` models of PIMPrism report the execution time in cycles and the processing-in-memory (PIM) command issue counts that the analytical model computes for Hierarchical Navigable Small World (HNSW) vector search.

## 2. Conditions

| Item | Condition |
|---|---|
| PIM standards | `LPDDR5-AiM` (`tCK` = 1.25 ns, 1 rank), `HBM3-AiM` (`tCK` = 0.625 ns, 2 pseudo channels (PC), one PC used), `GDDR6-AiM` (`tCK` = 0.5 ns, 1 rank) |
| Search scheme | HNSW graph search, which follows only the neighbors linked to the current candidate and narrows down to the nearest vectors (4 query traces over 100,000 vectors) |
| Vector search parameters | 100,000 scale-invariant feature transform (SIFT) descriptors, dimension 128, 32 neighbors per vertex, construction search width 40, query search width 16, and 10 returned neighbors |
| Distance measures and layout | Three distance measures (`inner product`, `cosine`, `Euclidean`) with the vectors stored once each in ID order |
| Reference | An analytical model that computes the cycles from the memory timing specification, the number of operation batches, and the number of row transitions |
| Execution time metric | Total simulation cycles including the all-bank refresh, with the mode transition latency excluded |

- Three factors determine the execution time.
  1. **Number of operation batches**: the chosen distance measure changes the path taken through the graph, which changes the number of candidates computed.
  2. **Order of memory operations within a batch**: for each batch of vectors, the commands run in the order of input copy, correction write for the Euclidean distance, multiply-accumulate, and result read.
  3. **Row reopens caused by switching storage slots**: with the ID order layout, the neighbors of a vertex are scattered across memory, so moving to a neighbor opens another row.

## 3. Results

### 3.1. Execution time

<img src="results/fig_v1_hnsw_norm_cycles_lpddr5.png" width="580">

- The figure shows the PIMPrism cycles of HNSW vector search on `LPDDR5-AiM`, normalized to the analytical model. The entries on the x axis are the following.
  - `IP`: inner product distance
  - `Cosine`: cosine similarity
  - `Euclid.`: Euclidean distance

<img src="results/fig_v1_hnsw_norm_cycles_hbm3.png" width="580">

- The figure shows the PIMPrism cycles of HNSW vector search on `HBM3-AiM`, normalized to the analytical model.

<img src="results/fig_v1_hnsw_norm_cycles_gddr6.png" width="580">

- The figure shows the PIMPrism cycles of HNSW vector search on `GDDR6-AiM`, normalized to the analytical model.

#### Execution time per PIM standard (source: `results/v1_hnsw_summary.csv`)

| PIM standard | Distance measure | Analytical model (computed, cycles) | PIMPrism (measured, cycles) | Error (%) |
|---|---|---:|---:|---:|
| `LPDDR5-AiM` | `IP` | 166,463 | 165,551 | 0.55 |
| `LPDDR5-AiM` | `Cosine` | 164,831 | 164,401 | 0.26 |
| `LPDDR5-AiM` | `Euclid.` | 165,455 | 165,162 | 0.18 |
| `HBM3-AiM` | `IP` | 182,518 | 181,969 | 0.30 |
| `HBM3-AiM` | `Cosine` | 180,553 | 180,006 | 0.30 |
| `HBM3-AiM` | `Euclid.` | 181,651 | 180,804 | 0.47 |
| `GDDR6-AiM` | `IP` | 179,454 | 178,612 | 0.47 |
| `GDDR6-AiM` | `Cosine` | 178,482 | 177,248 | 0.69 |
| `GDDR6-AiM` | `Euclid.` | 178,576 | 177,538 | 0.58 |

### 3.2. Issue counts of the main PIM commands

<img src="results/fig_v1_hnsw_cmd_counts_expanded.png" width="580">

- The figure shows the issue counts of the main PIM commands for the Euclidean distance search computed through the expanded dot product (`Euclid.`), normalized to the analytical model.

#### Issue counts per PIM command for the expanded-dot Euclidean search (source: `results/v1_hnsw_summary.csv`)

| PIM command | Analytical model | `LPDDR5-AiM` | `HBM3-AiM` | `GDDR6-AiM` |
|---|---:|---:|---:|---:|
| `COPY_BKGB` | 32 | 32 | 32 | 32 |
| `WR_BIAS` | 2,134 | 2,134 | 2,134 | 2,134 |
| `MAC_ABK` | 17,072 | 17,072 | 17,072 | 17,072 |
| `RD_MAC` | 2,134 | 2,134 | 2,134 | 2,134 |

### 3.3. Cycles against the request spacing (source: `results/v1_hnsw_gap_sweep.csv`, measured)

| PIM standard | Distance measure | Gap 0 | Gap 1 | Gap 2 | Gap 4 | Gap 8 |
|---|---|---:|---:|---:|---:|---:|
| `LPDDR5-AiM` | Euclidean (`Euclid.`) | 165,162 | 165,162 | 165,162 | 165,162 | 192,343 |
| `HBM3-AiM` | Euclidean (`Euclid.`) | 180,804 | 182,222 | 183,322 | 186,285 | 207,454 |
| `GDDR6-AiM` | Euclidean (`Euclid.`) | 177,538 | 178,910 | 180,492 | 184,348 | 209,056 |

## 4. Analysis

- Across all nine combinations, the issue counts of every command differ from the analytical model by 0.
- The execution time error ranges **0.18% to 0.69%** across the nine combinations: 0.18% to 0.55% on `LPDDR5-AiM`, 0.30% to 0.47% on `HBM3-AiM`, and 0.47% to 0.69% on `GDDR6-AiM`.
- With the ID order layout, the search walks scattered neighbors, so rows are reopened often. The memory scheduler serves the operations of an already open row first, which lowers the number of row reopens on `HBM3-AiM` and `GDDR6-AiM`, while `LPDDR5-AiM` opens rows in arrival order. The analytical model reflects that branch of the scheduler, which keeps all three standards within 0.69%.
