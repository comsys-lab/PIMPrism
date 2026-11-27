# Quest Simulation Validation

## 1. Purpose

- This validation checks whether the `LPDDR5-AiM`, `HBM3-AiM`, and `GDDR6-AiM` models of PIMPrism report the execution time in cycles and the processing-in-memory (PIM) command issue counts that the analytical model computes for Quest, a query-aware sparse attention scheme.

## 2. Conditions

| Item | Condition |
|---|---|
| PIM standards | `LPDDR5-AiM` (`tCK` = 1.25 ns, 1 rank), `HBM3-AiM` (`tCK` = 0.625 ns, 2 pseudo channels (PC), one PC used), `GDDR6-AiM` (`tCK` = 0.5 ns, 1 rank) |
| Workload | Head width 128, 16 tokens per page, a context of 4,096 tokens (256 pages), a page budget of 16 (sparsity 93.75%), 8 key and value heads, and 4 decode steps for a total of 32 trials |
| Passes | Quest takes the per-dimension minimum and maximum over the 16 key vectors of each page, and scores the page from a representative center vector (the mean of the minimum and the maximum) and a half-range vector ((maximum - minimum) / 2). Each trial runs four passes: the center score, the half-range score, the key attention over the selected pages, and the value attention over the selected tokens |
| Reference | An analytical model that computes the cycles from the memory timing specification and the number of operation batches per pass |
| Execution time metric | Total simulation cycles including the all-bank refresh, with the mode transition latency excluded |

- The execution time follows from the total number of operation batches, the order of memory operations within a batch (data copy, multiply-accumulate, result read), the number of row reopens, and the number of periodic refreshes.
- Quest performs the same kind of all-bank multiply-accumulate operation both in the page scoring and in the attention computation.

## 3. Results

### 3.1. Execution time and issue counts of the main PIM commands

<img src="results/fig_v1_quest_norm_cycles.png" width="550">

- The figure shows the PIMPrism execution cycles of Quest on the three PIM standards, normalized to the analytical model.

#### Execution time per PIM device (source: `results/v1_quest_summary.csv`)

| PIM device | Analytical model (cycles) | PIMPrism (cycles) | Error (%) |
|---|---:|---:|---:|
| `LPDDR5-AiM` | 114,479 | 114,308 | 0.15 |
| `HBM3-AiM` | 140,141 | 140,049 | 0.07 |
| `GDDR6-AiM` | 119,810 | 119,576 | 0.20 |

<img src="results/fig_v1_quest_cmd_counts.png" width="600">

- The figure shows the PIMPrism issue counts of the three main PIM commands (`COPY_BKGB`, `MAC_ABK`, `RD_MAC`) on the three PIM standards, normalized to the analytical model.

#### Issue counts per PIM command (source: `results/v1_quest_summary.csv`)

| PIM command | Analytical model | `LPDDR5-AiM` | `HBM3-AiM` | `GDDR6-AiM` |
|---|---:|---:|---:|---:|
| `COPY_BKGB` | 1,280 | 1,280 | 1,280 | 1,280 |
| `MAC_ABK` | 16,384 | 16,384 | 16,384 | 16,384 |
| `RD_MAC` | 1,792 | 1,792 | 1,792 | 1,792 |

### 3.2. `MAC_ABK` count against dense attention (source: `results/v1_quest_dense_cmp.csv`, computed)

| Case | `MAC_ABK` count | Reduction against dense (%) |
|---|---:|---:|
| Dense attention (all 4,096 tokens) | 131,072 | 0.00 |
| Quest, including the page scoring | 16,384 | 87.50 |
| Quest, attention computation alone | 8,192 | 93.75 |

## 4. Analysis

- On all three PIM standards the issue counts of the main commands differ from the analytical model by 0.
- The execution time error stays within 0.20% on all three devices.
- In the key attention pass, the 16 pages are selected in descending order of the page score, so their memory addresses are not contiguous. The memory scheduler serves the operations of an already open row first, which lowers the number of row reopens on `HBM3-AiM` and `GDDR6-AiM`. The analytical model reflects that branch of the scheduler, which keeps all three devices in close agreement.
- At a page budget of 16 (sparsity 93.75%), the attention computation alone drops by 93.75%, while the two page scoring passes (`Page Centre`, `Page Radius`) add operations, so the total reduction is 87.50%.
