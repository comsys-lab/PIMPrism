# HNSW Format Emulation Validation

## 1. Purpose

- With the accelerator-in-memory (AiM) compute unit model held fixed, this validation emulates Hierarchical Navigable Small World (HNSW) search for the `BF16` reference format and eight low-precision formats (`INT8`, `MXINT8`, `MXFP8-E4M3`, `MXFP8-E5M2`, `MXFP6-E2M3`, `MXFP6-E3M2`, `MXFP4-E2M1`, `NVFP4`), and measures the search accuracy (`Recall`) and the relative distance error per format.

## 2. Conditions

| Item | Condition |
|---|---|
| Compute unit model | 16-lane AiM multiply-accumulate unit with a 23 bit adder tree mantissa, two 24 bit accumulators, and round-to-nearest-even (RNE) |
| Workload | HNSW vector search over 10,000 scale-invariant feature transform (SIFT) descriptors (dimension 128, 100 queries, 1 or 10 returned neighbors, search width `efSearch` from 10 to 512) |
| Quantization target | Both the stored vectors and the queries are converted to the target format and converted back to `BF16` before entering the AiM compute unit. The squared-sum correction term of the Euclidean distance is computed from the converted values as well |
| Ground truth | The top neighbors under the exact Euclidean distance over all 10,000 vectors. The `Exact (Unquantized)` path, which searches the same graph with exact distances and no format conversion, is reported alongside |
| Accuracy metrics | `Recall@1` and `Recall@10`, that is the fraction of the top 1 or top 10 true neighbors that appear in the search result, averaged over 100 queries, together with the relative error of a single distance computation against the exact distance |

## 3. Results

### 3.1. Recall against the search width (`efSearch`)

<img src="results/fig_v2_hnsw_recall_curve_k10.png" width="680">

- A wider search width (`efSearch`) examines more candidates and therefore raises the search accuracy. The figure compares the `Exact (Unquantized)` path, which reaches a `Recall@10` of 1.00 as the search width grows, against the low-precision formats, whose accuracy stops rising beyond some width because of the quantization error.

#### `Recall@10` per format and search width (source: `results/v2_hnsw_recall_sweep.csv`)

| Format | 10 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Exact (Unquantized)` | 0.87 | 0.94 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 |
| `BF16` | 0.87 | 0.93 | 0.96 | 0.98 | 0.99 | 0.99 | 0.99 |
| `INT8` | 0.87 | 0.93 | 0.96 | 0.98 | 0.98 | 0.98 | 0.98 |
| `MXINT8` | 0.86 | 0.92 | 0.96 | 0.98 | 0.98 | 0.98 | 0.98 |
| `MXFP8-E4M3` | 0.81 | 0.86 | 0.88 | 0.88 | 0.89 | 0.88 | 0.88 |
| `MXFP8-E5M2` | 0.79 | 0.84 | 0.85 | 0.86 | 0.86 | 0.86 | 0.86 |
| `MXFP6-E2M3` | 0.83 | 0.88 | 0.91 | 0.91 | 0.92 | 0.92 | 0.92 |
| `MXFP6-E3M2` | 0.79 | 0.84 | 0.85 | 0.86 | 0.86 | 0.86 | 0.86 |
| `MXFP4-E2M1` | 0.66 | 0.68 | 0.69 | 0.70 | 0.70 | 0.70 | 0.70 |
| `NVFP4` | 0.78 | 0.80 | 0.83 | 0.83 | 0.83 | 0.83 | 0.83 |

<img src="results/fig_v2_hnsw_recall_curve_k1.png" width="680">

- The figure shows at which level the match rate of the single nearest true neighbor (`Recall@1`) saturates per format as the search width grows from 10 to 512.

#### `Recall@1` per format and search width (source: `results/v2_hnsw_recall_sweep.csv`)

| Format | 10 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Exact (Unquantized)` | 0.94 | 0.98 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 |
| `BF16` | 0.93 | 0.97 | 0.97 | 0.99 | 0.99 | 0.99 | 0.99 |
| `INT8` | 0.94 | 0.97 | 0.97 | 0.98 | 0.98 | 0.98 | 0.98 |
| `MXINT8` | 0.90 | 0.94 | 0.94 | 0.96 | 0.96 | 0.96 | 0.96 |
| `MXFP8-E4M3` | 0.79 | 0.77 | 0.78 | 0.79 | 0.79 | 0.79 | 0.79 |
| `MXFP8-E5M2` | 0.73 | 0.76 | 0.76 | 0.77 | 0.77 | 0.77 | 0.77 |
| `MXFP6-E2M3` | 0.82 | 0.82 | 0.84 | 0.85 | 0.85 | 0.85 | 0.85 |
| `MXFP6-E3M2` | 0.73 | 0.76 | 0.76 | 0.77 | 0.77 | 0.77 | 0.77 |
| `MXFP4-E2M1` | 0.57 | 0.57 | 0.57 | 0.57 | 0.57 | 0.57 | 0.57 |
| `NVFP4` | 0.71 | 0.68 | 0.68 | 0.68 | 0.68 | 0.68 | 0.68 |

### 3.2. Saturation point of the recall (source: `results/v2_hnsw_saturation.csv`)

| Format | Saturating `efSearch` | `Recall@1` at saturation | `Recall@10` at saturation |
|---|---:|---:|---:|
| `Exact (Unquantized)` | 128 | 1.00 | 1.00 |
| `BF16` | 128 | 0.99 | 0.99 |
| `MXINT8` | 128 | 0.96 | 0.98 |
| `INT8` | 128 | 0.98 | 0.98 |
| `MXFP6-E2M3` | 128 | 0.85 | 0.92 |
| `MXFP8-E4M3` | 128 | 0.79 | 0.89 |
| `MXFP8-E5M2` | 64 | 0.77 | 0.86 |
| `MXFP6-E3M2` | 64 | 0.77 | 0.86 |
| `NVFP4` | 128 | 0.68 | 0.83 |
| `MXFP4-E2M1` | 64 | 0.57 | 0.70 |

### 3.3. Relative error of a single distance computation

<img src="results/fig_v2_hnsw_dist_err_8bit.png" width="580">

- The figure shows the mean relative error of the Euclidean distance for the five formats at 8 bits and above.

#### Mean relative error at 8 bits and above (source: `results/v2_hnsw_dist_error.csv`, `100 x 10,000` pairs)

| Number format | Mean relative error (%) |
|---|---:|
| `BF16` | 0.10 |
| `INT8` | 0.17 |
| `MXINT8` | 0.27 |
| `MXFP8-E4M3` | 4.00 |
| `MXFP8-E5M2` | 5.04 |

<img src="results/fig_v2_hnsw_dist_err_sub8.png" width="580">

- The figure shows the mean relative error of the Euclidean distance for `BF16` and the four sub-8-bit formats.

#### Mean relative error for the sub-8-bit formats (source: `results/v2_hnsw_dist_error.csv`, `100 x 10,000` pairs)

| Number format | Mean relative error (%) |
|---|---:|
| `BF16` | 0.10 |
| `MXFP6-E2M3` | 1.92 |
| `MXFP6-E3M2` | 5.04 |
| `MXFP4-E2M1` | 10.87 |
| `NVFP4` | 3.32 |

## 4. Analysis

- **The distance error and the recall ordering agree.** The formats with the smaller mean relative distance error (`BF16`, `INT8`, `MXINT8`) reach the higher `Recall@10` and `Recall@1` at saturation, and the 4-bit formats with the larger error reach the lower accuracy.
- **The recall saturates in the search width.** The `Exact (Unquantized)` path reaches 1.00 in both `Recall@1` and `Recall@10` at a search width of 128, whereas the format conversion paths stop improving beyond a width of 64 or 128. The ranking is decided from the low-precision distances alone, with no separate high-precision re-ranking step, so an order inverted by the quantization error between near neighbors at similar distances is not corrected by a wider search. `Recall@1` drops as soon as the single nearest neighbor is inverted, which makes it more sensitive to a loss of format precision than `Recall@10`.
- **`MXFP8-E5M2` and `MXFP6-E3M2` produce identical numbers.** The two formats share a 2 bit mantissa and differ only in the exponent width. Under the OCP Microscaling Formats (MX) specification the block shared scale absorbs the exponent range, so on the SIFT data the two formats generate the same quantized codes and therefore the same distance error (`5.04%`) and the same recall (`0.77`, `0.86`).
- **Comparison of the 4-bit formats.** `NVFP4` reduces the block size from 32 to 16 and applies two-level scaling, which lowers the relative distance error from `10.87%` to `3.32%` and raises the saturating `Recall@10` from `0.70` to `0.83` against `MXFP4-E2M1`.
