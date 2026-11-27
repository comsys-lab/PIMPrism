"""Shared workload and device parameters for HNSW verification experiments."""

PIM_DEVICES = {
    "lpddr5": {
        "label": "LPDDR5-AiM",
        "units": 16,
        "channels": 16,
        "ranks": 1,
        "tck_ns": 1.25,
        "device_yaml": "ndp_pim_lpddr5_aim.yaml",
        "trace_yaml": "lpddr5_aim_e16.yaml",
    },
    "hbm3": {
        "label": "HBM3-AiM",
        "units": 32,
        "channels": 16,
        "ranks": 2,
        "tck_ns": 0.625,
        "device_yaml": "ndp_pim_hbm3_aim.yaml",
        "trace_yaml": "hbm3_aim_e16.yaml",
    },
    "gddr6": {
        "label": "GDDR6-AiM",
        "units": 16,
        "channels": 16,
        "ranks": 1,
        "tck_ns": 0.5,
        "device_yaml": "ndp_pim_gddr6_aim.yaml",
        "trace_yaml": "gddr6_aim_e16.yaml",
    },
}

HNSW_SIM_PARAMS = {
    "n_vectors": 100000,
    "dim": 128,
    "m_neighbors": 32,
    "ef_construction": 40,
    "ef_search": 16,
    "queue_cap": 256,
    "k_return": 10,
    "n_queries": 100,
    "n_trace_queries": 4,
    "banks": 16,
    "cols_per_vector": 8,
    "slots_per_row": 8,
    "brute_cmp_n": 1600,
}

HNSW_VARIANTS = [
    {"variant": "l0m0", "mode": "index", "layout": "index_order", "metric": "inner_product", "mapping": "expanded_dot"},
    {"variant": "l0m1", "mode": "index", "layout": "index_order", "metric": "cosine", "mapping": "expanded_dot"},
    {"variant": "l0m2", "mode": "index", "layout": "index_order", "metric": "euclidean", "mapping": "expanded_dot"},
    {"variant": "l1m0", "mode": "index", "layout": "neighbour_major", "metric": "inner_product", "mapping": "expanded_dot"},
    {"variant": "l1m1", "mode": "index", "layout": "neighbour_major", "metric": "cosine", "mapping": "expanded_dot"},
    {"variant": "l1m2", "mode": "index", "layout": "neighbour_major", "metric": "euclidean", "mapping": "expanded_dot"},
    {"variant": "bfull", "mode": "exhaustive", "layout": "index_order", "metric": "euclidean", "mapping": "expanded_dot", "n_vectors": 100000, "n_trace_queries": 1},
    {"variant": "bcmp0", "mode": "exhaustive", "layout": "index_order", "metric": "euclidean", "mapping": "expanded_dot", "n_vectors": 1600, "n_trace_queries": 1},
    {"variant": "bcmp1", "mode": "exhaustive", "layout": "index_order", "metric": "euclidean", "mapping": "squared_diff", "n_vectors": 1600, "n_trace_queries": 1},
]

EMULATION_PROFILES = ["BF16", "INT8", "MXINT8", "E4M3", "E5M2", "E2M3", "E3M2", "E2M1", "NVFP4"]
EMULATION_LABELS = {
    "BF16": "BF16",
    "INT8": "INT8",
    "MXINT8": "MXINT8",
    "E4M3": "MXFP8-E4M3",
    "E5M2": "MXFP8-E5M2",
    "E2M3": "MXFP6-E2M3",
    "E3M2": "MXFP6-E3M2",
    "E2M1": "MXFP4-E2M1",
    "NVFP4": "NVFP4",
}
EF_SEARCH_SWEEP = [10, 16, 32, 64, 128, 256, 512]
