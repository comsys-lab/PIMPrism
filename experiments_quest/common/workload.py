"""Shared workload and device parameters for Quest verification experiments."""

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

QUEST_SIM_PARAMS = {
    "head_dim": 128,
    "page_size": 16,
    "context_len": 4096,
    "n_pages": 256,
    "page_budget": 16,
    "n_kv_heads": 8,
    "n_decode_steps": 4,
    "banks": 16,
    "cols_per_row": 64,
}

# 4 passes per (decode step, head) trial
QUEST_PASSES = [
    {
        "pass": "centre",
        "label": "Page Centre",
        "batches_per_trial": 16,      # 256 pages / 16 banks
        "reduce_dim": 128,
        "copy_bkgb_per_trial": 8,     # query (128 / 16)
        "mac_abk_per_trial": 128,     # 16 batches * 8 cols
        "rd_mac_per_trial": 16,
    },
    {
        "pass": "radius",
        "label": "Page Radius",
        "batches_per_trial": 16,
        "reduce_dim": 128,
        "copy_bkgb_per_trial": 8,     # |query| (128 / 16)
        "mac_abk_per_trial": 128,
        "rd_mac_per_trial": 16,
    },
    {
        "pass": "key_attention",
        "label": "Key Attention",
        "batches_per_trial": 16,      # page budget 16 (1 page = 1 batch)
        "reduce_dim": 128,
        "copy_bkgb_per_trial": 8,     # reload query after |query|
        "mac_abk_per_trial": 128,
        "rd_mac_per_trial": 16,
    },
    {
        "pass": "value_attention",
        "label": "Value Attention",
        "batches_per_trial": 8,       # 128 head elements / 16 banks
        "reduce_dim": 256,            # 16 selected pages * 16 tokens/page
        "copy_bkgb_per_trial": 16,    # attention weights (256 / 16)
        "mac_abk_per_trial": 128,     # 8 batches * 16 cols
        "rd_mac_per_trial": 8,
    },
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
