"""Model architecture specifications for LLM verification experiments."""

MODELS = {
    "Llama2-7B": {
        "hf_name": "Llama-2-7b",
        "cent_model_type": "Llama",
        "dim": 4096,
        "head_dim": 128,
        "n_heads": 32,
        "n_kv_heads": 32,
        "gqa_factor": 1,
        "ffn_dim": 11008,
        "n_layers": 32,
        "cent_fc_devices": 8,
    },
    "Llama-3.1-8B": {
        "hf_name": "Meta-Llama-3.1-8B",
        "cent_model_type": "Llama_GQA",
        "dim": 4096,
        "head_dim": 128,
        "n_heads": 32,
        "n_kv_heads": 8,
        "gqa_factor": 4,
        "ffn_dim": 14336,
        "n_layers": 32,
        "cent_fc_devices": 8,
        # GEMV matrix dimensions are identical to Llama 3 8B (differs only in max context / RoPE).
    },
}

TOKEN_COUNTS = (1024, 2048)

PIM_DEVICES = {
    "gddr6": {
        "label": "GDDR6-AiM",
        "units": 16,
        "channels": 16,
        "ranks": 1,
        "tck_ns": 0.5,
        "device_yaml": "ndp_pim_gddr6_aim.yaml",
        "trace_yaml": "gddr6_aim_e16.yaml",
    },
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
}
