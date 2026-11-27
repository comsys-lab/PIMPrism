"""Decoder layer GEMV matrix shapes for Llama2-7B and Llama-3.1-8B."""

from common.models import MODELS

ROW_ELEMS = 1024  # 2 KB row / 2 B (BF16)


def pad_to_row_elems(in_dim: int) -> int:
    """Round input dimension up to a multiple of ROW_ELEMS (1,024) for PIMgemv."""
    if in_dim <= ROW_ELEMS:
        return in_dim
    return ((in_dim + ROW_ELEMS - 1) // ROW_ELEMS) * ROW_ELEMS


def get_decoder_gemvs(model_name: str, seq_tokens: int, include_attention: bool = True) -> list[dict]:
    """Return decoder layer GEMV operators for one batch-1 decode step.

    Matrix shape is written as (out_dim, in_dim).
    """
    m = MODELS[model_name]
    dim = m["dim"]
    hd = m["head_dim"]
    nh = m["n_heads"]
    nkvh = m["n_kv_heads"]
    ffn = m["ffn_dim"]

    gemvs = [
        {
            "op": "q_proj",
            "label": "query projection",
            "out_dim": dim,
            "in_dim_logical": dim,
            "in_dim": dim,
            "b": 1,
            "in_h": 1,
            "w_h": 1,
            "layer_mult": 1,
        },
        {
            "op": "k_proj",
            "label": "key projection",
            "out_dim": nkvh * hd,
            "in_dim_logical": dim,
            "in_dim": dim,
            "b": 1,
            "in_h": 1,
            "w_h": 1,
            "layer_mult": 1,
        },
        {
            "op": "v_proj",
            "label": "value projection",
            "out_dim": nkvh * hd,
            "in_dim_logical": dim,
            "in_dim": dim,
            "b": 1,
            "in_h": 1,
            "w_h": 1,
            "layer_mult": 1,
        },
        {
            "op": "o_proj",
            "label": "output projection",
            "out_dim": dim,
            "in_dim_logical": dim,
            "in_dim": dim,
            "b": 1,
            "in_h": 1,
            "w_h": 1,
            "layer_mult": 1,
        },
        {
            "op": "gate_proj",
            "label": "FFN gate projection",
            "out_dim": ffn,
            "in_dim_logical": dim,
            "in_dim": dim,
            "b": 1,
            "in_h": 1,
            "w_h": 1,
            "layer_mult": 1,
        },
        {
            "op": "up_proj",
            "label": "FFN up projection",
            "out_dim": ffn,
            "in_dim_logical": dim,
            "in_dim": dim,
            "b": 1,
            "in_h": 1,
            "w_h": 1,
            "layer_mult": 1,
        },
        {
            "op": "down_proj",
            "label": "FFN down projection",
            "out_dim": dim,
            "in_dim_logical": ffn,
            "in_dim": pad_to_row_elems(ffn),
            "b": 1,
            "in_h": 1,
            "w_h": 1,
            "layer_mult": 1,
        },
    ]

    if include_attention:
        gemvs.extend([
            {
                "op": "attn_score",
                "label": "attention score",
                "out_dim": seq_tokens,
                "in_dim_logical": hd,
                "in_dim": hd,
                "b": 1,
                "in_h": nh,
                "w_h": nkvh,
                "layer_mult": 1,
            },
            {
                "op": "attn_output",
                "label": "attention output",
                "out_dim": hd,
                "in_dim_logical": seq_tokens,
                "in_dim": seq_tokens,
                "b": 1,
                "in_h": nh,
                "w_h": nkvh,
                "layer_mult": 1,
            },
        ])

    return gemvs
