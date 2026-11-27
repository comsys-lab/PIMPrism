"""Build RESULT_new.md figures from existing Quest v2 CSVs (no re-run)."""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.plot_style import PALETTE_3, plot_grouped_bars  # noqa: E402

RES = HERE / "results"
LABEL = {"E4M3": "MXFP8-E4M3", "E5M2": "MXFP8-E5M2", "E2M3": "MXFP6-E2M3",
         "E3M2": "MXFP6-E3M2", "E2M1": "MXFP4-E2M1"}
rows = list(csv.DictReader(open(RES / "v2_quest_attn_error.csv")))
val = {(r["model"], r["format"], r["page_budget"]): float(r["rel_err_vs_fp32_quest_pct"]) for r in rows}
series = ["Page Budget 16", "Page Budget 32", "Page Budget 64"]
for model in ("L27", "L31"):
    for suffix, cats in (
        ("8bit", ["BF16", "INT8", "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2"]),
        ("sub8", ["BF16", "MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1", "NVFP4"]),
    ):
        data = {(c, s): val[(model, c, s.split()[-1])] for c in cats for s in series}
        plot_grouped_bars(
            out_path=RES / f"fig_v2_new_attn_err_{model}_{suffix}.png",
            categories=cats, series_names=series, data=data,
            ylabel="Attention Relative L2 Error (%)", xlabel="Numeric Format",
            ylim=(0.0, 8.0), yticks=[0, 2, 4, 6, 8], colors=PALETTE_3, figsize=(7.0, 4.5),
            xticklabels=[c.replace("-", "\n") for c in cats],
        )
