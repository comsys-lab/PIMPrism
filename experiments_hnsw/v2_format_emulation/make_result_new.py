"""Build RESULT_new.md figures from existing HNSW v2 CSVs (no re-run)."""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.plot_style import PALETTE_2, plot_grouped_bars  # noqa: E402

RES = HERE / "results"
rows = {r["format"]: float(r["mean_rel_err_pct"]) for r in csv.DictReader(open(RES / "v2_hnsw_dist_error.csv"))}
for suffix, cats, top in (
    ("8bit", ["BF16", "INT8", "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2"], 6.0),
    ("sub8", ["BF16", "MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1", "NVFP4"], 12.0),
):
    plot_grouped_bars(
        out_path=RES / f"fig_v2_new_dist_err_{suffix}.png",
        categories=cats, series_names=["Mean Relative Error"],
        data={(c, "Mean Relative Error"): rows[c] for c in cats},
        ylabel="Distance Relative Error (%)", xlabel="Numeric Format",
        ylim=(0.0, top), yticks=[top * i / 6 for i in range(7)],
        colors=[PALETTE_2[1]], figsize=(7.0, 4.5),
        xticklabels=[c.replace("-", "\n") for c in cats],
    )
