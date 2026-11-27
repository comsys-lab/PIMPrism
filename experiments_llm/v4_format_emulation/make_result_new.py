"""Build RESULT_new.md figures from existing v4 result CSVs (no re-run)."""
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.plot_style import PALETTE_2, plot_grouped_bars  # noqa: E402

RES = HERE / "results"
GRP_A = ["BF16", "INT8", "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2"]
GRP_B = ["BF16", "MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1", "NVFP4"]
SERIES = ["BF16 Converted", "PIM MAC"]


def load(name):
    with open(RES / name) as fh:
        return {r["format"]: r for r in csv.DictReader(fh)}


def main():
    gemv = load("v4_gemv_summary.csv")
    ppl = load("v4_perplexity.csv")
    base = float(next(iter(ppl.values()))["baseline_bf16_ppl"])

    for suffix, cats, ylim, yt in (
        ("8bit", GRP_A, (0.0, 6.0), [0, 1, 2, 3, 4, 5, 6]),
        ("sub8", GRP_B, (0.0, 18.0), [0, 3, 6, 9, 12, 15, 18]),
    ):
        d = {}
        for c in cats:
            d[(c, SERIES[0])] = float(gemv[c]["bf16_converted_mean_pct"])
            d[(c, SERIES[1])] = float(gemv[c]["pim_mac_mean_pct"])
        plot_grouped_bars(
            out_path=RES / f"fig_v4_new_gemv_err_{suffix}.png",
            categories=cats, series_names=SERIES, data=d,
            ylabel="Relative L2 Error (%)", xlabel="Numeric Format",
            ylim=ylim, yticks=yt, colors=PALETTE_2, figsize=(7.0, 4.5),
            xticklabels=[c.replace("-", "\n") for c in cats],
        )

    for suffix, cats, ylim, yt in (
        ("8bit", GRP_A, (0.0, 8.0), [0, 2, 4, 6, 8]),
        ("sub8", GRP_B, (0.0, 10.0), [0, 2, 4, 6, 8, 10]),
    ):
        d = {}
        for c in cats:
            d[(c, SERIES[0])] = float(ppl[c]["bf16_converted_ppl"])
            d[(c, SERIES[1])] = float(ppl[c]["pim_mac_ppl"])
        plot_grouped_bars(
            out_path=RES / f"fig_v4_new_ppl_{suffix}.png",
            categories=cats, series_names=SERIES, data=d,
            ylabel="Perplexity", xlabel="Numeric Format",
            ylim=ylim, yticks=yt, colors=PALETTE_2, figsize=(7.0, 4.5),
            ref_line=base, xticklabels=[c.replace("-", "\n") for c in cats],
        )


if __name__ == "__main__":
    main()
