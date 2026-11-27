"""Build RESULT_new.md data and figures from existing v3 runs.

Execution-time model:
- conversion region (PNM core compute + DRAM wait): gem5 measured value
- PIM region: command count x per-command issue time measured on the BF16 run
  (no conversion) + PIM execution time from GDDR6 timing parameters
"""
import csv
import importlib.util
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.plot_style import PALETTE_2, PALETTE_4, plot_grouped_bars  # noqa: E402

spec = importlib.util.spec_from_file_location("v3run", HERE / "run.py")
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)

RUNS = HERE / "runs"
RES = HERE / "results"
GRP_A = ["INT8", "MXINT8", "MXFP8-E4M3", "MXFP8-E5M2"]
GRP_B = ["MXFP6-E2M3", "MXFP6-E3M2", "MXFP4-E2M1", "NVFP4"]
CMD_KEYS = {"COPY_BKGB": "SbMovBkgbuf", "MAC_ABK": "AbMac", "RD_MAC": "RdReg"}


def cmd_counts(run_dir):
    txt = (run_dir / "stats.txt").read_text()
    return {k: int(re.search(rf"pim\.reqs::{v}\s+(\d+)", txt).group(1)) for k, v in CMD_KEYS.items()}


def main():
    p = v3.GDDR6
    theo_cmd = {"COPY_BKGB": 128 // 16, "MAC_ABK": 128 // 16, "RD_MAC": 1}
    n_cmd = sum(theo_cmd.values())

    base = v3.parse_gem5_run(RUNS / "bf16_base")
    issue_per_cmd = (base["pim_issue"]) / base["pim_cmds"]
    pim_dev_tck = 7 * p["nCCDS"] + 7 * p["nCCDL"] + p["nCL"] + p["nBL"]
    theo_pim = round(n_cmd * issue_per_cmd + pim_dev_tck * v3.DRAM_TO_CPU)

    rows = []
    for f in v3.FORMATS:
        d = RUNS / f["tag"]
        m = v3.parse_gem5_run(d)
        cc = cmd_counts(d)
        conv = m["conv_comp"] + m["dram_wait"]
        sim_pim = m["pim_issue"] + m["pim_dev"]
        theo_total = conv + theo_pim
        rows.append({
            "format": f["name"],
            "bits_pass": m["bits_pass"],
            "conv_region_cycles": conv,
            "theo_pim_cycles": theo_pim,
            "sim_pim_cycles": sim_pim,
            "pim_error_pct": round(abs(sim_pim - theo_pim) / theo_pim * 100, 2),
            "theo_total_cycles": theo_total,
            "sim_total_cycles": m["w_total"],
            "total_error_pct": round(abs(m["w_total"] - theo_total) / theo_total * 100, 2),
            **{f"theo_{k}": v for k, v in theo_cmd.items()},
            **{f"sim_{k}": v for k, v in cc.items()},
        })

    with open(RES / "v3_new_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by = {r["format"]: r for r in rows}
    for suffix, cats in (("8bit", GRP_A), ("sub8", GRP_B)):
        data = {}
        for c in cats:
            data[(c, "Analytical Model")] = 1.0
            data[(c, "PIMPrism")] = by[c]["sim_total_cycles"] / by[c]["theo_total_cycles"]
        plot_grouped_bars(
            out_path=RES / f"fig_v3_new_norm_time_{suffix}.png",
            categories=cats, series_names=["Analytical Model", "PIMPrism"], data=data,
            ylabel="Normalized Execution Time", xlabel="Numeric Format",
            ylim=(0.0, 1.2), yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
            colors=PALETTE_2, figsize=(7.0, 4.5), ref_line=1.0,
            xticklabels=[c.replace("-", "\n") for c in cats],
        )

        data = {}
        for c in cats:
            for k in CMD_KEYS:
                data[(k, c)] = by[c][f"sim_{k}"] / by[c][f"theo_{k}"]
        plot_grouped_bars(
            out_path=RES / f"fig_v3_new_cmd_counts_{suffix}.png",
            categories=list(CMD_KEYS), series_names=cats, data=data,
            ylabel="Normalized Issue Count", xlabel="PIM Command",
            ylim=(0.0, 1.2), yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
            colors=PALETTE_4, figsize=(7.0, 4.5), ref_line=1.0, legend_ncol=2,
        )

    print(f"issue_per_cmd={issue_per_cmd:.2f} pim_dev_tck={pim_dev_tck} theo_pim={theo_pim}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
