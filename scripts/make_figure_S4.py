"""Reproduce Supplementary Figure S4 from the bundled left-hemisphere tables."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EMPIRICAL = "figure_7/regional_color_scale.csv"
SIMULATIONS = "figure_4/lh_simulations.csv"
COUNTS = (1, 3, 5)
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none",
}


def load_data(folder=DATA):
    """Align both inputs by the original 180 ROI indices, without the 4D cutoff."""
    folder = Path(folder)
    meta = json.loads((folder / "figure_4/provenance.json").read_text(encoding="utf-8"))
    spec = meta["lh_simulations"]
    if (spec["tau_ms"], spec["realizations"], spec["windows_per_realization"]) != (120, 5, 1):
        raise ValueError("Expected five single-window simulations per ROI at 120 ms")

    def read_table(name):
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"][name]:
            raise ValueError(f"Input checksum mismatch for {name}")
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if [int(row["ROI_zero_based"]) for row in rows] != list(range(180)):
            raise ValueError(f"Expected 180 ordered, unique ROI indices in {name}")
        return rows

    regions = read_table(EMPIRICAL)
    simulations = read_table(SIMULATIONS)
    empirical = np.array([float(row["mean_fALFF_40"]) for row in regions])
    # Color encodes the gain used in each simulation, not an inverted estimate.
    gain = np.array([float(row["actual_gain"]) for row in simulations])
    draws = np.array([[float(row[f"realization_{r}"]) for row in simulations]
                      for r in range(1, 6)])
    for values in (empirical, gain, draws):
        if not np.all((values > 0) & (values < 1)):
            raise ValueError("Expected finite gains and fALFF values between zero and one")

    # The sets are nested. Preserve the original realization order for every ROI.
    means = np.array([draws[:n].mean(axis=0) for n in COUNTS])
    metrics = []
    for n, simulated in zip(COUNTS, means):
        error = simulated - empirical
        metrics.append(dict(
            realizations=n, ROIs=empirical.size,
            Pearson_r=float(np.corrcoef(empirical, simulated)[0, 1]),
            MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt(np.mean(error**2))),
        ))
    return dict(empirical=empirical, gain=gain, means=means, metrics=metrics,
                sha256={name: meta["sha256"][name] for name in (EMPIRICAL, SIMULATIONS)})


def draw(data):
    """Use the same axis limits, equality line and gain scale in all three panels."""
    empirical, gain, means = data["empirical"], data["gain"], data["means"]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.865, bottom=.20, top=.87, wspace=.22)
    lo = math.floor((min(means.min(), empirical.min()) - .015) * 20) / 20
    hi = math.ceil((max(means.max(), empirical.max()) + .015) * 20) / 20
    norm = Normalize(gain.min(), gain.max())
    for letter, ax, simulated, stats in zip("ABC", axes, means, data["metrics"]):
        ax.plot([lo, hi], [lo, hi], "--", color="#888888", lw=1)
        ax.scatter(simulated, empirical, c=gain, cmap="viridis", norm=norm,
                   s=15, alpha=.82, edgecolors="none")
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="Simulated fALFF")
        n = stats["realizations"]
        ax.set_title("1 realization" if n == 1 else f"Mean of {n} realizations", pad=10)
        ax.text(-.17, 1.12, letter, transform=ax.transAxes, fontsize=14,
                fontweight="bold", va="top")
        ax.text(.045, .96, f"r = {stats['Pearson_r']:.3f}\nMAE = {stats['MAE']:.3f}",
                transform=ax.transAxes, va="top", fontsize=9)
    axes[0].set_ylabel("Empirical group-mean fALFF")
    cax = fig.add_axes([.90, .265, .018, .53])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), cax=cax)
    bar.set_label("Assigned gain $G$", fontsize=9, labelpad=6)
    bar.ax.tick_params(labelsize=8)
    return fig


def generate(output, formats):
    data = load_data()
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig = draw(data)
        try:
            for ext in formats:
                fig.savefig(output / f"figure_S4.{ext}", dpi=400, facecolor="white")
        finally:
            plt.close(fig)

    with (output / "source_data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["ROI_zero_based", "empirical_group_mean_fALFF", "actual_gain",
                         *[f"simulated_mean_{n}" for n in COUNTS]])
        for i, values in enumerate(zip(data["empirical"], data["gain"], *data["means"])):
            writer.writerow([i, *values])
    report = dict(
        tau_ms=120, simulation_count=900, ROIs_per_panel=180,
        realization_sets=[list(range(1, n + 1)) for n in COUNTS],
        statistics=data["metrics"], sources_sha256=data["sha256"],
        versions=dict(numpy=np.__version__, matplotlib=matplotlib.__version__),
    )
    (output / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved Figure S4, plotted values and verification results in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/figure_S4")
    parser.add_argument("--formats", default="png,svg,pdf", help="Comma-separated png,svg,pdf")
    args = parser.parse_args()
    formats = [s.strip().lower() for s in args.formats.split(",")]
    if not set(formats) <= {"png", "svg", "pdf"}:
        parser.error("Expected a comma-separated selection of png,svg,pdf")
    generate(args.output_dir, formats)


if __name__ == "__main__":
    main()
