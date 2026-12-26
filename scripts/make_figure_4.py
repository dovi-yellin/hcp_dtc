"""Reproduce Figure 4A–D from bundled regional and simulation summaries."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
COLORS = {20: "#0072B2", 60: "#009E73", 120: "#D55E00", 200: "#CC79A7"}
CUTOFF = 0.35


def load_data(folder=DATA):
    """Verify the six source tables and align the regional and simulated values."""
    folder = Path(folder)
    meta = json.loads((folder / "figure_4/provenance.json").read_text(encoding="utf-8"))

    def table(name):
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"][name]:
            raise ValueError(f"Input checksum mismatch for {name}")
        return np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")

    bilateral = table("figure_7/regional_means.csv")
    left = table("figure_7/regional_color_scale.csv")
    simulations = table("figure_4/lh_simulations.csv")
    np.testing.assert_array_equal(bilateral["ROI_zero_based"], np.arange(360))
    for source in (left, simulations):
        np.testing.assert_array_equal(source["ROI_zero_based"], np.arange(180))
    empirical = bilateral["mean_fALFF_40"]
    # The LH color table retains the precision used for calibration.
    lh = left["mean_fALFF_40"]
    np.testing.assert_allclose(empirical[:180], lh, rtol=0, atol=3e-10)
    draws = np.array([simulations[f"realization_{i}"] for i in range(1, 6)])

    # Files are ordered by time constant, realization, then decreasing G'.
    singles = table("figure_4/single_windows.csv")
    network = table("figure_4/network_means.csv")
    s3 = table("figure_S3/tau120_network_means.csv")
    dot_margins = singles["Gprime_actual"][:60]
    margins = s3["Gprime_actual"][:15]
    dots, means = {}, {}
    for tau in COLORS:
        rows = singles[singles["tau_ms"] == tau]
        np.testing.assert_array_equal(rows["realization_index"], np.repeat(np.arange(3), 60))
        np.testing.assert_array_equal(rows["Gprime_actual"], np.tile(dot_margins, 3))
        dots[tau] = rows["fALFF"].reshape(3, 60)

        rows = s3 if tau == 120 else network[network["tau_ms"] == tau]
        np.testing.assert_array_equal(rows["realization_index"], np.repeat(np.arange(14), 15))
        np.testing.assert_array_equal(rows["Gprime_actual"], np.tile(margins, 14))
        means[tau] = rows["mean_fALFF_over_4_windows"].reshape(14, 15).mean(axis=0)

    return dict(empirical=empirical, lh=lh, gain=simulations["actual_gain"],
                simulated=draws.mean(axis=0), keep=lh >= CUTOFF, dots=dots,
                dot_margins=dot_margins, margins=margins, means=means,
                sha256=meta["sha256"])


def log_fit(margins, means):
    """Fit log10(fALFF) to log10(G') with equal weight per gain setting."""
    x, y = np.log10(margins), np.log10(means)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    r2 = 1 - np.sum(residual**2) / np.sum((y - y.mean())**2)
    return dict(A=float(10**intercept), alpha=float(-slope), log_R2=float(r2),
                log_quadratic_coefficients=np.polyfit(x, y, 2).tolist())


def summarize(data):
    ranked = np.sort(data["empirical"].reshape(2, 180), axis=1)[:, ::-1]
    rank = np.arange(1, 181)
    slope, intercept = np.polyfit(np.tile(rank, 2), ranked.ravel(), 1)

    # The displayed lines use 15 stationary ensemble means. The finite-range
    # statistic is a separate calculation on means of the individual dots.
    m = data["dot_margins"]
    within = (m >= 0.006) & (m <= 0.07)
    full, finite = {}, {}
    for tau in COLORS:
        full[tau] = log_fit(data["margins"], data["means"][tau])
        finite[tau] = log_fit(m[within], data["dots"][tau].mean(axis=0)[within])

    keep = data["keep"]
    emp, sim = data["lh"][keep], data["simulated"][keep]
    return dict(
        A=dict(slope=float(slope), intercept=float(intercept), points=ranked.size),
        B=dict(dots=data["dots"][20].size, empirical_range=[
            float(data["empirical"].min()), float(data["empirical"].max())]),
        C=dict(dots_per_tau={t: v.size for t, v in data["dots"].items()},
               full_grid_fits=full, finite_range_fits=finite,
               finite_range_gain_count=int(within.sum())),
        D=dict(ROIs=int(keep.sum()), excluded_ROI_indices=np.flatnonzero(~keep).tolist(),
               empirical_cutoff_inclusive=CUTOFF, realizations=5,
               Pearson_r=float(np.corrcoef(sim, emp)[0, 1]),
               MAE=float(np.abs(sim - emp).mean()),
               RMSE=float(np.sqrt(np.mean((sim - emp)**2)))),
        sources_sha256=data["sha256"],
        versions=dict(numpy=np.__version__, matplotlib=matplotlib.__version__),
    )


def plot_ranks(ax, data, fit):
    rank = np.arange(1, 181)
    for values, name, color in zip(data["empirical"].reshape(2, 180),
                                   ("LH", "RH"), ("#1b9e77", "#7570b3")):
        ax.plot(rank, np.sort(values)[::-1], ".", ms=4, color=color, label=name)
    ax.plot(rank, fit["slope"] * rank + fit["intercept"], "--",
            color="#333333", lw=1.3, label="Linear fit")
    ax.set(xlim=(0, 185), ylim=(.31, .62), xlabel="ROI rank within hemisphere",
           ylabel="Group-mean fALFF", xticks=[0, 60, 120, 180],
           yticks=[.35, .40, .45, .50, .55, .60])
    ax.legend(frameon=False, fontsize=10.5, loc="upper right")


def plot_simulations(b, c, data, stats):
    x = np.tile(data["dot_margins"], 3)
    xlabel = "Distance to instability, $G' = 1-G$"
    b.axhspan(*stats["B"]["empirical_range"], color="#edf0f2", zorder=0)
    b.plot(data["margins"], data["means"][20], color=COLORS[20], lw=1.4, alpha=.30, zorder=1)
    b.scatter(x, data["dots"][20].ravel(), s=3.4**2, color=COLORS[20],
              alpha=.72, edgecolors="none", zorder=2, label="τ = 20 ms")
    b.set(xlim=(0, .11), ylim=(.25, .81), xlabel=xlabel, ylabel="Simulated fALFF",
          xticks=[0, .025, .05, .075, .10], yticks=[.3, .4, .5, .6, .7, .8])
    b.legend(frameon=False, fontsize=10.5, loc="upper right")

    dense = np.linspace(np.log10(.003), np.log10(.3), 350)
    handles = []
    for tau, color in COLORS.items():
        fit = stats["C"]["full_grid_fits"][tau]
        c.plot(10**dense, 10**np.polyval(fit["log_quadratic_coefficients"], dense),
               color=color, lw=3.5, alpha=.25, zorder=1)
        c.plot(10**dense, fit["A"] * (10**dense)**(-fit["alpha"]), "--",
               color=color, lw=1.1, alpha=.80, zorder=2)
        c.scatter(x, data["dots"][tau].ravel(), s=3.4**2, color=color,
                  alpha=.68, edgecolors="none", zorder=3)
        handles.append(Line2D([], [], color=color, ls="--", marker="o", ms=4,
                              lw=1.1, label=f"τ = {tau} ms"))
    c.set(xscale="log", yscale="log", xlim=(.003, .3), ylim=(.24, .90),
          xlabel=xlabel, ylabel="Simulated fALFF")
    for axis, ticks in [(c.xaxis, [.003, .01, .03, .1, .3]), (c.yaxis, [.3, .4, .5, .6, .8])]:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FixedFormatter([f"{v:g}" for v in ticks]))
        axis.set_minor_locator(NullLocator())
    c.legend(handles=handles, frameon=False, fontsize=10.5, loc="upper right", labelspacing=.35)


def plot_calibration(fig, ax, data, metrics):
    keep = data["keep"]
    sim, emp = data["simulated"][keep], data["lh"][keep]
    lo = np.floor((min(sim.min(), emp.min()) - .008) * 20) / 20
    hi = np.ceil((max(sim.max(), emp.max()) + .008) * 20) / 20
    ax.plot([lo, hi], [lo, hi], "--", color="#888888", lw=1)
    # The color scale spans the assigned gains for all 180 regions.
    norm = Normalize(data["gain"].min(), data["gain"].max())
    ax.scatter(sim, emp, c=data["gain"][keep], cmap="viridis", norm=norm,
               s=19, alpha=.85, edgecolors="none")
    ticks = np.arange(lo, hi + .001, .1)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", anchor="N",
           xlabel="Simulated fALFF", ylabel="Empirical group-mean fALFF",
           xticks=ticks, yticks=ticks)
    label = (f"{metrics['ROIs']} LH ROIs\nMean of 5 realizations\n"
             f"r = {metrics['Pearson_r']:.3f}\nMAE = {metrics['MAE']:.3f}")
    ax.text(.04, .96, label, transform=ax.transAxes, va="top", fontsize=10.5)
    fig.canvas.draw()
    box = ax.get_position()
    cax = fig.add_axes([box.x1 + .014, box.y0, .014, box.height])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), cax=cax)
    bar.set_label("Assigned gain $G$", fontsize=12)
    bar.ax.tick_params(labelsize=11)


def draw(data, stats):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.6), gridspec_kw=dict(
        left=.09, right=.90, bottom=.10, top=.95, wspace=.37, hspace=.38))
    a, b, c, d = axes.ravel()
    for ax, letter in zip(axes.flat, "ABCD"):
        ax.text(-.19, 1.045, letter, transform=ax.transAxes, fontsize=17,
                weight="bold", va="bottom")
    plot_ranks(a, data, stats["A"])
    plot_simulations(b, c, data, stats)
    plot_calibration(fig, d, data, stats["D"])
    return fig


STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8,
    "svg.fonttype": "none", "pdf.fonttype": 42,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/figure_4")
    parser.add_argument("--formats", default="png,svg,pdf", help="Comma-separated png,svg,pdf")
    args = parser.parse_args()
    formats = [s.strip().lower() for s in args.formats.split(",")]
    if not set(formats) <= {"png", "svg", "pdf"}:
        parser.error("Expected a comma-separated selection of png,svg,pdf")

    data = load_data()
    stats = summarize(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig = draw(data, stats)
        try:
            for ext in formats:
                path = args.output_dir / f"figure_4_AD.{ext}"
                fig.savefig(path, dpi=320, facecolor="white")
        finally:
            plt.close(fig)
    record = args.output_dir / "verification.json"
    record.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved Figure 4A–D and verification results in {args.output_dir}")


if __name__ == "__main__":
    main()
