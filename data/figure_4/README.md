# Figure 4A–D source data

Run the following from the repository root with Python 3.12.

```bash
python -m pip install -r requirements-figure-4.txt
python scripts/make_figure_4.py
```

The [script](../../scripts/make_figure_4.py) checks all six CSV files against
[`provenance.json`](provenance.json), recomputes the fits and the statistics
for the displayed regions, then writes PNG, SVG, PDF and `verification.json`
to `figures/figure_4/`. See the [plot and caption](../../docs/figure_4_caption.md).
The summaries support redrawing the figure without HCP recordings or new
simulations. They contain no participant-level measurements.

## Inputs

| Table | Panels | Observations |
| --- | --- | --- |
| [Regional means](../figure_7/regional_means.csv) | A, B | 360 group means of fALFF across 40 participants, left hemisphere first |
| [Single windows](single_windows.csv) | B, C | 720 simulations at four time constants, 60 gains and three realizations per gain |
| [Network means](network_means.csv) | B, C | 630 four-window means at 20, 60 and 200 ms, 14 realizations and 15 gains per time constant |
| [120 ms network means](../figure_S3/tau120_network_means.csv) | C | The same 14 × 15 design at 120 ms |
| [Regional color scale](../figure_7/regional_color_scale.csv) | D | Left-hemisphere fALFF means at the precision used for calibration |
| [Left-hemisphere simulations](lh_simulations.csv) | D | Rank-assigned gain and five simulated fALFF values per region for all 180 regions |

`ROI_zero_based` follows the cortical parcel order, with left-hemisphere
indices 0–179. The two regional tables agree within 3 × 10⁻¹⁰ in fALFF.
Panel D uses only `mean_fALFF_40` and the region index from the color table.
Its `actual_gain` comes from the rank assignment in `lh_simulations.csv`.
The inverted `Gprime_tau120` in the color table serves a different purpose.

## Simulation and fit definitions

The simulations used 400 units, connection probability 0.2 and an effective
observation filter peaking at 1.3 s. `tau_ms` is the neuronal time constant
in milliseconds. `Gprime_actual` is the distance to instability G′ = 1 − G.
Each single-window row gives the network seed, input noise seed and simulated
fALFF. Realization indices start at zero. Panel B reuses the 20 ms rows in C.

For the stationary ensemble, each row averages four windows in one realization.
Average the 14 realizations at each gain to obtain the pale line in B and
the inputs to the full-range fits in C. For each time constant, fit a line
and a quadratic to log₁₀(mean fALFF) as a function of log₁₀(G′), weighting
all 15 gains equally. The dashed curve is $A(G')^{-\alpha}$.

`verification.json` distinguishes these plotted `full_grid_fits` from
`finite_range_fits`. The latter average the three single-window observations
at each of the 40 gains with 0.006 ≤ G′ ≤ 0.07. Figure S3 uses the same
interval but fits eight stationary ensemble means.

For D, average `realization_1` through `realization_5` within each region.
Apply the 0.35 threshold to empirical fALFF before computing agreement.
The verification file lists the six omitted indices. All 180 gains set
the color limits.
