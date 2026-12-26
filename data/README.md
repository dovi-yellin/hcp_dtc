# Data Directory

This directory is reserved for local datasets used by the HCP DTC analyses.

Large raw, intermediate, or derived datasets should not be committed to Git. Keep them on local storage, institutional storage, or another controlled data system, and document the expected filenames and provenance here as the analysis pipeline stabilizes.

[`figure_4/`](figure_4/README.md) contains the simulation results needed for
Figure 4A–D alongside the regional means in `figure_7/` and the 120 ms
simulation summaries in `figure_S3/`.

`figure_S3/` contains the small, intentionally tracked **simulation-only** source summaries for the revised Supplementary Figure S3:

- `tau120_network_means.csv`: 210 rows, one four-window fALFF mean for each of 14 network-and-input realizations at 15 actual stability margins.
- `provenance.json`: model/observation settings, checksums, sampling definition and the verified finite-range fit.

These files contain no HCP observations, participant identifiers or participant-derived statistics. They are sufficient for `python scripts/make_figure_S3.py` and are narrowly allowlisted in `.gitignore`; other local datasets remain ignored.

`figure_7/` contains intentionally tracked **aggregate** source tables for the updated
Figure 7: regional means/SEMs, pooled density evaluations, frozen held-out prediction
bins for two separately identified cohorts, and simulation calibration means.
They contain no individual participant measurements or time series. See
[`figure_7/README.md`](figure_7/README.md) for the data dictionary and replay scope.
