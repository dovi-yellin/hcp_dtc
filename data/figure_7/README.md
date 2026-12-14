# Figure 7 aggregate source data

These tables reproduce the selected Figure 7 and its optional additional-cohort
version without participant files or access to a separate revision repository.
Checksums, model settings, sampling definitions, source commit and archived scores
are recorded in `provenance.json`.

| File | Contents |
|---|---|
| `regional_kde_curves.csv` | 180 left-hemisphere ROI KDEs, 50 points each; A/E |
| `regional_color_scale.csv` | Original regional fALFF and inferred G′ for the colors in A |
| `regional_means.csv` | 360 original-cohort means of fALFF and histogram-based rFCD peak; B |
| `auditory_means.csv` | 13 auditory-region fALFF means and participant SEM; D |
| `original20_bins.csv` | 11 frozen bins, 20 training/20 test participants; selected C |
| `additional40_bins.csv` | 11 frozen bins, original40 training/additional40 test; optional C |
| `simulation_calibration.csv` | Eight gain-level simulation means at τ = 120 ms, p = 0.04 |

ROI indices are zero-based in the parcel order documented in `provenance/parcel_order.csv`.
No individual participant measurements, pairwise correlation samples or time series
are included. KDEs are aggregate density evaluations; regional means and bins are
group summaries. The two C tables preserve the original plotted numbers without
rebinning or rounding again. `linear_regression` is the direct one-input statistical
predictor. `rational` is the simulation-based predictor after training calibration.
Their values and `observed` are deviations from training-derived regional rFCD means.
`observed_sem` is SEM across pooled cells, not a participant-bootstrap interval.

The simulation response is `r_peak = 1 / (1 + kappa * Gprime)` with
`kappa = 66.69125736849384` and `Gprime = 1 - G`. `rational_from_falff` in the replay
script interpolates log G′ against the numerical fALFF calibration and returns NaN
outside support. This response alone is not the empirical predictor: prediction also
requires regional training baselines and a shared scale. Averaging this nonlinear
response at bin centers would change the figure, so C reads the archived mean
predictions instead. Participant-level training and validation cannot be rerun from
these aggregate tables; archived unbinned scores are supplied separately as metadata.

The color map in A retains its existing Figure 4 calibration. The fixed p = 0.04
model setting describes the newer peak-prediction model in C.
