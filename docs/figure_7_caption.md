# Figure 7. Regional correlations and held-out peak-rFCD prediction

**A**, Within-ROI correlation distributions for 180 left-hemisphere cortical regions,
shown as KDEs of unaveraged pairwise correlations pooled across the original 40
participants. Each participant contributes equally within a region. Curves are
colored by the existing model-inferred distance to instability, G′ = 1 − G.
**B**, Mean fALFF and mean histogram-based rFCD peak across all 360 cortical regions
in the original 40 participants (Pearson r = 0.87).
**C**, Held-out rFCD-peak deviations from training-derived regional means, compared
with linear regression (orange dashed) and the recurrent model (blue). The selected
figure uses 20 training and 20 test participants from the original cohort. Lines
connect means in 11 equal-count fALFF bins of 6,618 supported participant–region
observations (91.9% of 7,200). Black error bars show descriptive SEM across cells;
they are not participant-bootstrap confidence intervals. Both predictors use
training regional baselines and one shared response scale. The recurrent prediction
maps fALFF numerically to gain and then uses r_peak(G) = 1/[1 + 66.6913(1 − G)]
at τ = 120 ms and fixed p = 0.04. Dotted vertical lines mark the numerical
calibration limits, fALFF 0.32844–0.63104; observations outside support are excluded
without extrapolation. No additional low-fALFF cutoff or high-fALFF-only fit is used.
**D**, Auditory-region fALFF means with participant SEM across the original 40.
**E**, Corresponding pooled within-ROI correlation distributions, normalized to equal
ridge heights. Their order matches D.

The rFCD peak is the left edge of the highest-count bin in a 100-bin equal-width
histogram of within-ROI pairwise correlations. It is distinct from the KDEs in A/E
and from a median correlation. Panel B retains the original peak-marker source;
one regional mean differs by 0.00087435 from a later direct-peak extraction, with
both versions yielding r = 0.87. The cause is not established.

The rational equation fits the eight simulated gain-level means with R² = 0.9946;
this is separate from empirical prediction accuracy. In the selected 20/20
comparison, mean participant MAE is 0.050522 for the rational model and 0.050553
for linear regression; median participant R² is 0.661279 and 0.658102, respectively.
The paired MAE difference has a 95% participant-bootstrap interval spanning zero;
the comparison does not establish an accuracy advantage or formal equivalence.
These scores were computed before binning and cannot be reconstructed from the
11 plotted bin means.

The optional `--cohort additional40` figure retains A/B/D/E and replaces C with
the separate validation trained on all original 40 and tested on 40 additional
participants: 12,989/14,400 supported observations, mean participant MAE
0.048100/0.048335 and median participant R² 0.657598/0.657657 for rational/linear.
Its paired MAE interval also spans zero. This cohort was previously used for
median-rFCD validation; it was held out from these peak-model training fits.

The replay reads frozen aggregate results. It does not re-estimate participant
metrics, refit predictors, simulate networks, or apply exploratory bias corrections.
