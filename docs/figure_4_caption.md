# Figure 4A–D. Regional fALFF and recurrent network calibration

![Regional fALFF ranks, simulated fALFF versus distance to instability and agreement between simulation and observation](figures/figure_4_AD.png)

**A.** Mean fractional amplitude of low-frequency fluctuations (fALFF) across
40 participants, ranked separately for the 180 cortical regions in each
hemisphere. The dashed line fits both rank curves by ordinary least squares.

**B.** Simulated fALFF at τ = 20 ms increases as gain G approaches instability.
Each of 60 gain settings contributes three independently seeded simulations.
The pale line shows the mean of a separate ensemble with 14 realizations
and four windows per realization. Shading spans the empirical range in A.

**C.** Each time constant contributes 180 observations on common logarithmic
axes. The pale quadratic curves and dashed power laws summarize the separate
ensemble over G′ = 1 − G from 0.003 to 0.3. The fits use 15 gain-level means.
The [input guide](../data/figure_4/README.md) explains the separate
finite-range calculation.

**D.** Each point compares empirical group-mean fALFF with the mean of five
simulations at the region’s rank-assigned gain and τ = 120 ms. The plot
includes 174 of 180 left-hemisphere regions with empirical fALFF ≥ 0.35.
Color indicates gain and the dashed line marks equality. Pearson r = 0.981
and mean absolute error = 0.033 describe calibration on the displayed regions.
The empirical ranks also determined the gain assignments, so this comparison
does not measure held-out prediction.
