# Figure S4. Averaging across realizations improves simulation–data correspondence

![Three scatterplots comparing simulated and empirical regional fALFF after one, three and five realizations](figures/figure_S4.png)

Each point represents one of 180 left-hemisphere cortical regions. The vertical
axis shows mean fALFF across the original 40 participants. The horizontal axis
shows a single simulation in **A**, the mean of the first three simulations in
**B** and the mean of all five in **C**. Color indicates the rank-assigned
gain G. Dashed lines mark equality.

| Panel | Realizations | Pearson r | Mean absolute error |
| --- | --- | ---: | ---: |
| A | 1 | 0.936 | 0.041 |
| B | 1–3 | 0.967 | 0.035 |
| C | 1–5 | 0.978 | 0.032 |

The simulations used 400 units, connection probability 0.2, neuronal time
constant τ = 120 ms and an effective observation filter peaking at 1.3 s.
Each region had five independent draws of the network and input noise at
the same assigned gain. Each draw contributed one observation window.
The averaging sets were fixed in advance.

Panel C includes all 180 regions. [Figure 4D](figure_4_caption.md) uses the same
five simulations per region and displays the 174 regions with empirical
fALFF ≥ 0.35. The empirical ranks determined the gain assignments, so the
correlations describe calibration and the effect of averaging these draws.

## Reproduce the plot

```bash
python -m pip install -r requirements-figure-S4.txt
python scripts/make_figure_S4.py
```

The script reads [regional means](../data/figure_7/regional_color_scale.csv)
and [simulations and assigned gains](../data/figure_4/lh_simulations.csv).
It checks both tables against the [Figure 4 checksums](../data/figure_4/provenance.json)
and matches regions by `ROI_zero_based`. The gain comes from `actual_gain`
in the simulation table. The script writes PNG, SVG, PDF, plotted coordinates
(`source_data.csv`) and statistics (`verification.json`) to `figures/figure_S4/`.
No new simulations or participant files are required.
