# Reproducing the analyses

Start with the bundled summaries to redraw selected results without downloading
Human Connectome Project (HCP) data. To analyze individual recordings or run
the older plotting scripts, use the separate analysis environment below.
The [figure table](#figure-table) lists the inputs and limits of each workflow.

## Set up Python

Use Python 3.12 and run commands from the repository root. The examples below
use Bash. On Windows, activate the environment in PowerShell with
`.\.venv\Scripts\Activate.ps1` instead of the `source` command.

```bash
git clone https://github.com/dovi-yellin/hcp_dtc.git
cd hcp_dtc
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-figure-4.txt -r requirements-figure-7.txt -r requirements-figure-S3.txt -r requirements-figure-S4.txt
python -m pip check
python -m unittest discover -s tests -v
```

For a single bundled plot, install just its `requirements-figure-<number>.txt`
file and run the linked script in the [figure table](#figure-table).
Use the figure number alone for a subset of panels, such as `4` for 4A–D.
The full test suite checks imports, numerical results, source checksums and plotting
from the bundled summaries. The standalone scripts write PNG, SVG, PDF and
`verification.json` files under `figures/`. Use `--output-dir PATH` to choose
a destination or `--formats png,svg` to select formats. Fonts can affect rendering.

## Run a small simulation

To check the [rate model](../infrastructure/rate_model.py) without HCP data,
start Python from the repository root and run this one-second example.

```python
import numpy as np
from infrastructure import RateModel, initParams

np.random.seed(1)
params = initParams(N=32, stabilize_time=0, total_time=1)
params.tau = 120.0
rates = RateModel(params).run_local_circuit()["r_store"]
print(rates.shape, np.isfinite(rates).all())  # (1000, 32) True
```

This checks that the model produces finite firing rates. Recreating a study
simulation also requires its network settings, random seeds, observation
filter and averaging procedure. The standalone plotting scripts read archived
results and do not run those simulations or refit participant-level models.

## Prepare the analysis environment

The older plotting scripts use `matplotlib.cm.get_cmap`, which is absent from
the standalone environment. Create a separate environment for these scripts
and for the [HCP preparation tools](../scripts/data_provenance/). In PowerShell
use `..\hcp-dtc-analysis\Scripts\Activate.ps1` for activation.

```bash
deactivate
python -m venv ../hcp-dtc-analysis
source ../hcp-dtc-analysis/bin/activate
python -m pip install -r requirements.txt numpy==2.3.5 scipy==1.18.1 matplotlib==3.10.8
python -m pip install nibabel==5.3.2 nitime==0.12.1 pandas boto3 h5py nilearn hcp-utils
python -m pip check
```

Follow [DATA.md](../DATA.md) for access, the REST1 download, parcel order
and creation of `data/hcp_subject_n<i>.pickle`. Keep participant data local.
The subject files contain vertex time courses. Several workflows also need
derived files that the public scripts do not yet build.

- The [regional marker script](../scripts/HCP_criticality_markers_analysis.py)
  reads `criticality_markers_subject_n*.pickle`, `tsnr_metrics_subject_n*.pickle`,
  `Glasser_2016_Table_my_Hierarchy_2.csv` and `all_subjects_all_rois_mean_fcd_concat.pickle`
  from `data/`, then reads simulation CSVs from `results/`. It runs several
  analyses in sequence and displays plots interactively.
- For the spectral analyses, run `python scripts/build_regional_psd_tensor.py`
  after preparing all 40 original subject files. It builds
  `data/all_subjects_all_rois_psd_tensor_raw_centered.pickle` from demeaned
  signals. The scripts also require `data/all_subjects_all_rois_mean_psd_v2.pickle`
  from standardized signals and the per-subject criticality markers.

## Figure table

Run a linked script with `python scripts/<filename>` from the repository root.
**Bundled** means the plot can be regenerated from included summaries.
**Local inputs** means a dedicated script requires additional files.
**Partial** identifies reusable code that does not produce the complete figure.
**Unavailable** means there is no public generation workflow.

| Figure | Result | Public workflow | Required inputs or limits |
| --- | --- | --- | --- |
| 1 | Recurrent network and critical slowing | Unavailable | Conceptual illustration. No script assembles the artwork. |
| 2 | Empirical and simulated time courses | Local inputs · [fig_2_emprical_vs_simulated_TCs.py](../scripts/fig_2_emprical_vs_simulated_TCs.py) | Requires `data/hcp_subject_n7.pickle`. Runs three simulations and saves the trace plots in `results/figures/`. |
| 3 | Regional fALFF and reliability | Partial · [Regional markers](../scripts/HCP_criticality_markers_analysis.py) | Needs regional markers and hierarchy labels. The active surface plot applies a signal-quality threshold. |
| 4A–D | Regional fALFF and gain calibration | Bundled · [make_figure_4.py](../scripts/make_figure_4.py) | Reuses regional means from Figure 7 and simulation means from S3. [Inputs](../data/figure_4/README.md) · [Plot and caption](figure_4_caption.md) |
| 4E | Cortical distance to criticality | Partial · [Regional markers](../scripts/HCP_criticality_markers_analysis.py) | The older gain calculations do not reproduce the bilateral maps. |
| 5 | Regional power spectra and shape alignment | Local inputs · [make_figure_5.py](../scripts/make_figure_5.py) | Requires both spectral files and the markers listed above. Writes PNG and PDF to `figures/`. |
| 6 | Peak within-region correlations and reliability | Partial · [Regional markers](../scripts/HCP_criticality_markers_analysis.py) | Requires rFCD peaks and hierarchy labels. The surface-map calls are disabled. |
| 7 | Regional correlations and held-out predictions | Bundled · [make_figure_7.py](../scripts/make_figure_7.py) | [Aggregate tables](../data/figure_7/README.md) support the original 20/20 split by default. Use `--cohort additional40` or `--cohort both`. [Scores and interpretation](figure_7_caption.md) |
| S1 | fALFF after temporal signal-to-noise ratio (tSNR) screening | Partial · [Regional markers](../scripts/HCP_criticality_markers_analysis.py) | The map and reliability plots use different tSNR inputs for the cutoff of 80. |
| S2 | Within-network fALFF consistency | Partial · [Regional markers](../scripts/HCP_criticality_markers_analysis.py) | The script pools standardized values across participant pairs before squaring the correlation. |
| S3 | Simulated fALFF across gain settings | Bundled · [make_figure_S3.py](../scripts/make_figure_S3.py) | Checks the [simulation summaries](../data/figure_S3/) and the [finite-range fit](figure_S3_caption.md). |
| S4 | Effect of averaging simulation realizations | Bundled · [make_figure_S4.py](../scripts/make_figure_S4.py) | Reuses the [4D inputs](../data/figure_4/README.md) for all 180 left-hemisphere regions with one, three and five realizations. [Plot and caption](figure_S4_caption.md) |
| S5 | Analytical and simulated spectra | Local inputs · [make_figure_S5.py](../scripts/make_figure_S5.py) | Requires the spectral inputs above plus the gain sweep and simulated spectra in `results/`. The script header lists the CSV names. |
| S6 | rFCD peaks after tSNR screening | Partial · [Regional markers](../scripts/HCP_criticality_markers_analysis.py) | Requires peak and tSNR files. The thresholded map call is disabled. |
| S7 | Simulated correlation distributions and fit | Partial · [Regional markers](../scripts/HCP_criticality_markers_analysis.py) | Includes auditory-region calculations. The simulation overlays and goodness-of-fit workflow are missing. |
| S8 | Participant-level fALFF and rFCD peaks | Unavailable | Requires matched fALFF and peak values for each participant and region. The existing scatterplots use a different measure. |
