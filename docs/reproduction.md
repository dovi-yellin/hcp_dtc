# Reproducing the analyses

You can regenerate two plots from summaries included in this repository.
These commands check the archived inputs and redraw the results without HCP
recordings, new simulations or participant-level fitting.

## Setup

Use Python 3.11 or later. The standalone scripts were tested with Python 3.12.10.

```bash
git clone https://github.com/dovi-yellin/hcp_dtc.git
cd hcp_dtc
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux,
or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Run the following
commands from the repository root.

## Figure 7 — Local correlations and held-out prediction

```bash
python -m pip install -r requirements-figure-7.txt
python scripts/make_figure_7.py
python -m unittest discover -s tests -p test_figure_7.py -v
```

The default plot uses 20 training and 20 test participants from the original
cohort. To also plot the comparison trained on all 40 original participants
and tested on 40 additional participants, run
`python scripts/make_figure_7.py --cohort both`. Use `--cohort additional40`
for the second comparison alone.

The script writes the full figure, a separate panel C and a verification
record to `figures/figure_7/`. The [aggregate tables](../data/figure_7/README.md)
include the mean predictions in each fALFF bin. The script checks the
simulation calibration and plots those means. The [caption](figure_7_caption.md)
gives the unbinned prediction scores, which cannot be recovered from the bin
means alone.

## Supplementary Figure S3 — Simulated fALFF and gain

```bash
python -m pip install -r requirements-figure-S3.txt
python scripts/make_figure_S3.py
python -m unittest discover -s tests -p test_figure_S3.py -v
```

The script checks the power-law fit over the original gain interval using
[simulation summaries](../data/figure_S3/) from 14 independent realizations
at 15 gain levels. It then displays the same fit over the full simulated
range to show where the approximation breaks down. The plot, caption, source
table and verification record go to `figures/figure_S3/`. See the
[caption](figure_S3_caption.md) for the sampling and fit details.

Both scripts export PNG, SVG and PDF by default. Use `--formats png,svg`
to select formats or `--output-dir PATH` to choose an output directory.
Fonts can affect rendering across systems.

## Analyses requiring local data

Follow the [data preparation guide](../DATA.md) for HCP access, participant
lists, parcel order and subject-level files. Install the core dependencies
with `python -m pip install -r requirements.txt`. Individual scripts also
use packages such as `pandas`, `nitime`, `nilearn` and `hcp_utils`. Check each
script's imports and inputs before running it.

| Script | Analysis |
| --- | --- |
| [fig_2_emprical_vs_simulated_TCs.py](../scripts/fig_2_emprical_vs_simulated_TCs.py) | Empirical and simulated time courses (Figure 2) |
| [HCP_criticality_markers_analysis.py](../scripts/HCP_criticality_markers_analysis.py) | Cortical maps, regional rankings and participant comparisons (Figures 3, 4A, 4E, 6, S1, S2 and S7) |
| [make_figure_5.py](../scripts/make_figure_5.py) | Regional power spectra and spectral shape (Figure 5) |
| [make_figure_S5.py](../scripts/make_figure_S5.py) | Empirical, analytical and simulated power spectra (Supplementary Figure S5) |

These workflows use local files in `data/` and, for some comparisons,
simulation outputs in `results/`. The scripts for Figures 5 and S5 require
regional power spectra and precomputed criticality markers. To build the
additional tensor of power spectra from demeaned participant time courses,
run the following once after preparing the subject files.

```bash
python scripts/build_regional_psd_tensor.py
```

This writes `data/all_subjects_all_rois_psd_tensor_raw_centered.pickle`.
The input lists at the top of both plotting scripts identify the other
required files.

## Tests

With the core dependencies and the standalone plotting dependencies installed,
run the numerical, plotting and import tests from the repository root.

```bash
python -m unittest discover -s tests -v
```
