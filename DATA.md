# Data provenance and reproducibility

This page documents the empirical data behind the manuscript: where they come from, how the
subject-level files were built, how the parcels are ordered, and how to rebuild the same files
from the HCP distribution.

## Source data

- **Dataset.** Human Connectome Project Young Adult (HCP-YA), 7T resting-state fMRI, WU-Minn
  consortium.
- **Participants.**
  - *Discovery cohort:* 40 participants. Their HCP IDs, in the order used throughout the
    analysis, are in [`provenance/participants.csv`](provenance/participants.csv).
    `export_index` *i* is the participant stored in `hcp_subject_n<i>.pickle`.
  - *Held-out test cohort:* 40 further participants, in
    [`provenance/participants_heldout.csv`](provenance/participants_heldout.csv).
- **Access.** The data are HCP Open Access data. Obtaining them requires a ConnectomeDB account
  (https://db.humanconnectome.org) and acceptance of the HCP Open Access Data Use Terms. No HCP
  Restricted data (exact age, family structure) are used or distributed here.
- **Acknowledgement.** Data were provided by the Human Connectome Project, WU-Minn Consortium
  (Principal Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by the 16 NIH
  Institutes and Centers that support the NIH Blueprint for Neuroscience Research; and by the
  McDonnell Center for Systems Neuroscience at Washington University.

## Input files and preprocessing

- **Preprocessing.** We used the HCP's own preprocessed product and applied no further
  preprocessing before parcellation. The HCP minimal preprocessing pipelines provide distortion
  and motion correction, surface mapping, MSMAll surface alignment, a 2000-s high-pass filter and
  ICA-FIX denoising.
- **File.** For each participant, the cleaned grayordinate time series of the first 7T
  resting-state run on the 32k fs_LR mesh (2 mm):
  `rfMRI_REST1_7T_PA/rfMRI_REST1_7T_PA_Atlas_MSMAll_hp2000_clean.dtseries.nii`. Each run has 900
  volumes at TR = 1 s.
- **Segment.** 300 consecutive volumes (300 s): **[window to be added: volumes N to N + 299]**.
- **Match with the original files.** The subject-level files used for the manuscript were exported
  from these CIFTI files with a MATLAB script. Rebuilding them from freshly downloaded HCP files
  with the Python steps below reproduces them to within float32 rounding.

## Subject-level files

The original export is `data_Rest1_1_TR_300.mat` (MATLAB v7.3, not distributed):

- `ParcelData.Data` is a 360 × 40 cell array (parcel × participant). Each cell is a
  300 × *n*<sub>vertices</sub> single-precision array.
- `ParcelData.Regions_Names` holds 360 parcel labels.
- `ParcelData.Network_Assignments` holds 360 network codes.
- `ParcelData.Sub_Info` holds the 40 HCP IDs.

`scripts/HCP_fcd_utils.py` (`transform_subjects_mat_to_pickles`) splits the MAT file into one
pickle per participant, `hcp_subject_n<i>.pickle`. Each pickle is a list of 360 float32 arrays,
one per parcel, shaped vertices × time.

Values are in the scanner units of the HCP CIFTI files (not z-scored). Per-vertex normalisation
is applied downstream in `get_subject_rois_tc`.

## Parcellation and parcel order

- **Atlas.** Glasser et al. (2016) HCP-MMP1.0, 360 cortical areas, label file
  `Q1-Q6_RelatedParcellation210.CorticalAreas_dil_Colors.32k_fs_LR.dlabel.nii`. The file's
  source, release path and SHA-256 are in [`provenance/parcellation.json`](provenance/parcellation.json).
  It is the only file in that release whose 360 per-parcel vertex counts match the exports
  exactly.
- **Order.** Left hemisphere first, then right, each in ascending label key. That is Glasser
  region IDs 1–180, then 201–380. Vertices within a parcel are in ascending grayordinate order.
- **Names.** `Regions_Names` are not Glasser area names. They are Cole–Anticevic Brain-wide
  Network Partition (CAB-NP v1.1) labels: the network name plus the parcel's within-network
  number reduced by 1. A name without a number means 0.
- **The table.** [`provenance/parcel_order.csv`](provenance/parcel_order.csv) lists all 360
  parcels in export order, with columns:
  - Glasser area and region ID;
  - label key;
  - stored `Regions_Names` entry;
  - CAB-NP label and network;
  - vertex count.
- **Verification.** [`scripts/data_provenance/verify_parcel_order.py`](scripts/data_provenance/verify_parcel_order.py)
  checks every row of that table against the public label file and the
  [CAB-NP label key](https://github.com/ColeLab/ColeAnticevicNetPartition).
  - It checks the Glasser area, hemisphere, vertex count, network, and the name-to-label rule.
  - Given the original MAT file, it also checks the stored names, network codes and vertex counts
    directly.
  - All 360 rows pass every check.

## Rebuilding the subject-level files

1. **Download.** [`scripts/data_provenance/hcp7t_download.py`](scripts/data_provenance/hcp7t_download.py)
   downloads the CIFTI files from the HCP's AWS S3 bucket `hcp-openaccess`. It needs
   ConnectomeDB-issued AWS keys and `boto3`, resumes interrupted runs and records each file in a
   manifest. One 32k CIFTI run is about 330 MB.
2. **Convert.** [`scripts/data_provenance/build_subject_pickles.py`](scripts/data_provenance/build_subject_pickles.py)
   keeps the 59,412 cortical vertices, assigns them to the 360 parcels in the order above, keeps
   the 300-volume segment and writes `data/hcp_subject_n<i>.pickle`. It applies no filtering,
   regression or normalisation, and checks the label file against its SHA-256. It needs
   `nibabel`.
3. **Analyse.** See the [reproduction guide](docs/reproduction.md) for analysis scripts and required inputs.

```bash
python scripts/data_provenance/hcp7t_download.py download --out /path/outside/repo --subjects paper --runs REST1 --profile hcp
python scripts/data_provenance/build_subject_pickles.py --download-dir /path/outside/repo --label-file <path to label file> --first-volume <N>
```

For the held-out cohort, pass `--subjects heldout` to both scripts. Its files are written to
`data/heldout/`.

## Data availability

The HCP recordings and participant-level data, raw or derived, are not redistributed.
Files placed in `data/` are git-ignored, with two narrowly allowlisted exceptions:
simulation-only summaries for Supplementary Figure S3 in `data/figure_S3/`, and
[aggregate Figure 7 source tables](data/figure_7/README.md) in `data/figure_7/`.
The latter contain group regional means/SEMs, pooled KDE evaluations, 11-bin
held-out prediction summaries per cohort, and simulation-only calibration means.
They contain no individual measurements or time series. They support standalone
figure replay; they cannot reconstruct participant-level model fitting or scores.
