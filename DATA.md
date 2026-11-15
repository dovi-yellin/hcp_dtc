# Data provenance and reproducibility

This page documents the empirical data behind the manuscript: where it comes from, how it was
exported, how the parcels are ordered, and how to obtain the same files. Items marked
**Pending** are still being confirmed and will be filled in before this branch is merged.

## Source data

- **Dataset.** Human Connectome Project Young Adult (HCP-YA), 7T resting-state fMRI, WU-Minn
  consortium.
- **Participants.** 40 participants. Their HCP IDs, in the order used throughout the analysis,
  are in [`provenance/participants.csv`](provenance/participants.csv). `export_index` *i* is the
  participant stored in `hcp_subject_n<i>.pickle`.
- **Access.** The data are HCP Open Access data. Obtaining them requires a ConnectomeDB account
  (https://db.humanconnectome.org) and acceptance of the HCP Open Access Data Use Terms. No HCP
  Restricted data (exact age, family structure) are used or distributed here.
- **Acknowledgement.** Data were provided by the Human Connectome Project, WU-Minn Consortium
  (Principal Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by the 16 NIH
  Institutes and Centers that support the NIH Blueprint for Neuroscience Research; and by the
  McDonnell Center for Systems Neuroscience at Washington University.

## Recording and preprocessing

- **Preprocessing.** HCP minimal preprocessing pipelines with ICA-FIX denoising, as distributed
  by the HCP. We used the grayordinate (CIFTI) time series; cortical vertices only.
- **Mesh and resolution.** The exports hold 59,412 cortical vertices per participant. That is the
  cortical grayordinate count of the 32k fs_LR mesh, which corresponds to the 2 mm 7T CIFTI
  (`rfMRI_REST*_7T_*_Atlas_MSMAll_hp2000_clean.dtseries.nii`), not the native 1.6 mm / 59k-mesh
  file. **Pending:** bitwise confirmation against a downloaded file, and whether the MSMAll or
  the MSMSulc-registered version was used.
- **Run and segment.** Each export holds 300 time points at TR = 1 s (300 s). The export is
  labelled `data_Rest1_1_TR_300`. **Pending:** confirmation of which run (expected
  `rfMRI_REST1_7T_PA`) and which 300-TR window of the 900-TR run.
- **Further processing.** **Pending:** confirmation that the export applies no processing beyond
  parcel extraction and segment selection.

## Export format

The subject-level data were exported with a MATLAB script by a colleague to
`data_Rest1_1_TR_300.mat` (MATLAB v7.3). **Pending:** credit, and the script itself or a
description of it.

- `ParcelData.Data` is a 360 × 40 cell array (parcel × participant). Each cell is a
  300 × *n*<sub>vertices</sub> single-precision array.
- `ParcelData.Regions_Names` holds 360 parcel labels.
- `ParcelData.Network_Assignments` holds 360 network codes.
- `ParcelData.Sub_Info` holds the 40 HCP IDs.
- No source filename, run name or processing record is stored in the file.

`scripts/HCP_fcd_utils.py` (`transform_subjects_mat_to_pickles`) splits the MAT file into one
pickle per participant, `hcp_subject_n<i>.pickle`. Each pickle is a list of 360 float32 arrays,
one per parcel, shaped vertices × time.

Values are in the scanner units of the HCP CIFTI files (not z-scored). Per-vertex normalisation
is applied downstream in `get_subject_rois_tc`.

## Parcellation and parcel order

- **Atlas.** Glasser et al. (2016) HCP-MMP1.0, 360 cortical areas, label file
  `Q1-Q6_RelatedParcellation210.CorticalAreas_dil_Colors.32k_fs_LR.dlabel.nii`. The file's
  release path and SHA-256 are in [`provenance/parcellation.json`](provenance/parcellation.json).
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

## Obtaining the data

[`scripts/data_provenance/hcp7t_download.py`](scripts/data_provenance/hcp7t_download.py) downloads
the 7T resting-state CIFTI files for the 40 participants (or any HCP IDs) from the HCP's AWS S3
bucket `hcp-openaccess`. It needs ConnectomeDB-issued AWS keys and `boto3`. It resumes interrupted
runs and records each file in a manifest. A 7T resting-state run in 32k CIFTI is about 330 MB.

```bash
python scripts/data_provenance/hcp7t_download.py list --subject 100610 --profile hcp
python scripts/data_provenance/hcp7t_download.py download --out /path/outside/repo --subjects paper --runs REST1 --profile hcp
```

**Pending:** a validated script that builds the subject-level exports from these files. It will be
added once it reproduces the original exports exactly.

## Data availability

The HCP data are not redistributed in this repository; `data/` is git-ignored.

**Pending:** whether derived subject-level products (criticality markers, regional PSDs) will be
deposited in an archive under the HCP Open Access Data Use Terms.

## Open items

- [ ] Confirm the CIFTI file (resolution, MSMAll or MSMSulc) by bitwise comparison
- [ ] Confirm the run and the 300-TR window
- [ ] Confirm that no further processing was applied
- [ ] Credit the MATLAB export pipeline and include it or describe it
- [ ] Add the validated Python export builder
- [ ] Decide on depositing derived data
