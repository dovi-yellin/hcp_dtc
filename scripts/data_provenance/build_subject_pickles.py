"""Build the subject-level analysis files (data/hcp_subject_n<i>.pickle) from HCP 7T CIFTI files.

Input: the 7T resting-state dtseries downloaded with hcp7t_download.py (files mirrored under
--download-dir with their S3 key path). Output: one pickle per participant, the layout the analysis
code reads (scripts/HCP_fcd_utils.py, get_subject_rois_tc): a list of 360 float32 arrays, one per
HCP-MMP1.0 parcel in export order, each shaped vertices x time.

Steps, as in DATA.md:
  1. read the CIFTI dtseries and keep its 59,412 cortical vertices;
  2. assign them to the 360 parcels of the HCP-MMP1.0 label file (SHA-256 checked against
     provenance/parcellation.json): left hemisphere first, then right, each in ascending label key,
     vertices in ascending grayordinate order within a parcel;
  3. keep 300 consecutive volumes, starting at --first-volume (1-based).
No filtering, regression or normalisation is applied. These are the same functions that rebuilt
the original subject-level export from the HCP files to within float32 rounding.

  python build_subject_pickles.py --download-dir /data/hcp7t --label-file <...>.dlabel.nii \\
      --first-volume <N> [--subjects paper] [--run REST1] [--out data]

--subjects 'paper' writes hcp_subject_n<i>.pickle with i = export_index in
provenance/participants.csv. 'heldout' uses heldout_index in provenance/participants_heldout.csv
and writes to data/heldout/ by default. A comma-separated list of HCP IDs is numbered 1, 2, ...
in the order given. Existing pickles are not overwritten unless --overwrite is passed. Needs
nibabel.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PROV = REPO / "provenance"
RUNS = {"REST1": "rfMRI_REST1_7T_PA", "REST2": "rfMRI_REST2_7T_AP",
        "REST3": "rfMRI_REST3_7T_PA", "REST4": "rfMRI_REST4_7T_AP"}
SUFFIX = "_Atlas_MSMAll_hp2000_clean.dtseries.nii"
CORTEX = ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT")
N_CORTEX, N_PARCELS, LENGTH = 59412, 360, 300


def sha256(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def cortex_vertices(axis):
    """(structure, vertex) for each cortical column of a BrainModelAxis, plus the column indices."""
    keys, cols = [], []
    for name, slc, bm in axis.iter_structures():
        if name in CORTEX:
            idx = np.arange(slc.start or 0, slc.stop if slc.stop is not None else len(axis))
            keys += [(name, int(v)) for v in bm.vertex]
            cols.append(idx)
    return keys, np.concatenate(cols)


def parcel_layout(label_path):
    """Label-file columns of each parcel in export order, and the label's cortical vertex keys."""
    import nibabel as nib
    img = nib.load(str(label_path))
    d = np.asarray(img.get_fdata()).ravel().astype(int)
    names = {k: v[0] for k, v in img.header.get_axis(0).label[0].items()}
    order = ([k for k in sorted(names) if names[k].startswith("L_")]
             + [k for k in sorted(names) if names[k].startswith("R_")])
    keys, _ = cortex_vertices(img.header.get_axis(1))
    if len(d) != N_CORTEX or len(keys) != N_CORTEX or len(order) != N_PARCELS:
        raise SystemExit("Label file is not the 360-area, 59,412-vertex cortical layout")
    return [np.flatnonzero(d == k) for k in order], keys


def dtseries_cortex(dtseries_path, label_keys):
    """Time x 59,412 array with columns in the label file's vertex order."""
    import nibabel as nib
    img = nib.load(str(dtseries_path))
    keys, cols = cortex_vertices(img.header.get_axis(1))
    pos = {k: c for k, c in zip(keys, cols)}
    missing = [k for k in label_keys if k not in pos]
    if missing:
        raise SystemExit(f"{dtseries_path.name}: {len(missing)} label vertices absent (mesh mismatch?)")
    return np.asarray(img.dataobj)[:, np.array([pos[k] for k in label_keys])]


def build_export(cortex_tv, parcels, start, length=LENGTH):
    """List of 360 float32 arrays (vertices x time), the hcp_subject_n<i>.pickle layout."""
    seg = cortex_tv[start:start + length]
    return [np.ascontiguousarray(seg[:, p].T, dtype=np.float32) for p in parcels]


def select(spec):
    """(index, HCP ID) pairs: the file number i of hcp_subject_n<i>.pickle and the participant."""
    lists = {"paper": ("participants.csv", "export_index"),
             "heldout": ("participants_heldout.csv", "heldout_index")}
    if spec in lists:
        name, col = lists[spec]
        with open(PROV / name, newline="", encoding="utf-8") as f:
            return [(int(r[col]), r["hcp_id"]) for r in csv.DictReader(f)]
    return list(enumerate([s.strip() for s in spec.split(",") if s.strip()], start=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--download-dir", type=Path, required=True, help="--out of hcp7t_download.py")
    p.add_argument("--label-file", type=Path, required=True)
    p.add_argument("--first-volume", type=int, required=True,
                   help="first of the 300 volumes kept, 1-based (see DATA.md)")
    p.add_argument("--subjects", default="paper")
    p.add_argument("--run", default="REST1", choices=sorted(RUNS))
    p.add_argument("--out", type=Path, default=None,
                   help="default data/ (data/heldout/ for --subjects heldout)")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    if a.out is None:
        a.out = REPO / "data" / ("heldout" if a.subjects == "heldout" else "")

    meta = json.loads((PROV / "parcellation.json").read_text(encoding="utf-8"))
    if sha256(a.label_file) != meta["sha256"]:
        raise SystemExit("Label file SHA-256 differs from provenance/parcellation.json")
    parcels, label_keys = parcel_layout(a.label_file)
    start = a.first_volume - 1
    if start < 0:
        raise SystemExit("--first-volume is 1-based")

    run = RUNS[a.run]
    a.out.mkdir(parents=True, exist_ok=True)
    for i, hcp_id in select(a.subjects):
        dest = a.out / f"hcp_subject_n{i}.pickle"
        if dest.exists() and not a.overwrite:
            print(f"n{i} {hcp_id}: {dest.name} exists, skipped")
            continue
        src = a.download_dir / "HCP_1200" / hcp_id / "MNINonLinear" / "Results" / run / f"{run}{SUFFIX}"
        if not src.is_file():
            raise SystemExit(f"n{i} {hcp_id}: missing {src}")
        cortex_tv = dtseries_cortex(src, label_keys)
        if cortex_tv.shape[0] < start + LENGTH:
            raise SystemExit(f"n{i} {hcp_id}: {cortex_tv.shape[0]} volumes, fewer than "
                             f"{a.first_volume} + {LENGTH} - 1")
        export = build_export(cortex_tv, parcels, start)
        tmp = dest.with_name(dest.name + ".part")
        with open(tmp, "wb") as f:
            pickle.dump(export, f)
        tmp.replace(dest)
        print(f"n{i} {hcp_id}: wrote {dest.name} (volumes {a.first_volume}-{start + LENGTH})", flush=True)


if __name__ == "__main__":
    sys.exit(main())
