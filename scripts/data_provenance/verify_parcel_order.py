"""Verify provenance/parcel_order.csv, the parcel order of the subject-level exports.

Checks, for all 360 rows, against public sources:
  - the Glasser HCP-MMP1.0 32k label file (SHA-256 in provenance/parcellation.json): area name,
    label key, hemisphere, vertex count, and the export order rule;
  - the Cole-Anticevic network partition (CAB-NP v1.1) LabelKey: network label, network, and the
    Glasser area each label belongs to;
  - the Regions_Names stored in the export: each is the CAB-NP label of its parcel, with the
    within-network number reduced by 1 (no suffix = 0).
With --mat (the original data_Rest1_1_TR_300.mat, not distributed), also checks Regions_Names,
Network_Assignments and per-parcel vertex counts directly against it.

  python verify_parcel_order.py --label-file <...>.CorticalAreas_dil_Colors.32k_fs_LR.dlabel.nii
      --cabnp ColeAnticevicNetPartition-master.zip [--mat data_Rest1_1_TR_300.mat]

Needs nibabel (and h5py for --mat). --cabnp may be the repository zip or its unpacked folder.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PROV = REPO / "provenance"
LABELKEY = "CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR_LabelKey.txt"


def read_labelkey(src: Path) -> list[list[str]]:
    if src.is_dir():
        text = next(src.rglob(LABELKEY)).read_text(encoding="utf-8")
    else:
        z = zipfile.ZipFile(src)
        text = z.read(next(n for n in z.namelist() if n.endswith(LABELKEY))).decode("utf-8")
    return [l.split("\t") for l in text.splitlines()]


def net_norm(s: str) -> str:
    s = s.lower().replace("_", "-")
    return "visual1" if s == "visual" else s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label-file", type=Path, required=True)
    p.add_argument("--cabnp", type=Path, required=True)
    p.add_argument("--mat", type=Path, default=None)
    a = p.parse_args(argv)

    import nibabel as nib
    meta = json.loads((PROV / "parcellation.json").read_text(encoding="utf-8"))
    with open(PROV / "parcel_order.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fails: list[str] = []

    def check(ok, msg):
        if not ok:
            fails.append(msg)

    digest = hashlib.sha256(a.label_file.read_bytes()).hexdigest()
    check(digest == meta["sha256"], f"label file SHA-256 {digest} differs from parcellation.json")

    img = nib.load(str(a.label_file))
    d = np.asarray(img.get_fdata()).ravel().astype(int)
    names = {k: v[0] for k, v in img.header.get_axis(0).label[0].items()}
    order = ([k for k in sorted(names) if names[k].startswith("L_")]
             + [k for k in sorted(names) if names[k].startswith("R_")])
    check(len(rows) == 360 and len(order) == 360 and len(d) == meta["n_cortical_vertices"],
          "unexpected parcel or vertex count")

    head, *body = read_labelkey(a.cabnp)
    col = {h: i for i, h in enumerate(head)}
    cab = {r[col["LABEL"]]: r for r in body if r[col["LABEL"]].endswith("-Ctx")}

    for i, (r, k) in enumerate(zip(rows, order)):
        tag = f"row {i} ({r['glasser_area']})"
        check(int(r["index"]) == i, f"{tag}: index")
        check(r["glasser_area"] == names[k] and int(r["label_key"]) == k, f"{tag}: label-file order")
        check(int(r["n_vertices_32k"]) == int((d == k).sum()), f"{tag}: vertex count")
        check(r["hemisphere"] == ("L" if i < 180 else "R") == r["glasser_area"][0], f"{tag}: hemisphere")
        check(int(r["glasser_region_id"]) == (i + 1 if i < 180 else i + 21), f"{tag}: region id")
        c = cab.get(r["cabnp_label"])
        check(c is not None, f"{tag}: CAB-NP label {r['cabnp_label']} not found")
        if c is None:
            continue
        check(c[col["GLASSERLABELNAME"]] == r["glasser_area"], f"{tag}: CAB-NP Glasser name")
        check(int(c[col["NETWORKKEY"]]) == int(r["network_key"]) and c[col["NETWORK"]] == r["network"],
              f"{tag}: CAB-NP network")
        m = re.fullmatch(r"(.+)-(\d+)_[LR]-Ctx", r["cabnp_label"])
        n = re.fullmatch(r"(.+?)_(\d+)", r["regions_name"])
        rn_net, rn_num = (n.group(1), int(n.group(2))) if n else (r["regions_name"], 0)
        check(net_norm(rn_net) == net_norm(m.group(1)) and rn_num == int(m.group(2)) - 1,
              f"{tag}: Regions_Name {r['regions_name']} vs {r['cabnp_label']}")
    check(len({r["regions_name"] for r in rows}) == 360, "Regions_Names not unique")

    if a.mat:
        import h5py
        with h5py.File(a.mat, "r") as f:
            pd = f["ParcelData"]
            txt = lambda q: "".join(chr(int(x)) for x in f[q][()].ravel())
            mat_names = [txt(q) for q in pd["Regions_Names"][()].ravel()]
            mat_nets = pd["Network_Assignments"][()].ravel().astype(int).tolist()
            mat_counts = [f[pd["Data"][i, 0]].shape[1] for i in range(360)]
        check(mat_names == [r["regions_name"] for r in rows], "MAT Regions_Names differ")
        check(mat_nets == [int(r["network_key"]) for r in rows], "MAT Network_Assignments differ")
        check(mat_counts == [int(r["n_vertices_32k"]) for r in rows], "MAT vertex counts differ")

    print(json.dumps({"rows": len(rows), "mat_checked": bool(a.mat), "failures": fails[:20],
                      "n_failures": len(fails), "ok": not fails}, indent=1))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
