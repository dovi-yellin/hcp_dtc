"""Download HCP Young Adult 7T resting-state CIFTI files from the hcp-openaccess S3 bucket.

Fetches one dtseries per participant and run: by default the 32k fs_LR (2 mm) FIX-cleaned file,
the mesh the manuscript's exports use (59,412 cortical vertices). Files are mirrored under --out
with their S3 key path. Re-running skips files already complete on disk; manifest.jsonl and
progress.log in --out record every file.

Access needs AWS keys issued by ConnectomeDB (https://db.humanconnectome.org) after accepting the
HCP Open Access Data Use Terms. Keys from a personal AWS account are not authorised on the bucket.
Put them in ~/.aws/credentials under a profile, e.g. [hcp], and install boto3.

  python hcp7t_download.py list --subject 100610 --profile hcp
  python hcp7t_download.py download --out /data/hcp7t --subjects paper --runs REST1 --profile hcp --dry-run
  python hcp7t_download.py download --out /data/hcp7t --subjects paper --runs REST1 --profile hcp

--subjects takes 'paper' (the 40 participants in provenance/participants.csv), 'heldout' (the 40
in provenance/participants_heldout.csv) or a comma-separated list of HCP IDs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PARTICIPANTS = REPO / "provenance" / "participants.csv"
BUCKET, PREFIX = "hcp-openaccess", "HCP_1200"
RUNS = {"REST1": "rfMRI_REST1_7T_PA", "REST2": "rfMRI_REST2_7T_AP",
        "REST3": "rfMRI_REST3_7T_PA", "REST4": "rfMRI_REST4_7T_AP"}
DEFAULT_SUFFIX = "_Atlas_MSMAll_hp2000_clean.dtseries.nii"   # MSMSulc: _Atlas_hp2000_clean.dtseries.nii


def s3_key(subject, run, suffix=DEFAULT_SUFFIX):
    name = RUNS[run]
    return f"{PREFIX}/{subject}/MNINonLinear/Results/{name}/{name}{suffix}"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def select_subjects(spec):
    lists = {"paper": PARTICIPANTS, "heldout": PARTICIPANTS.with_name("participants_heldout.csv")}
    if spec in lists:
        with open(lists[spec], newline="", encoding="utf-8") as f:
            return [r["hcp_id"] for r in csv.DictReader(f)]
    return [s.strip() for s in spec.split(",") if s.strip()]


def s3_client(profile):
    try:
        import boto3
    except ImportError:
        raise SystemExit("boto3 is not installed (pip install boto3)")
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    return session.client("s3", region_name="us-east-1")


def head(client, key):
    """(size, etag) of an object, or None if it does not exist."""
    from botocore.exceptions import ClientError
    try:
        h = client.head_object(Bucket=BUCKET, Key=key)
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        if code in ("404", "NoSuchKey", "NotFound"):
            return None
        if code in ("403", "AccessDenied", "Forbidden"):
            raise SystemExit("S3 access denied: use ConnectomeDB-issued keys and accept the HCP "
                             "Open Access Data Use Terms")
        raise
    return int(h["ContentLength"]), h.get("ETag", "").strip('"')


def cmd_list(a):
    client = s3_client(a.profile)
    prefix = f"{PREFIX}/{a.subject}/MNINonLinear/Results/"
    n = 0
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        for o in page.get("Contents", []):
            k = o["Key"]
            if "7T" in k and "rfMRI_REST" in k and k.endswith(".dtseries.nii"):
                print(f"{o['Size'] / 1e6:9.1f} MB  {k}")
                n += 1
    if n == 0:
        print(f"no 7T rest dtseries under s3://{BUCKET}/{prefix}")


def cmd_download(a):
    out = Path(a.out).resolve()
    try:
        out.relative_to(REPO)
        raise SystemExit("--out must be outside the repository; HCP data are not committed")
    except ValueError:
        pass
    rows = [{"subject": s, "run": r, "key": s3_key(s, r, a.suffix)}
            for s in select_subjects(a.subjects)[: a.limit or None] for r in a.runs]
    client = s3_client(a.profile)
    out.mkdir(parents=True, exist_ok=True)
    manifest = open(out / "manifest.jsonl", "a", encoding="utf-8")
    log = open(out / "progress.log", "a", encoding="utf-8")

    def say(msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        if not a.dry_run:
            log.write(line + "\n")
            log.flush()

    from boto3.s3.transfer import TransferConfig
    cfg = TransferConfig(max_concurrency=a.threads, multipart_chunksize=64 << 20)
    total = fetched = 0
    cap = a.max_gb * 1e9 if a.max_gb else None
    say(f"start: {len(rows)} files, dry_run={a.dry_run}, out={out}")
    for i, r in enumerate(rows, 1):
        tag = f"[{i}/{len(rows)}] {r['subject']} {r['run']}"
        meta = head(client, r["key"])
        if meta is None:
            say(f"{tag} missing in bucket: {r['key']}")
            if not a.dry_run:
                manifest.write(json.dumps({**r, "status": "missing", "time": now()}) + "\n")
                manifest.flush()
            continue
        size, etag = meta
        total += size
        dest = out / r["key"]
        if dest.exists() and dest.stat().st_size == size:
            say(f"{tag} already complete ({size / 1e6:.0f} MB)")
            continue
        if a.dry_run:
            say(f"{tag} would download {size / 1e6:.0f} MB")
            continue
        if cap and fetched + size > cap:
            say(f"{tag} stopping: --max-gb {a.max_gb} would be exceeded")
            break
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        t0 = time.time()
        client.download_file(BUCKET, r["key"], str(part), Config=cfg)
        if part.stat().st_size != size:
            raise SystemExit(f"{tag} size mismatch; partial file left at {part}")
        os.replace(part, dest)
        fetched += size
        manifest.write(json.dumps({**r, "status": "downloaded", "bytes": size, "etag": etag,
                                   "sha256": None if a.no_hash else sha256(dest),
                                   "local": str(dest), "time": now()}) + "\n")
        manifest.flush()
        say(f"{tag} downloaded {size / 1e6:.0f} MB in {time.time() - t0:.0f} s")
    say(f"done: selection {total / 1e9:.1f} GB in bucket, fetched {fetched / 1e9:.1f} GB")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("list", help="list 7T rest dtseries in the bucket for one participant")
    q.add_argument("--subject", required=True)
    q.add_argument("--profile", default=None)
    q.set_defaults(fn=cmd_list)
    q = sub.add_parser("download", help="download a selection (resumable)")
    q.add_argument("--out", required=True)
    q.add_argument("--subjects", default="paper")
    q.add_argument("--runs", type=lambda s: [x.strip().upper() for x in s.split(",")], default=["REST1"])
    q.add_argument("--suffix", default=DEFAULT_SUFFIX)
    q.add_argument("--limit", type=int, default=0, help="first N participants only")
    q.add_argument("--profile", default=None, help="AWS credentials profile")
    q.add_argument("--dry-run", action="store_true", help="check existence and sizes only")
    q.add_argument("--max-gb", type=float, default=0)
    q.add_argument("--threads", type=int, default=8)
    q.add_argument("--no-hash", action="store_true")
    q.set_defaults(fn=cmd_download)
    a = p.parse_args(argv)
    bad = [r for r in getattr(a, "runs", []) if r not in RUNS]
    if bad:
        raise SystemExit(f"unknown runs {bad}; choose from {list(RUNS)}")
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
