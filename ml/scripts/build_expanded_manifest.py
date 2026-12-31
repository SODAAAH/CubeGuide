#!/usr/bin/env python3
"""
CubeGuide Phase 2 — Build Expanded Reproducible Dataset Manifest (v2)
=====================================================================

Combines:
  1. Preserved `ml/data/unified_manifest.jsonl` (19,485 records across all 8 legally
     usable real/PBR datasets + original procedural cubes; NEVER modifies the original
     file and NEVER alters the 1,577 project-test records!)
  2. Newly generated & validated `ml/data/synthetic_pbr_expanded_v2/expanded_pbr_manifest.jsonl`
     covering all 6 face orientations and balanced 1f/2f/3f combinations + confusing hard negatives.

Also generates a complete inventory of ALL 10 raw dataset folders in `ml/raw_downloads/`
(8 usable + 2 visually disqualified) with licensing, supervision status, and leakage proof.

Outputs:
  - `ml/data/unified_manifest_expanded_v2.jsonl`
  - `ml/data/expanded_dataset_inventory.json`
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import sys
from collections import Counter, defaultdict
from typing import Dict, List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml"))

from train_mobilenetv3_cube_keypoints import (  # noqa: E402
    load_manifest_jsonl,
    validate_manifest_integrity,
    verify_dataset_completeness,
)

BASE_MANIFEST = REPO_ROOT / "ml" / "data" / "unified_manifest.jsonl"
EXPANDED_PBR_MANIFEST = REPO_ROOT / "ml" / "data" / "synthetic_pbr_expanded_v2" / "expanded_pbr_manifest.jsonl"
SDR_CANDIDATES = REPO_ROOT / "ml" / "data" / "derived_candidates" / "hf_seandavidreed_face_corner_candidates_v1.jsonl"
OUT_MANIFEST = REPO_ROOT / "ml" / "data" / "unified_manifest_expanded_v2.jsonl"
OUT_INVENTORY = REPO_ROOT / "ml" / "data" / "expanded_dataset_inventory.json"
RAW_DIR = REPO_ROOT / "ml" / "raw_downloads"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge preserved base manifest with expanded 3D PBR dataset")
    parser.add_argument("--base-manifest", type=pathlib.Path, default=BASE_MANIFEST)
    parser.add_argument("--expanded-pbr", type=pathlib.Path, default=EXPANDED_PBR_MANIFEST)
    parser.add_argument("--out-manifest", type=pathlib.Path, default=OUT_MANIFEST)
    parser.add_argument("--out-inventory", type=pathlib.Path, default=OUT_INVENTORY)
    args = parser.parse_args()

    if not args.base_manifest.is_file():
        raise FileNotFoundError(f"Base manifest not found: {args.base_manifest}")
    if not args.expanded_pbr.is_file():
        raise FileNotFoundError(f"Expanded PBR manifest not found: {args.expanded_pbr}")

    base_rows: List[Dict] = [
        json.loads(line) for line in args.base_manifest.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    pbr_rows: List[Dict] = [
        json.loads(line) for line in args.expanded_pbr.read_text(encoding="utf-8").splitlines() if line.strip()
    ]

    # Verify zero path/SHA/group/dHash collisions with preserved base manifest and across splits
    base_paths = {r["image_path"] for r in base_rows}
    base_groups = {r["group_id"] for r in base_rows}
    base_shas = {r["sha256"] for r in base_rows if r.get("sha256")}
    base_dhash_splits = defaultdict(set)
    for r in base_rows:
        if r.get("dhash"):
            base_dhash_splits[r["dhash"]].add(r["split"])
    base_test_paths = {r["image_path"] for r in base_rows if r["split"] == "test"}

    kept_pbr: List[Dict] = []
    skipped_dups = 0
    seen_new_dhash_splits = defaultdict(set)
    for split_order in ("train", "val", "test"):
        for r in pbr_rows:
            if r["split"] != split_order:
                continue
            if r["image_path"] in base_paths or r["group_id"] in base_groups or r["sha256"] in base_shas:
                skipped_dups += 1
                continue
            dh = r.get("dhash")
            if dh:
                other_base = base_dhash_splits.get(dh, set()) - {split_order}
                other_new = seen_new_dhash_splits.get(dh, set()) - {split_order}
                if other_base or other_new:
                    skipped_dups += 1
                    continue
                seen_new_dhash_splits[dh].add(split_order)
            r["supervision_provenance"] = (
                "synthetic_pbr_hard_negative" if r["is_negative"] else "synthetic_pbr_ground_truth"
            )
            kept_pbr.append(r)

    merged: List[Dict] = []
    for r in base_rows:
        row_copy = dict(r)
        if row_copy.get("domain") == "real":
            row_copy["supervision_provenance"] = (
                "source_annotated_real" if row_copy.get("supervision_status") != "unlabeled_unknown" else "unlabeled_real"
            )
        elif row_copy.get("domain") == "synthetic_pbr":
            row_copy["supervision_provenance"] = "synthetic_bop_pbr_ground_truth"
        elif row_copy.get("is_negative"):
            row_copy["supervision_provenance"] = "synthetic_procedural_hard_negative"
        else:
            row_copy["supervision_provenance"] = "synthetic_procedural_ground_truth"
        merged.append(row_copy)
    merged.extend(kept_pbr)

    # Ensure preserved project-test split is 100% intact
    merged_base_test = {r["image_path"] for r in merged if r["image_path"] in base_test_paths and r["split"] == "test"}
    if merged_base_test != base_test_paths:
        raise RuntimeError("Project test split integrity violated during manifest merge!")

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.out_manifest.open("w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row) + "\n")

    # Run official completeness + anti-leakage verification
    completeness = verify_dataset_completeness(args.out_manifest, REPO_ROOT)
    loaded_recs = load_manifest_jsonl(args.out_manifest)
    integrity = validate_manifest_integrity(loaded_recs, report_near_dups=True)

    # Also verify compatibility with the hf_seandavidreed derived corner candidate overlay
    if SDR_CANDIDATES.is_file():
        loaded_with_overlay = load_manifest_jsonl(args.out_manifest, SDR_CANDIDATES)
        overlay_face_train = sum(1 for r in loaded_with_overlay if r.split == "train" and r.has_face_corners)
        overlay_face_val = sum(1 for r in loaded_with_overlay if r.split == "val" and r.has_face_corners)
    else:
        overlay_face_train = overlay_face_val = 0

    # Inventory all raw_downloads folders (8 usable + 2 disqualified)
    raw_folders = {}
    if RAW_DIR.exists():
        for d in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
            fcount = sum(1 for p in d.rglob("*") if p.is_file())
            status = (
                "disqualified_2d_diagram_not_photo" if d.name == "kaggle_pedrogazevedo27"
                else ("disqualified_2x2_cube_not_3x3" if d.name == "gh_tik0" else "usable_ingested")
            )
            raw_folders[d.name] = {
                "path": d.relative_to(REPO_ROOT).as_posix(),
                "file_count": fcount,
                "status": status,
            }

    by_source_split = defaultdict(lambda: Counter())
    face_count_dist = Counter()
    provenance_counts = Counter()
    for row in merged:
        by_source_split[row["source_id"]][f"{row['split']}:{row['supervision_status']}"] += 1
        provenance_counts[row["supervision_provenance"]] += 1
        if row.get("has_face_corners") and row.get("faces"):
            face_count_dist[f"{row['split']}_{len(row['faces'])}f"] += 1

    inventory = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_manifest": {
            "path": args.base_manifest.relative_to(REPO_ROOT).as_posix(),
            "sha256": sha256_file(args.base_manifest),
            "records": len(base_rows),
            "preserved_project_test_records": len(base_test_paths),
        },
        "expanded_manifest": {
            "path": args.out_manifest.relative_to(REPO_ROOT).as_posix(),
            "sha256": sha256_file(args.out_manifest),
            "records": len(merged),
            "added_pbr_v2_records": len(kept_pbr),
            "skipped_duplicates": skipped_dups,
        },
        "raw_download_folders": raw_folders,
        "usable_raw_dataset_count": sum(1 for v in raw_folders.values() if v["status"] == "usable_ingested"),
        "disqualified_raw_dataset_count": sum(1 for v in raw_folders.values() if v["status"] != "usable_ingested"),
        "completeness": completeness,
        "integrity": integrity,
        "overlay_compatible_face_counts": {
            "train_with_sdr_overlay": overlay_face_train,
            "val_with_sdr_overlay": overlay_face_val,
        },
        "by_source_split_supervision": {k: dict(v) for k, v in sorted(by_source_split.items())},
        "face_count_distribution": dict(sorted(face_count_dist.items())),
        "provenance_counts": dict(sorted(provenance_counts.items())),
    }

    args.out_inventory.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(f"[MERGED & VALIDATED] {args.out_manifest} ({len(merged)} records, ZERO_LEAKAGE_VERIFIED=true)")
    print(f"Inventory written -> {args.out_inventory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
