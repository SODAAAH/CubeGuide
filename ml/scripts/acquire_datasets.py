#!/usr/bin/env python3
"""
CubeGuide Phase 2 — Automated Legal Dataset Acquisition Script
==============================================================

Downloads ONLY verified permissively licensed public Rubik's Cube datasets
(CC0 / Public Domain, MIT, Apache-2.0, CC BY 4.0 / CC BY-SA 4.0) with strict
provenance logging, SHA-256 verification, and persistent caching under
`ml/raw_downloads/`.

Respects all access controls:
  - Never bypasses logins, CAPTCHAs, or HTTP 403/401 restrictions.
  - Roboflow Universe candidates are ONLY accessed via official API when
    `ROBOFLOW_API_KEY` is explicitly provided by the user.
  - Non-commercial (`CC BY-NC-*`), `© Original Authors`, and `Unknown` license
    datasets are recorded in `EXCLUDED_SOURCES` and NEVER downloaded.

Usage:
  python ml/scripts/acquire_datasets.py
  python ml/scripts/acquire_datasets.py --only kaggle_aryan7004,gh_phonght32
  python ml/scripts/acquire_datasets.py --include-hf-pbr   # Colab-only (15.46 GB)
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import sys
import zipfile
from typing import Any, Dict, List, Optional

import httpx

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
ML_ROOT = REPO_ROOT / "ml"
RAW_DIR = ML_ROOT / "raw_downloads"
MANIFEST_OUT = RAW_DIR / "acquisition_manifest.json"
USER_AGENT = "CubeGuide-DatasetPipeline/2.0 (https://github.com/SODAAAH/CubeGuide)"

# ---------------------------------------------------------------------------
# Tier 1 — Verified Permissive Public Sources (no API key required)
# ---------------------------------------------------------------------------
TIER1_SOURCES: List[Dict[str, Any]] = [
    {
        "id": "kaggle_aryan7004",
        "kind": "kaggle_zip",
        "ref": "aryan7004/rubiks-cube-face-dataset",
        "url": "https://www.kaggle.com/api/v1/datasets/download/aryan7004/rubiks-cube-face-dataset",
        "source_page": "https://www.kaggle.com/datasets/aryan7004/rubiks-cube-face-dataset",
        "license": "CC0: Public Domain",
        "commercial_ok": True,
        "expected_mb": 610.0,
        "domain_hint": "real",
        "notes": "Rubik's Cube face images + YOLOv8 annotations (check exact layout after extract).",
    },
    {
        "id": "kaggle_bjoernjostein",
        "kind": "kaggle_zip",
        "ref": "bjoernjostein/rubix-cube",
        "url": "https://www.kaggle.com/api/v1/datasets/download/bjoernjostein/rubix-cube",
        "source_page": "https://www.kaggle.com/datasets/bjoernjostein/rubix-cube",
        "license": "CC0: Public Domain",
        "commercial_ok": True,
        "expected_mb": 96.1,
        "domain_hint": "unknown_inspect",
        "notes": "512x512 RGB Rubik's Cube images with xRot orientation labels (inspect real vs rendered).",
    },
    {
        "id": "kaggle_sank3t",
        "kind": "kaggle_zip",
        "ref": "sank3t/rubiks-cube",
        "url": "https://www.kaggle.com/api/v1/datasets/download/sank3t/rubiks-cube",
        "source_page": "https://www.kaggle.com/datasets/sank3t/rubiks-cube",
        "license": "CC0: Public Domain",
        "commercial_ok": True,
        "expected_mb": 22.5,
        "domain_hint": "real",
        "notes": "Personal real Rubik's Cube photographs.",
    },
    {
        "id": "kaggle_pedrogazevedo27",
        "kind": "kaggle_zip",
        "ref": "pedrogazevedo27/rubiks-cube-all-pll-combinations",
        "url": "https://www.kaggle.com/api/v1/datasets/download/pedrogazevedo27/rubiks-cube-all-pll-combinations",
        "source_page": "https://www.kaggle.com/datasets/pedrogazevedo27/rubiks-cube-all-pll-combinations",
        "license": "MIT",
        "commercial_ok": True,
        "expected_mb": 34.9,
        "domain_hint": "unknown_inspect",
        "notes": "PLL combination images + CSV (must visually verify real photos vs rendered diagrams).",
    },
    {
        "id": "gh_phonght32",
        "kind": "github_zip",
        "repo": "phonght32/yoloV2-detectRubik",
        "source_page": "https://github.com/phonght32/yoloV2-detectRubik",
        "license": "MIT",
        "commercial_ok": True,
        "expected_mb": 134.0,
        "domain_hint": "real",
        "notes": "1,202 real Rubik's Cube images + BBoxLabelTool annotations (exclude .weights file).",
    },
    {
        "id": "gh_tik0",
        "kind": "github_zip",
        "repo": "tik0/rubiks-dataset",
        "source_page": "https://github.com/tik0/rubiks-dataset",
        "license": "MIT",
        "commercial_ok": True,
        "expected_mb": 178.0,
        "domain_hint": "real",
        "notes": "519 real robot-arm multi-view photographs of a Rubik's Cube (unlabeled).",
    },
    {
        "id": "gh_itsyuimorii",
        "kind": "github_tree_dataset",
        "repo": "itsyuimorii/model-rubik-cube-recognition-with-tensorflow.js-retinanet",
        "source_page": "https://github.com/itsyuimorii/model-rubik-cube-recognition-with-tensorflow.js-retinanet",
        "license": "MIT",
        "commercial_ok": True,
        "expected_mb": 40.0,
        "domain_hint": "real",
        "notes": "Downloads ONLY images/annotations via GitHub API (skips 1.3 GB model weight binaries).",
    },
    {
        "id": "hf_seandavidreed",
        "kind": "hf_repo_files",
        "repo": "seandavidreed/rubiks_cube_segmentation",
        "source_page": "https://huggingface.co/datasets/seandavidreed/rubiks_cube_segmentation",
        "license": "Apache-2.0 / upstream CC BY 4.0",
        "commercial_ok": True,
        "expected_mb": 25.0,
        "domain_hint": "real",
        "notes": "197 images with per-sticker polygon segmentation labels (162 color+position classes).",
    },
    {
        "id": "hf_liujingyuan_test",
        "kind": "hf_selected_files",
        "repo": "liujingyuan/rubiks_cube_pose_color",
        "files": ["camera.json", "models.zip", "test.zip"],
        "source_page": "https://huggingface.co/datasets/liujingyuan/rubiks_cube_pose_color",
        "license": "Apache-2.0",
        "commercial_ok": True,
        "expected_mb": 1761.0,
        "domain_hint": "unknown_inspect",
        "notes": "BOP 6D pose + mask_visib + cube_color.json across 6 scenes (5,993 frames). Inspect real vs PBR!",
    },
    {
        "id": "wikimedia_commons",
        "kind": "wikimedia",
        "category": "Category:Rubik's_Cube",
        "max_files": 250,
        "source_page": "https://commons.wikimedia.org/wiki/Category:Rubik%27s_Cube",
        "license": "CC0 / CC BY / CC BY-SA (per-file verified)",
        "commercial_ok": True,
        "expected_mb": 45.0,
        "domain_hint": "real",
        "notes": "Per-file license verified via MediaWiki extmetadata; NC/ND/Fair-use strictly excluded.",
    },
]

# Optional huge PBR archive (15.46 GB) — Colab only via --include-hf-pbr
HF_PBR_SOURCE: Dict[str, Any] = {
    "id": "hf_liujingyuan_pbr",
    "kind": "hf_selected_files",
    "repo": "liujingyuan/rubiks_cube_pose_color",
    "files": ["camera.json", "models.zip", "train_pbr.zip"],
    "source_page": "https://huggingface.co/datasets/liujingyuan/rubiks_cube_pose_color",
    "license": "Apache-2.0",
    "commercial_ok": True,
    "expected_mb": 15830.0,
    "domain_hint": "synthetic_pbr",
    "notes": "Large synthetic PBR BOP training archive (enable on Google Colab only).",
}

# ---------------------------------------------------------------------------
# Tier 2 — Roboflow Universe Candidates (require official ROBOFLOW_API_KEY)
# ---------------------------------------------------------------------------
ROBOFLOW_CANDIDATES: List[Dict[str, str]] = [
    {"workspace": "rubiks-cube", "project": "rubik-s-cube-za7vo", "url": "https://universe.roboflow.com/rubiks-cube/rubik-s-cube-za7vo"},
    {"workspace": "objectdetection-uatgh", "project": "rubik-s-cube-vlskj", "url": "https://universe.roboflow.com/objectdetection-uatgh/rubik-s-cube-vlskj"},
    {"workspace": "pavitras-workspace-eyov4", "project": "rubik-s-cube-solver-gkn6v", "url": "https://universe.roboflow.com/pavitras-workspace-eyov4/rubik-s-cube-solver-gkn6v"},
    {"workspace": "dhyan-thacker", "project": "rubik-s-cube-colors", "url": "https://universe.roboflow.com/dhyan-thacker/rubik-s-cube-colors"},
    {"workspace": "rubik", "project": "rubik-bxuvb", "url": "https://universe.roboflow.com/rubik/rubik-bxuvb"},
    {"workspace": "lazycube", "project": "lazycube", "url": "https://universe.roboflow.com/lazycube/lazycube"},
    {"workspace": "yumi-k2bdp", "project": "rubik-s-cube-faces", "url": "https://universe.roboflow.com/yumi-k2bdp/rubik-s-cube-faces"},
    {"workspace": "cone-detect", "project": "cube-zjehs", "url": "https://universe.roboflow.com/cone-detect/cube-zjehs"},
    {"workspace": "swollens-workshop", "project": "rubik-cube-v3-f63cm", "url": "https://universe.roboflow.com/swollens-workshop/rubik-cube-v3-f63cm"},
    {"workspace": "evan-thompson-adikr", "project": "rubik-s", "url": "https://universe.roboflow.com/evan-thompson-adikr/rubik-s"},
    {"workspace": "visco", "project": "rubik-pbtpv", "url": "https://universe.roboflow.com/visco/rubik-pbtpv"},
    {"workspace": "cubes-qa6lv", "project": "cubes-top-corner-detection", "url": "https://universe.roboflow.com/cubes-qa6lv/cubes-top-corner-detection"},
    {"workspace": "rubiks", "project": "face-cube-rubik-6a7bk", "url": "https://universe.roboflow.com/rubiks/face-cube-rubik-6a7bk"},
    {"workspace": "db-1ce3a", "project": "selected-k2nci", "url": "https://universe.roboflow.com/db-1ce3a/selected-k2nci"},
    {"workspace": "rubrik", "project": "rubric-cube-corners", "url": "https://universe.roboflow.com/rubrik/rubric-cube-corners"},
    {"workspace": "coco-test-9iklr", "project": "rubik-cube-last", "url": "https://universe.roboflow.com/coco-test-9iklr/rubik-cube-last"},
]

# ---------------------------------------------------------------------------
# Tier 3 — Explicitly Excluded Sources (license incompatible / unknown)
# ---------------------------------------------------------------------------
EXCLUDED_SOURCES: List[Dict[str, str]] = [
    {"id": "kaggle_radac98_random_rubik", "url": "https://www.kaggle.com/datasets/radac98/random-rubik", "license": "CC BY-NC-SA 4.0", "reason": "Non-Commercial restriction incompatible with commercial release"},
    {"id": "kaggle_harinimkumar_1m", "url": "https://www.kaggle.com/datasets/harinimkumar/1-million-rubiks-cube-scrambles-33-cube", "license": "CC BY-NC-SA 4.0", "reason": "Non-Commercial + tabular scrambles (no images)"},
    {"id": "kaggle_ishaparanjpe_flags", "url": "https://www.kaggle.com/datasets/ishaparanjpe/rubiks-cube-patternsflags-multiclass-images", "license": "Data files © Original Authors", "reason": "No redistribution or commercial ML training license"},
    {"id": "kaggle_sebastianponce_faces", "url": "https://www.kaggle.com/datasets/sebastianponce/rubiks-cubes-faces", "license": "Database: Open DB, Contents: © Original Authors", "reason": "Image contents copyrighted by original authors"},
    {"id": "kaggle_vasimkhan_rubikscube", "url": "https://www.kaggle.com/datasets/vasimkhan/rubikscube", "license": "Unknown", "reason": "Missing license declaration (4.4 GB)"},
    {"id": "kaggle_pawan824_wca", "url": "https://www.kaggle.com/datasets/pawan824/rubiks-cube-wca", "license": "Unknown", "reason": "Missing license declaration"},
    {"id": "hf_programmergnome", "url": "https://huggingface.co/ProgrammerGnome", "license": "None declared", "reason": "No license tag or model card license"},
    {"id": "hf_dannicholls_cube_faces", "url": "https://huggingface.co/datasets/DanNicholls/cube-faces", "license": "None declared", "reason": "No license declared"},
    {"id": "gh_chail34_rubikcubear", "url": "https://github.com/Chail34/RubikCube-AR", "license": "None declared", "reason": "No LICENSE file in repository"},
    {"id": "gh_jakov_markic", "url": "https://github.com/Jakov-Markic/rubik_training", "license": "None declared", "reason": "No LICENSE file in repository"},
    {"id": "gh_ngoquangphuc", "url": "https://github.com/ngoquangphuc29306/yolo-rubik-detect", "license": "None declared", "reason": "No LICENSE file in repository"},
    {"id": "gh_cubelabsnz_cubecv", "url": "https://github.com/CubeLabsNZ/CubeCV", "license": "None declared", "reason": "No LICENSE file in repository"},
    {"id": "gh_hemant_mulchandani", "url": "https://github.com/Hemant-Mulchandani/Rubiks-Cube-Face-Detection-Model", "license": "None declared", "reason": "No LICENSE file in repository"},
]

ALLOWED_WIKI_LICENSE_RE = re.compile(
    r"^(CC0|Public domain|PDM|CC[- ]BY(?:[- ]SA)?\s+(?:1\.0|2\.0|2\.5|3\.0|4\.0))$",
    re.I,
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stream_download(client: httpx.Client, url: str, dest: pathlib.Path, skip_if_exists: bool = True) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if skip_if_exists and dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    tmp = dest.with_suffix(dest.suffix + ".part")
    total = 0
    with client.stream("GET", url) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)
                total += len(chunk)
    tmp.replace(dest)
    return total


def safe_extract_zip(zip_path: pathlib.Path, dest_dir: pathlib.Path, skip_exts: tuple = (".weights", ".pt", ".onnx", ".pb")) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            low = info.filename.lower()
            if any(low.endswith(ext) for ext in skip_exts):
                continue
            # Prevent zip-slip path traversal
            target = (dest_dir / info.filename).resolve()
            if not str(target).startswith(str(dest_root)):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as out:
                while True:
                    buf = src.read(1024 * 256)
                    if not buf:
                        break
                    out.write(buf)
            count += 1
    return count


def count_images(root: pathlib.Path) -> int:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def acquire_kaggle_zip(client: httpx.Client, src: Dict[str, Any], out_dir: pathlib.Path) -> Dict[str, Any]:
    zip_path = out_dir / "archive.zip"
    extract_dir = out_dir / "extracted"
    stream_download(client, src["url"], zip_path)
    n_files = safe_extract_zip(zip_path, extract_dir)
    n_imgs = count_images(extract_dir)
    return {
        "status": "DOWNLOADED",
        "archive_bytes": zip_path.stat().st_size,
        "archive_sha256": sha256_file(zip_path),
        "extracted_files": n_files,
        "raw_image_count": n_imgs,
    }


def acquire_github_zip(client: httpx.Client, src: Dict[str, Any], out_dir: pathlib.Path) -> Dict[str, Any]:
    repo = src["repo"]
    meta = client.get(f"https://api.github.com/repos/{repo}")
    meta.raise_for_status()
    mj = meta.json()
    branch = mj.get("default_branch", "main")
    spdx = (mj.get("license") or {}).get("spdx_id", "UNKNOWN")
    if spdx not in ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0", "Unlicense"):
        return {"status": "SKIPPED_LICENSE", "detected_license": spdx}
    zip_url = f"https://github.com/{repo}/archive/refs/heads/{branch}.zip"
    zip_path = out_dir / f"{branch}.zip"
    extract_dir = out_dir / "extracted"
    stream_download(client, zip_url, zip_path)
    n_files = safe_extract_zip(zip_path, extract_dir)
    n_imgs = count_images(extract_dir)
    return {
        "status": "DOWNLOADED",
        "branch": branch,
        "verified_spdx": spdx,
        "archive_bytes": zip_path.stat().st_size,
        "archive_sha256": sha256_file(zip_path),
        "extracted_files": n_files,
        "raw_image_count": n_imgs,
    }


def acquire_github_tree_dataset(client: httpx.Client, src: Dict[str, Any], out_dir: pathlib.Path) -> Dict[str, Any]:
    repo = src["repo"]
    meta = client.get(f"https://api.github.com/repos/{repo}")
    meta.raise_for_status()
    mj = meta.json()
    branch = mj.get("default_branch", "main")
    spdx = (mj.get("license") or {}).get("spdx_id", "UNKNOWN")
    if spdx not in ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0"):
        return {"status": "SKIPPED_LICENSE", "detected_license": spdx}
    tree_r = client.get(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1")
    tree_r.raise_for_status()
    exts = (".jpg", ".jpeg", ".png", ".xml", ".json", ".txt", ".csv", ".yaml")
    extract_dir = out_dir / "extracted"
    dl_count = 0
    total_bytes = 0
    for item in tree_r.json().get("tree", []):
        if item.get("type") != "blob":
            continue
        p = item["path"]
        low = p.lower()
        if not low.endswith(exts):
            continue
        if "node_modules/" in low or "model/" in low or "weights/" in low:
            continue
        url = f"https://raw.githubusercontent.com/{repo}/{branch}/{p}"
        dest = extract_dir / p
        total_bytes += stream_download(client, url, dest)
        dl_count += 1
    return {
        "status": "DOWNLOADED",
        "branch": branch,
        "verified_spdx": spdx,
        "total_bytes": total_bytes,
        "extracted_files": dl_count,
        "raw_image_count": count_images(extract_dir),
    }


def acquire_hf_repo_files(client: httpx.Client, src: Dict[str, Any], out_dir: pathlib.Path) -> Dict[str, Any]:
    repo = src["repo"]
    extract_dir = out_dir / "extracted"
    files_to_get: List[str] = []

    def walk(sub: str = "") -> None:
        url = f"https://huggingface.co/api/datasets/{repo}/tree/main" + (f"/{sub}" if sub else "")
        r = client.get(url)
        r.raise_for_status()
        for entry in r.json():
            et = entry.get("type")
            ep = entry.get("path", "")
            if et == "directory":
                walk(ep)
            elif et == "file" and not ep.endswith(".gitattributes"):
                files_to_get.append(ep)

    import concurrent.futures

    walk("")
    total_bytes = 0
    def _dl(rel: str) -> int:
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rel}"
        with httpx.Client(timeout=httpx.Timeout(connect=20.0, read=120.0, write=60.0, pool=30.0), follow_redirects=True, headers={"User-Agent": USER_AGENT}) as c:
            return stream_download(c, url, extract_dir / rel, skip_if_exists=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for sz in ex.map(_dl, files_to_get):
            total_bytes += sz
    return {
        "status": "DOWNLOADED",
        "total_bytes": total_bytes,
        "extracted_files": len(files_to_get),
        "raw_image_count": count_images(extract_dir),
    }


def acquire_hf_selected_files(client: httpx.Client, src: Dict[str, Any], out_dir: pathlib.Path) -> Dict[str, Any]:
    repo = src["repo"]
    extract_dir = out_dir / "extracted"
    total_bytes = 0
    extracted = 0
    file_hashes: Dict[str, str] = {}
    for rel in src["files"]:
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rel}"
        dest = out_dir / rel
        sz = stream_download(client, url, dest)
        total_bytes += sz
        file_hashes[rel] = sha256_file(dest)
        if rel.endswith(".zip"):
            extracted += safe_extract_zip(dest, extract_dir / pathlib.Path(rel).stem)
        else:
            extract_dir.mkdir(parents=True, exist_ok=True)
            (extract_dir / rel).write_bytes(dest.read_bytes())
            extracted += 1
    return {
        "status": "DOWNLOADED",
        "total_bytes": total_bytes,
        "file_sha256": file_hashes,
        "extracted_files": extracted,
        "raw_image_count": count_images(extract_dir),
    }


def acquire_wikimedia(client: httpx.Client, src: Dict[str, Any], out_dir: pathlib.Path) -> Dict[str, Any]:
    api = "https://commons.wikimedia.org/w/api.php"
    extract_dir = out_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    max_files = int(src.get("max_files", 250))
    categories = [src["category"], "Category:Rubik's_Cube_3x3x3", "Category:Speedcubing", "Category:Scrambled_Rubik's_Cubes"]

    titles: List[str] = []
    seen_titles = set()
    for cat in categories:
        cm_cont = None
        while len(titles) < max_files * 2:
            params: Dict[str, Any] = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmtype": "file",
                "cmlimit": 100,
                "format": "json",
            }
            if cm_cont:
                params["cmcontinue"] = cm_cont
            r = client.get(api, params=params)
            if r.status_code != 200:
                break
            j = r.json()
            for m in j.get("query", {}).get("categorymembers", []):
                t = m.get("title", "")
                if t not in seen_titles and t.lower().endswith((".jpg", ".jpeg", ".png")):
                    seen_titles.add(t)
                    titles.append(t)
            cm_cont = (j.get("continue") or {}).get("cmcontinue")
            if not cm_cont:
                break

    accepted: List[Dict[str, str]] = []
    rejected_lic = 0
    total_bytes = 0
    for i in range(0, len(titles), 25):
        if len(accepted) >= max_files:
            break
        batch = titles[i : i + 25]
        r = client.get(
            api,
            params={
                "action": "query",
                "titles": "|".join(batch),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": 800,
                "format": "json",
            },
        )
        if r.status_code != 200:
            continue
        pages = (r.json().get("query") or {}).get("pages") or {}
        for _, pg in pages.items():
            if len(accepted) >= max_files:
                break
            ii_list = pg.get("imageinfo") or []
            if not ii_list:
                continue
            ii = ii_list[0]
            meta = ii.get("extmetadata") or {}
            lic_short = re.sub(r"<[^>]+>", "", (meta.get("LicenseShortName") or {}).get("value", "")).strip()
            if not ALLOWED_WIKI_LICENSE_RE.match(lic_short):
                rejected_lic += 1
                continue
            if ii.get("width", 0) < 256 or ii.get("height", 0) < 256:
                continue
            dl_url = ii.get("thumburl") or ii.get("url")
            if not dl_url:
                continue
            slug = hashlib.sha1(pg.get("title", "").encode("utf-8")).hexdigest()[:12]
            ext = ".png" if dl_url.lower().split("?")[0].endswith(".png") else ".jpg"
            dest = extract_dir / f"wiki_{slug}{ext}"
            try:
                sz = stream_download(client, dl_url, dest)
                total_bytes += sz
                artist = re.sub(r"<[^>]+>", "", (meta.get("Artist") or {}).get("value", "Unknown")).strip()[:120]
                accepted.append({
                    "file": dest.name,
                    "title": pg.get("title", ""),
                    "source_url": ii.get("descriptionurl", ""),
                    "license": lic_short,
                    "artist": artist,
                })
            except Exception:
                continue

    (out_dir / "wikimedia_attribution.json").write_text(json.dumps(accepted, indent=2), encoding="utf-8")
    return {
        "status": "DOWNLOADED",
        "total_bytes": total_bytes,
        "extracted_files": len(accepted),
        "raw_image_count": len(accepted),
        "rejected_license_count": rejected_lic,
    }


def check_roboflow_sources(api_key: Optional[str]) -> List[Dict[str, Any]]:
    results = []
    if not api_key:
        for cand in ROBOFLOW_CANDIDATES:
            results.append({
                **cand,
                "status": "BLOCKED_REQUIRES_API_KEY",
                "reason": "Roboflow Universe returns HTTP 403 to unauthenticated scripts; set ROBOFLOW_API_KEY in Colab Secrets to query official API and verify CC BY 4.0 license.",
            })
        return results

    try:
        from roboflow import Roboflow  # type: ignore
    except ImportError:
        for cand in ROBOFLOW_CANDIDATES:
            results.append({**cand, "status": "BLOCKED_MISSING_ROBOFLOW_PKG"})
        return results

    rf = Roboflow(api_key=api_key)
    for cand in ROBOFLOW_CANDIDATES:
        ws, proj = cand["workspace"], cand["project"]
        try:
            project = rf.workspace(ws).project(proj)
            lic = str(getattr(project, "license", "") or "")
            if not any(ok in lic.upper() for ok in ("CC BY", "CC0", "PUBLIC DOMAIN", "MIT")):
                results.append({**cand, "status": "SKIPPED_LICENSE", "license": lic})
                continue
            versions = project.versions()
            if not versions:
                results.append({**cand, "status": "NO_EXPORTED_VERSION", "license": lic})
                continue
            latest = versions[-1]
            dest = RAW_DIR / f"rf_{ws}_{proj}"
            latest.download("yolov8", location=str(dest), overwrite=False)
            results.append({
                **cand,
                "status": "DOWNLOADED",
                "license": lic,
                "version": getattr(latest, "version", None),
                "raw_image_count": count_images(dest),
            })
        except Exception as e:
            results.append({**cand, "status": "ERROR", "reason": str(e)[:160]})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire verified permissive Rubik's Cube datasets")
    parser.add_argument("--only", type=str, default="", help="Comma-separated source IDs")
    parser.add_argument("--include-hf-pbr", action="store_true", help="Also download 15.46 GB HF train_pbr.zip (Colab only)")
    parser.add_argument("--skip-roboflow", action="store_true", help="Skip checking Roboflow API key")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    selected = {s.strip() for s in args.only.split(",") if s.strip()}
    sources = list(TIER1_SOURCES)
    if args.include_hf_pbr:
        sources.append(HF_PBR_SOURCE)
    if selected:
        sources = [s for s in sources if s["id"] in selected]

    client = httpx.Client(
        timeout=httpx.Timeout(connect=20.0, read=120.0, write=60.0, pool=30.0),
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    )

    records: List[Dict[str, Any]] = []
    if MANIFEST_OUT.exists():
        prev = json.loads(MANIFEST_OUT.read_text(encoding="utf-8"))
        prev_by_id = {r["id"]: r for r in prev.get("tier1_sources", [])}
    else:
        prev_by_id = {}

    for src in sources:
        sid = src["id"]
        out_dir = RAW_DIR / sid
        done_marker = out_dir / ".done.json"
        if done_marker.exists():
            cached = json.loads(done_marker.read_text(encoding="utf-8"))
            print(f"[CACHED] {sid}: {cached.get('raw_image_count', 0)} images ({cached.get('status')})")
            prev_by_id[sid] = cached
            continue

        print(f"[FETCH]  {sid} ({src['license']}, ~{src['expected_mb']:.1f} MB) ...", flush=True)
        try:
            kind = src["kind"]
            if kind == "kaggle_zip":
                res = acquire_kaggle_zip(client, src, out_dir)
            elif kind == "github_zip":
                res = acquire_github_zip(client, src, out_dir)
            elif kind == "github_tree_dataset":
                res = acquire_github_tree_dataset(client, src, out_dir)
            elif kind == "hf_repo_files":
                res = acquire_hf_repo_files(client, src, out_dir)
            elif kind == "hf_selected_files":
                res = acquire_hf_selected_files(client, src, out_dir)
            elif kind == "wikimedia":
                res = acquire_wikimedia(client, src, out_dir)
            else:
                res = {"status": "UNKNOWN_KIND"}
        except Exception as e:
            res = {"status": "ERROR", "reason": str(e)[:240]}

        entry = {
            "id": sid,
            "source_page": src["source_page"],
            "license": src["license"],
            "commercial_ok": src["commercial_ok"],
            "domain_hint": src["domain_hint"],
            "notes": src["notes"],
            "acquired_at_utc": utc_now(),
            **res,
        }
        print(f"  -> {entry['status']} | raw_imgs={entry.get('raw_image_count', 0)} | files={entry.get('extracted_files', 0)}", flush=True)
        if entry["status"] == "DOWNLOADED":
            out_dir.mkdir(parents=True, exist_ok=True)
            done_marker.write_text(json.dumps(entry, indent=2), encoding="utf-8")
        prev_by_id[sid] = entry

    records = list(prev_by_id.values())
    rf_results = [] if args.skip_roboflow else check_roboflow_sources(os.environ.get("ROBOFLOW_API_KEY"))

    manifest = {
        "generated_at_utc": utc_now(),
        "tier1_sources": records,
        "tier2_roboflow_candidates": rf_results,
        "tier3_excluded_sources": EXCLUDED_SOURCES,
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_raw = sum(int(r.get("raw_image_count", 0)) for r in records if r.get("status") == "DOWNLOADED")
    print(f"\nSaved {MANIFEST_OUT} | Total raw images across downloaded Tier 1 sources: {total_raw}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
