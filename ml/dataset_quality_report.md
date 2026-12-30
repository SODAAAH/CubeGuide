# CubeGuide Phase 2 — Dataset Quality & Visual QA Report (Post-Remediation)

**Regenerated (UTC):** `2026-12-30` *(pre-remediation manifests backed up to `ml/artifacts/backup_pre_remediation/`)*  
**Source Statistics:** [`dataset_statistics.json`](dataset_statistics.json)  
**Anti-Leakage Proof:** **`PASSED`** (`0` `group_id`, `SHA-256`, positive hex `dHash`, BOP scene, and original-stem overlaps across `train`/`val`/`test`; `11` distinct-SHA flat procedural negative monotone `dHash` collisions explicitly disclosed).

---

## 1. Exact Counts (Real vs Synthetic vs Hard Negative Strictly Separated)

| Category | Exact Count | Notes |
| :--- | :---: | :--- |
| **Total Unique Retained Images** | **`19,485`** | Increased from `18,750` after stopping cross-stem near-dup drops and atomically grouping burst/sequential real frames |
| **Unique REAL Images (Total)** | **`12,376`** | Broken down honestly below |
| ├─ Real **In-The-Wild** Photos | **`2,379`** | `kaggle_aryan7004` (`988`), `gh_phonght32` (`801`), `wikimedia_commons` (`250`), `hf_seandavidreed` (`197`), `gh_itsyuimorii` (`95`), `kaggle_sank3t` (`48`) |
| └─ Real **Studio Cutout** Photos | **`9,997`** | `kaggle_bjoernjostein` (single black-body cube on pure-black background; pinned 100% in `train`; capped at `16%` per balanced epoch) |
| **Unique SYNTHETIC PBR Images** | **`5,609`** | `hf_liujingyuan_test` (100% synthetic 3D PBR renders; `4` within-scene near-dups dropped; `0` cross-scene leaks) |
| **Unique SYNTHETIC Procedural Cubes** | **`1,200`** | `synthetic_procedural` (exact 3D projections, real hex `dHash` computed) |
| **Verified Hard Negatives (No Cube)** | **`300`** | `synthetic_procedural_neg` (`is_negative = true`; **100% procedural, `0` real hard negatives**) |

> **Honesty Highlight:** Real **in-the-wild** photos = **`2,379`** (`1,686` with valid cube bbox, `693` unlabeled unknown, **`0`** with 4-corner perspective labels). Real **hard negatives** = **`0`**. All `6,809` 4-corner images and all `300` verified hard negatives are synthetic/procedural.

---

## 2. Usability Breakdown by Task (Zero Fabricated Corners or Negatives)

| Supervision Task | Usable Images | Exact Sources |
| :--- | :---: | :--- |
| **Cube Bounding Box (`has_cube_bbox`)** | **`18,492`** | `kaggle_bjoernjostein` (`9,997`), `hf_liujingyuan_test` (`5,609`), `synthetic_procedural` (`1,200`), `kaggle_aryan7004` (`986`), `gh_phonght32` (`408` single-cube), `hf_seandavidreed` (`197`), `gh_itsyuimorii` (`95`) |
| **Exact 4-Corner Perspective Faces (`has_face_corners`)** | **`6,809`** | `hf_liujingyuan_test` (`5,609`, `13,196` faces), `synthetic_procedural` (`1,200`, `1,740` faces). **`0` real images.** |
| **Sticker Color Labels (`has_sticker_labels`)** | **`7,101`** | `hf_liujingyuan_test` (`5,609`), `synthetic_procedural` (`1,200`), `hf_seandavidreed` (`197`), `gh_itsyuimorii` (`95`) |
| **Unlabeled Unknown Real (`unlabeled_unknown`, `is_negative=false`)** | **`693`** | `gh_phonght32` (`393` multi-cube), `wikimedia_commons` (`250`, mixed/noisy), `kaggle_sank3t` (`48`), **`kaggle_aryan7004` (`2` missing boxes)** *(attribution corrected: `gh_itsyuimorii` has `95/95` valid bboxes, `0` missing)* |
| **Verified Hard Negatives (`is_negative=true`)** | **`300`** | `synthetic_procedural_neg` ONLY (`200` train / `50` val / `50` test) |

---

## 3. Rejected Entries & Exact Reasons (`8,124` Total)

| Rejection Reason | Count | Details |
| :--- | :---: | :--- |
| `disqualified_2d_diagram_not_photo:kaggle_pedrogazevedo27` | **`6,816`** | Flat synthetic 2D/isometric vector diagrams |
| `disqualified_2x2_cube_not_3x3:gh_tik0` | **`519`** | Physical 2×2 puzzle in robotic rig |
| `exact_duplicate` | **`405`** | Identical SHA-256 |
| `near_duplicate` | **`384`** | Within-scene BOP / same-stem redundant frames only (cross-stem real near-dups kept and grouped atomically instead of deleted) |

---

## 4. Regenerated Split Distribution (`train` / `val` / `test`)

| Split | Real ITW (Labeled / Unlabeled) | Studio Cutout | Synthetic PBR | Procedural Cubes | Verified Hard Negs | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | `1,607` (`1,134` / `473`) | `9,997` | `3,746` (`000055–000058`) | `760` | `200` | **`16,310`** |
| **`val`** | `370` (`267` / `103`) | `0` | `978` (`000059` only) | `200` | `50` | **`1,598`** |
| **`test`** | `402` (`285` / `117`) | `0` | `885` (`000060` only) | `240` | `50` | **`1,577`** |

- **`hf_liujingyuan_test`** scenes strictly isolated: `000055` (`915`), `000056` (`938`), `000057` (`912`), `000058` (`981`) in `train`; `000059` (`978`) in `val`; `000060` (`885`) in `test`.
- **`hf_seandavidreed`** stems strictly isolated: `0` split stems (`IMG_1449_png`, `IMG_1453_png`, `IMG_1457_png` all atomically in `test`).
- **`test` 5 evaluation slices**: `real_positive_labeled=285`, `real_unlabeled_excluded=117`, `synthetic_pbr_positive=885`, `synthetic_procedural_positive=240`, `verified_hard_negatives=50`.

---

## 5. Independent Visual QA Summary (`ml/artifacts/contact_sheets/`)

- **`bop_4corner_projections_qa.jpg`:** `PASS (16/16)` pixel-tight author `cube_color.json` quad hulls, BGR decoded; 100% synthetic PBR.
- **`bbox_annotations_qa.jpg`:** `PASS (16/16)` single-cube yellow bboxes (multi-cube `gh_phonght32` tagged `unlabeled_unknown`).
- **`sticker_polygons_qa.jpg`:** `PARTIAL PASS` — `gh_itsyuimorii` clean; `hf_seandavidreed` had `3/13` steep-angle scrambled polygon misalignments.
- **`synthetic_procedural_qa.jpg`:** `PASS (16/16)` exact 3D vertex/face/bbox alignment (flat-background realism limits noted).
- **`wikimedia_samples_qa.jpg`:** Noisy (`~25–31%` non-3×3/unrelated); safely tagged `unlabeled_unknown` with `is_negative=false` and excluded from both positive and negative loss/evaluation.
