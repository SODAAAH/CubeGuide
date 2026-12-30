#!/usr/bin/env python3
"""
Unit tests for CubeGuide Phase 2 ML Pipeline (runs locally without TensorFlow/GPU).
"""

import ast
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml"))
sys.path.insert(0, str(REPO_ROOT / "ml" / "scripts"))

from train_mobilenetv3_cube_keypoints import (  # noqa: E402
    FaceAnnotation,
    SampleRecord,
    compute_corner_nme,
    encode_batch_targets,
    group_split_anti_leakage,
    verify_zero_session_leakage,
)
from generate_synthetic_cubes import make_background, render_one_cube  # noqa: E402
import random  # noqa: E402


class TestMlPipeline(unittest.TestCase):
    def test_zero_leakage_grouped_split(self):
        recs = []
        for g in range(30):
            for f in range(5):
                recs.append(
                    SampleRecord(
                        image_path=f"img_{g}_{f}.jpg",
                        source_id="test",
                        domain="real",
                        split="train",
                        group_id=f"session_{g:02d}",
                        has_cube_bbox=True,
                        cube_bbox_norm=[0.2, 0.2, 0.8, 0.8],
                        has_face_corners=False,
                        has_sticker_labels=False,
                        faces=[],
                    )
                )
        splits = group_split_anti_leakage(recs, 0.70, 0.15)
        verify_zero_session_leakage(splits)
        total = sum(len(v) for v in splits.values())
        self.assertEqual(total, 150)
        self.assertGreater(len(splits["train"]), 70)
        self.assertGreater(len(splits["val"]), 5)
        self.assertGreater(len(splits["test"]), 5)

    def test_rotation_invariant_corner_nme(self):
        gt = [(0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.2, 0.6)]
        # Exact cyclic shift must have NME = 0.0
        shifted = gt[2:] + gt[:2]
        self.assertAlmostEqual(compute_corner_nme(shifted, gt), 0.0, places=6)
        # Small perturbation yields positive NME < 0.05
        pert = [(x + 0.01, y) for (x, y) in gt]
        nme = compute_corner_nme(pert, gt)
        self.assertGreater(nme, 0.0)
        self.assertLess(nme, 0.05)

    def test_procedural_synthetic_generator_geometry_and_negatives(self):
        rng = random.Random(123)
        np_rng = np.random.default_rng(123)
        for i in range(12):
            img, meta = render_one_cube(320, 320, i, rng, np_rng)
            self.assertEqual(img.size, (320, 320))
            self.assertTrue(meta["has_cube_bbox"])
            self.assertTrue(meta["has_face_corners"])
            self.assertGreaterEqual(len(meta["faces"]), 1)
            self.assertLessEqual(len(meta["faces"]), 3)
            for fa in meta["faces"]:
                self.assertEqual(len(fa["corners_norm"]), 4)
                self.assertEqual(len(fa["stickers_9"]), 9)
                self.assertGreaterEqual(fa["occlusion_score"], 0.0)
                self.assertLessEqual(fa["occlusion_score"], 1.0)
                for x, y in fa["corners_norm"]:
                    self.assertTrue(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)
        neg_img, bg_tag = make_background(320, 320, rng, np_rng)
        self.assertEqual(neg_img.size, (320, 320))
        self.assertTrue(len(bg_tag) > 0)

    def test_colab_notebook_valid_json_syntax_and_required_guards(self):
        nb_path = REPO_ROOT / "ml" / "CubeGuide_MobileNetV3_Colab_Training.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 15)

        full_text = []
        for idx, cell in enumerate(nb["cells"]):
            src = "".join(cell.get("source", []))
            full_text.append(src)
            if cell["cell_type"] == "code":
                # Strip Colab shell/magic lines before AST syntax validation
                # Also drop backslash-continued lines belonging to a Colab shell command
                kept_lines = []
                in_shell = False
                for ln in src.splitlines():
                    if in_shell or ln.lstrip().startswith(("!", "%")):
                        in_shell = ln.rstrip().endswith("\\")
                        continue
                    kept_lines.append(ln)
                cleaned = "\n".join(kept_lines)
                ast.parse(cleaned, filename=f"colab_cell_{idx}.py")

        joined = "\n".join(full_text)
        self.assertIn("detect_and_verify_accelerator", joined)
        self.assertIn("nvidia-smi", joined)
        self.assertIn("drive.mount", joined)
        self.assertIn("export_litert.py", joined)
        self.assertIn("evaluate_model.py", joined)
        self.assertIn("ALLOW_CPU_SMOKE_TEST", joined)

    def test_python_kotlin_contract_parity(self):
        cfg = json.loads((REPO_ROOT / "ml" / "config" / "mobilenetv3_small_320.json").read_text(encoding="utf-8"))
        kt = (
            REPO_ROOT / "app/src/main/kotlin/com/cubeguide/app/vision/hybrid/NeuralFaceKeypointDetector.kt"
        ).read_text(encoding="utf-8")
        self.assertEqual(cfg["input_size"], 320)
        self.assertEqual(cfg["max_faces"], 4)
        self.assertIn("const val STRIDE = 11", kt)
        self.assertIn(cfg["export"]["model_asset_path"], kt)
        gradle = (REPO_ROOT / "app/build.gradle.kts").read_text(encoding="utf-8")
        self.assertIn('noCompress += "tflite"', gradle)

    def test_encode_batch_targets_masks_bbox_only_and_weights_real_higher(self):
        real_bbox_only = SampleRecord(
            image_path="real_bbox.jpg",
            source_id="kaggle_aryan7004",
            domain="real",
            split="train",
            group_id="g1",
            has_cube_bbox=True,
            cube_bbox_norm=[0.2, 0.25, 0.7, 0.8],
            has_face_corners=False,
            has_sticker_labels=False,
            faces=[],
        )
        syn_corner = SampleRecord(
            image_path="syn_corner.jpg",
            source_id="synthetic_procedural",
            domain="synthetic_procedural",
            split="train",
            group_id="g2",
            has_cube_bbox=True,
            cube_bbox_norm=[0.1, 0.1, 0.9, 0.9],
            has_face_corners=True,
            has_sticker_labels=True,
            faces=[
                FaceAnnotation(
                    corners_norm=[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
                    occlusion_score=0.1,
                    center_color="green",
                    stickers_9=["white", "yellow", "red", "orange", "green", "blue", "white", "red", "unknown"],
                )
            ],
        )
        y_f, m_c, y_b, m_b, y_s, m_s, w_s = encode_batch_targets([real_bbox_only, syn_corner], max_faces=4, num_sticker_classes=7)
        self.assertEqual(y_f.shape, (2, 4, 11))
        self.assertEqual(y_b.shape, (2, 5))
        self.assertEqual(y_s.shape, (2, 4, 9))
        # Real image weighted 2x synthetic
        self.assertAlmostEqual(float(w_s[0]), 2.0)
        self.assertAlmostEqual(float(w_s[1]), 1.0)
        # Bbox-only real sample must NEVER fabricate corners or stickers
        self.assertEqual(float(m_c[0].sum()), 0.0)
        self.assertEqual(float(m_s[0].sum()), 0.0)
        self.assertEqual(float(m_b[0]), 1.0)
        # Corner + sticker synthetic sample activates slot 0
        self.assertEqual(float(m_c[1, 0]), 1.0)
        self.assertEqual(float(m_s[1, 0]), 1.0)
        self.assertEqual(int(y_s[1, 0, 8]), 6)  # unknown class id

    def test_extract_4_corners_from_9_sticker_quads_and_single_cube_filter(self):
        import clean_dedup_convert as cdc
        # Build a clean 3x3 grid of 9 unit-square sticker quads spanning [0..3] x [0..3]
        quads = []
        for r in range(3):
            for c in range(3):
                quads.append([[c, r], [c + 0.9, r], [c + 0.9, r + 0.9], [c, r + 0.9]])
        hull4 = cdc.extract_4_corners_from_9_quads(quads)
        self.assertIsNotNone(hull4)
        self.assertEqual(len(hull4), 4)
        self.assertTrue(cdc.is_convex_quad(hull4))
        xs = [p[0] for p in hull4]
        ys = [p[1] for p in hull4]
        self.assertAlmostEqual(min(xs), 0.0, places=5)
        self.assertAlmostEqual(max(xs), 2.9, places=5)
        self.assertAlmostEqual(min(ys), 0.0, places=5)
        self.assertAlmostEqual(max(ys), 2.9, places=5)


class TestPhase2Remediation(unittest.TestCase):
    """Regression tests for NO-GO audit blockers #1-#8 (pure Python/NumPy)."""

    def _make_rec(
        self,
        *,
        image_path: str,
        source_id: str,
        domain: str = "real",
        split: str = "train",
        group_id: str = "g0",
        has_cube_bbox: bool = False,
        cube_bbox_norm=None,
        has_face_corners: bool = False,
        has_sticker_labels: bool = False,
        faces=None,
        is_negative: bool = False,
        background_tag: str = "mixed_real",
        sha256: str = "",
        dhash: str = "",
    ):
        return SampleRecord(
            image_path=image_path,
            source_id=source_id,
            domain=domain,
            split=split,
            group_id=group_id,
            has_cube_bbox=has_cube_bbox,
            cube_bbox_norm=cube_bbox_norm,
            has_face_corners=has_face_corners,
            has_sticker_labels=has_sticker_labels,
            faces=faces or [],
            background_tag=background_tag,
            is_negative=is_negative,
            sha256=sha256,
            dhash=dhash,
        )

    def test_fix1_supervision_masks_separate_hard_neg_unlabeled_bbox_and_corners(self):
        from train_mobilenetv3_cube_keypoints import (
            compute_masked_losses_np,
            encode_batch_targets_with_masks,
        )

        cfg = json.loads((REPO_ROOT / "ml" / "config" / "mobilenetv3_small_320.json").read_text(encoding="utf-8"))
        hard_neg = self._make_rec(
            image_path="neg.png",
            source_id="synthetic_procedural_neg",
            domain="synthetic_procedural",
            is_negative=True,
            background_tag="wall",
        )
        unlabeled_real = self._make_rec(
            image_path="wiki_unlabeled.jpg",
            source_id="wikimedia_commons",
            domain="real",
            is_negative=False,
            background_tag="wikimedia_in_the_wild",
        )
        bbox_only_real = self._make_rec(
            image_path="aryan.jpg",
            source_id="kaggle_aryan7004",
            domain="real",
            has_cube_bbox=True,
            cube_bbox_norm=[0.2, 0.2, 0.7, 0.7],
            background_tag="cluttered_desk",
        )
        corner_syn = self._make_rec(
            image_path="bop.jpg",
            source_id="hf_liujingyuan_test",
            domain="synthetic_pbr",
            has_cube_bbox=True,
            cube_bbox_norm=[0.1, 0.1, 0.9, 0.9],
            has_face_corners=True,
            has_sticker_labels=True,
            faces=[
                FaceAnnotation(
                    corners_norm=[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
                    occlusion_score=0.2,
                    center_color="blue",
                    stickers_9=["blue"] * 9,
                )
            ],
        )

        targets = encode_batch_targets_with_masks(
            [hard_neg, unlabeled_real, bbox_only_real, corner_syn],
            max_faces=4,
            num_sticker_classes=7,
            cfg=cfg,
        )
        y_f, m_c, y_b, m_b, y_s, m_s, w_s, m_cube_cls, m_face_cls = targets

        # Verified hard neg supervises negative presence only
        self.assertEqual(float(m_cube_cls[0]), 1.0)
        self.assertEqual(float(m_face_cls[0]), 1.0)
        self.assertEqual(float(y_b[0, 0]), 0.0)
        self.assertEqual(float(m_b[0]), 0.0)
        self.assertEqual(float(m_c[0].sum()), 0.0)

        # Unlabeled real cube contributes ZERO fabricated negative supervision
        self.assertEqual(float(m_cube_cls[1]), 0.0)
        self.assertEqual(float(m_face_cls[1]), 0.0)
        self.assertEqual(float(m_b[1]), 0.0)
        self.assertEqual(float(m_c[1].sum()), 0.0)
        self.assertEqual(float(m_s[1].sum()), 0.0)

        # Bbox-only real positive supervises cube bbox + cube presence ONLY
        self.assertEqual(float(m_cube_cls[2]), 1.0)
        self.assertEqual(float(m_b[2]), 1.0)
        self.assertEqual(float(m_face_cls[2]), 0.0)
        self.assertEqual(float(m_c[2].sum()), 0.0)

        # 4-corner synthetic supervises face, corners, bbox, and stickers
        self.assertEqual(float(m_cube_cls[3]), 1.0)
        self.assertEqual(float(m_face_cls[3]), 1.0)
        self.assertEqual(float(m_c[3, 0]), 1.0)
        self.assertEqual(float(m_s[3, 0]), 1.0)

        # Verify pure-NumPy loss: unlabeled real sample yields strictly 0 loss even if model predicts cube=1, face=1!
        p_faces = np.full((1, 4, 11), 0.99, dtype=np.float32)
        p_bbox = np.full((1, 5), 0.99, dtype=np.float32)
        p_stk = np.zeros((1, 4, 9, 7), dtype=np.float32)
        unl_t = encode_batch_targets_with_masks([unlabeled_real], 4, 7, cfg)
        unl_loss = compute_masked_losses_np(p_faces, p_bbox, p_stk, unl_t, cfg["loss_weights"])
        self.assertEqual(unl_loss["total_loss"], 0.0)
        self.assertEqual(unl_loss["face_loss"], 0.0)

        neg_t = encode_batch_targets_with_masks([hard_neg], 4, 7, cfg)
        neg_loss = compute_masked_losses_np(p_faces, p_bbox, p_stk, neg_t, cfg["loss_weights"])
        self.assertGreater(neg_loss["face_presence_bce"], 1.0)
        self.assertGreater(neg_loss["cube_presence_bce"], 1.0)

    def test_fix2_bop_scene_and_sdr_stem_clustering_never_leak(self):
        import clean_dedup_convert as cdc

        # Two BOP frames from different scenes with IDENTICAL dHash MUST stay in separate groups!
        bop_cands = [
            {
                "source_id": "hf_liujingyuan_test",
                "image_path": "ml/raw_downloads/hf_liujingyuan_test/extracted/test/000059/rgb/000001.jpg",
                "group_key": "liujingyuan_scene|000059",
                "dhash": 0x0011223344556677,
            },
            {
                "source_id": "hf_liujingyuan_test",
                "image_path": "ml/raw_downloads/hf_liujingyuan_test/extracted/test/000060/rgb/000001.jpg",
                "group_key": "liujingyuan_scene|000060",
                "dhash": 0x0011223344556677,
            },
        ]
        # Two SDR stems where one variant of IMG_1449_png matches IMG_1446_png by dHash <= 5,
        # and another variant of IMG_1449_png is far away in dHash. ALL IMG_1449_png MUST share one group_id!
        sdr_cands = [
            {
                "source_id": "hf_seandavidreed",
                "image_path": "ml/raw_downloads/hf_seandavidreed/extracted/train/images/IMG_1446_png.rf.aaa.jpg",
                "group_key": "seandavidreed|IMG_1446_png",
                "dhash": 0x0000000000000000,
            },
            {
                "source_id": "hf_seandavidreed",
                "image_path": "ml/raw_downloads/hf_seandavidreed/extracted/test/images/IMG_1449_png.rf.bbb.jpg",
                "group_key": "seandavidreed|IMG_1449_png",
                "dhash": 0x0000000000000003,
            },
            {
                "source_id": "hf_seandavidreed",
                "image_path": "ml/raw_downloads/hf_seandavidreed/extracted/train/images/IMG_1449_png.rf.ccc.jpg",
                "group_key": "seandavidreed|IMG_1449_png",
                "dhash": 0xFFFFFFFFFFFFFFFF,
            },
        ]
        assigned = cdc.assign_anti_leakage_groups(bop_cands + sdr_cands, hamming_thresh=5)
        self.assertNotEqual(assigned[0], assigned[1])  # BOP scenes 000059 vs 000060 never merged
        self.assertEqual(assigned[3], assigned[4])  # Both IMG_1449_png variants MUST share one group_id
        self.assertEqual(assigned[2], assigned[3])  # Whole stem merged atomically (zero split stem)

    def test_fix2_validate_splits_catches_bop_stem_dhash_sha_and_negative_errors(self):
        from train_mobilenetv3_cube_keypoints import validate_manifest_integrity

        r1 = self._make_rec(
            image_path="ml/raw_downloads/hf_liujingyuan_test/extracted/test/000060/rgb/000001.jpg",
            source_id="hf_liujingyuan_test",
            domain="synthetic_pbr",
            split="val",
            group_id="liujingyuan_scene|000059",
            sha256="a" * 64,
            dhash="0011223344556677",
        )
        r2 = self._make_rec(
            image_path="ml/raw_downloads/hf_liujingyuan_test/extracted/test/000060/rgb/000002.jpg",
            source_id="hf_liujingyuan_test",
            domain="synthetic_pbr",
            split="test",
            group_id="liujingyuan_scene|000060",
            sha256="b" * 64,
            dhash="8899aabbccddeeff",
        )
        with self.assertRaisesRegex(RuntimeError, "BOP scene"):
            validate_manifest_integrity([r1, r2])

        s1 = self._make_rec(
            image_path="ml/raw_downloads/hf_seandavidreed/extracted/train/images/IMG_1449_png.rf.111.jpg",
            source_id="hf_seandavidreed",
            split="train",
            group_id="g1",
            sha256="c" * 64,
            dhash="0000000000000001",
        )
        s2 = self._make_rec(
            image_path="ml/raw_downloads/hf_seandavidreed/extracted/test/images/IMG_1449_png.rf.222.jpg",
            source_id="hf_seandavidreed",
            split="test",
            group_id="g2",
            sha256="d" * 64,
            dhash="0000000000000002",
        )
        with self.assertRaisesRegex(RuntimeError, "stem"):
            validate_manifest_integrity([s1, s2])

        bad_neg = self._make_rec(
            image_path="ml/raw_downloads/wikimedia_commons/extracted/foo.jpg",
            source_id="wikimedia_commons",
            split="train",
            group_id="w1",
            is_negative=True,
            sha256="e" * 64,
            dhash="0000000000000003",
        )
        with self.assertRaisesRegex(RuntimeError, "negative"):
            validate_manifest_integrity([bad_neg])

    def test_fix3_evaluate_separates_unlabeled_real_and_verified_hard_negatives(self):
        import evaluate_model as ev

        real_pos = self._make_rec(
            image_path="real_pos.jpg",
            source_id="kaggle_aryan7004",
            domain="real",
            split="test",
            has_cube_bbox=True,
            cube_bbox_norm=[0.2, 0.2, 0.8, 0.8],
        )
        real_unl = self._make_rec(
            image_path="real_unl.jpg",
            source_id="wikimedia_commons",
            domain="real",
            split="test",
            is_negative=False,
        )
        syn_pos = self._make_rec(
            image_path="syn_pos.png",
            source_id="synthetic_procedural",
            domain="synthetic_procedural",
            split="test",
            has_cube_bbox=True,
            cube_bbox_norm=[0.2, 0.2, 0.8, 0.8],
            has_face_corners=True,
            faces=[FaceAnnotation([(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)], 0.2, "red", ["red"] * 9)],
        )
        hard_neg = self._make_rec(
            image_path="neg.png",
            source_id="synthetic_procedural_neg",
            domain="synthetic_procedural",
            split="test",
            is_negative=True,
        )

        # Preds: detects face on real_pos, real_unl (must NOT count as neg FP!), syn_pos, and NONE on hard_neg
        det_slot = np.zeros((4, 11), dtype=np.float32)
        det_slot[0] = [0.95, 0.1, 0.9, 0.2, 0.2, 0.8, 0.2, 0.8, 0.8, 0.2, 0.8]
        zero_slot = np.zeros((4, 11), dtype=np.float32)
        preds = {
            "real_pos.jpg": det_slot,
            "real_unl.jpg": det_slot,
            "syn_pos.png": det_slot,
            "neg.png": zero_slot,
        }

        slices = ev.partition_eval_slices([real_pos, real_unl, syn_pos, hard_neg])
        self.assertEqual(len(slices["real_positive_labeled"]), 1)
        self.assertEqual(len(slices["real_unlabeled_excluded"]), 1)
        self.assertEqual(len(slices["synthetic_procedural_positive"]), 1)
        self.assertEqual(len(slices["verified_hard_negatives"]), 1)

        m_pos = ev.evaluate_predictions_on_records(slices["real_positive_labeled"], preds)
        m_unl = ev.evaluate_predictions_on_records(slices["real_unlabeled_excluded"], preds, informational_only=True)
        m_syn = ev.evaluate_predictions_on_records(slices["synthetic_procedural_positive"], preds)
        m_neg = ev.evaluate_predictions_on_records(slices["verified_hard_negatives"], preds)

        self.assertEqual(m_pos["hard_neg_count"], 0)
        self.assertIsNone(m_pos["hard_neg_fp_rate"])
        self.assertEqual(m_pos["bbox_proxy_recall"], 1.0)
        self.assertTrue(m_unl["excluded_from_metrics"])
        self.assertEqual(m_syn["face_iou50_recall"], 1.0)
        self.assertEqual(m_syn["missed_face_rate"], 0.0)
        self.assertEqual(m_syn["corner_nme_occluded"], 0.0)
        self.assertEqual(m_neg["hard_neg_count"], 1)
        self.assertEqual(m_neg["hard_neg_fp_rate"], 0.0)

        delta = ev.compute_quantization_degradation(m_syn, {**m_syn, "corner_nme_mean": 0.03})
        self.assertAlmostEqual(delta["corner_nme_mean_delta"], 0.03, places=6)

    def test_fix4_domain_balanced_sampling_caps_cutouts_and_excludes_unlabeled(self):
        from train_mobilenetv3_cube_keypoints import (
            build_balanced_epoch_schedule,
            summarize_epoch_distribution,
        )

        cfg = json.loads((REPO_ROOT / "ml" / "config" / "mobilenetv3_small_320.json").read_text(encoding="utf-8"))
        # Mirror real skew: lots of studio cutouts + unlabeled real photos
        recs = []
        for i in range(400):
            recs.append(self._make_rec(image_path=f"bj_{i}.png", source_id="kaggle_bjoernjostein", has_cube_bbox=True, cube_bbox_norm=[0.2, 0.2, 0.8, 0.8], background_tag="masked_black_studio"))
        for i in range(30):
            recs.append(self._make_rec(image_path=f"real_{i}.jpg", source_id="kaggle_aryan7004", has_cube_bbox=True, cube_bbox_norm=[0.2, 0.2, 0.8, 0.8], background_tag="cluttered_desk"))
        for i in range(25):
            recs.append(self._make_rec(image_path=f"unl_{i}.jpg", source_id="wikimedia_commons", is_negative=False, background_tag="wikimedia_in_the_wild"))
        for i in range(50):
            recs.append(self._make_rec(image_path=f"pbr_{i}.jpg", source_id="hf_liujingyuan_test", domain="synthetic_pbr", has_cube_bbox=True, cube_bbox_norm=[0.1, 0.1, 0.9, 0.9], has_face_corners=True, faces=[FaceAnnotation([(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)], 0.0, "white", ["white"] * 9)]))
        for i in range(20):
            recs.append(self._make_rec(image_path=f"syn_{i}.png", source_id="synthetic_procedural", domain="synthetic_procedural", has_cube_bbox=True, cube_bbox_norm=[0.1, 0.1, 0.9, 0.9], has_face_corners=True, faces=[FaceAnnotation([(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)], 0.0, "yellow", ["yellow"] * 9)]))
        for i in range(10):
            recs.append(self._make_rec(image_path=f"neg_{i}.png", source_id="synthetic_procedural_neg", domain="synthetic_procedural", is_negative=True, background_tag="wall"))

        ep = build_balanced_epoch_schedule(recs, cfg, epoch=0, seed=42, epoch_size=500)
        summary = summarize_epoch_distribution(ep, cfg)
        self.assertEqual(len(ep), 500)
        self.assertLessEqual(summary["raw_shares"]["studio_cutout"], 0.20)
        self.assertGreaterEqual(summary["raw_shares"]["studio_cutout"], 0.12)
        self.assertEqual(summary["unlabeled_excluded_count"], 0)  # zero unlabeled in epoch!
        self.assertGreater(summary["raw_shares"]["hard_negative"], 0.04)
        self.assertGreater(summary["raw_shares"]["synthetic_pbr"], 0.30)
        self.assertGreater(summary["raw_shares"]["real_in_the_wild"], 0.15)
        # Reproducible for same epoch+seed
        ep2 = build_balanced_epoch_schedule(recs, cfg, epoch=0, seed=42, epoch_size=500)
        self.assertEqual([r.image_path for r in ep], [r.image_path for r in ep2])

    def test_fix7_colab_notebook_procedural_counts_and_drive_staging(self):
        nb_path = REPO_ROOT / "ml" / "CubeGuide_MobileNetV3_Colab_Training.ipynb"
        joined = "\n".join("".join(c.get("source", [])) for c in json.loads(nb_path.read_text(encoding="utf-8"))["cells"])
        self.assertIn('"--num-cubes", "1200"', joined)
        self.assertIn('"--num-negatives", "300"', joined)
        self.assertNotIn('"--num-cubes", "1600"', joined)
        self.assertIn("verify_dataset_completeness", joined)


if __name__ == "__main__":
    unittest.main()
