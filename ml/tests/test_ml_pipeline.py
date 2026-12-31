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
        no_compress = next(
            (line for line in gradle.splitlines() if "noCompress +=" in line),
            "",
        )
        self.assertIn('"tflite"', no_compress)
        self.assertIn('"onnx"', no_compress)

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
        (
            y_f, m_c, y_b, m_b, y_s, m_s, w_s, m_cube_cls, m_face_cls,
            m_occ, m_lm,
        ) = targets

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



class TestPseudoLabelSupervisionMasks(unittest.TestCase):
    """Regression tests for derived corner-only face supervision."""

    def test_candidate_overlay_and_corner_only_masks(self):
        import json
        import tempfile
        import numpy as np
        from pathlib import Path
        from train_mobilenetv3_cube_keypoints import (
            load_manifest_jsonl,
            encode_batch_targets_with_masks,
            compute_masked_losses_np,
            sort_faces_deterministically,
            augment_image_and_targets,
        )

        positions = {
            "A": [1, 15, 14, 2, 16, 24, 3, 17, 25],
            "B": [4, 18, 26, 5, 19, 20, 6, 7, 8],
            "C": [13, 23, 27, 12, 22, 21, 11, 10, 9],
        }
        quads = {
            "A": [[0.10, 0.10], [0.40, 0.10], [0.40, 0.40], [0.10, 0.40]],
            "B": [[0.45, 0.10], [0.75, 0.10], [0.75, 0.40], [0.45, 0.40]],
            "C": [[0.10, 0.50], [0.40, 0.50], [0.40, 0.80], [0.10, 0.80]],
        }

        base = {
            "image_path": "ml/raw_downloads/hf_seandavidreed/extracted/train/images/test.jpg",
            "source_id": "hf_seandavidreed",
            "domain": "real",
            "split": "train",
            "group_id": "seandavidreed|test_jpg",
            "has_cube_bbox": True,
            "cube_bbox_norm": [0.05, 0.05, 0.90, 0.90],
            "has_face_corners": False,
            "has_face_supervision": False,
            "has_sticker_labels": True,
            "faces": [],
            "width": 100,
            "height": 100,
            "is_negative": False,
        }

        derived_faces = []
        for group in ("A", "B", "C"):
            derived_faces.append({
                "group_id": group,
                "positions": positions[group],
                "corners_norm": quads[group],
                "quality": {
                    "method": "area_centroid_homography",
                    "loo_p90_px": 2.0,
                    "corners_inside_image": True,
                    "convex": True,
                },
            })

        candidate = {
            "image_path": base["image_path"],
            "source_id": base["source_id"],
            "split": base["split"],
            "group_id": base["group_id"],
            "image_width": 100,
            "image_height": 100,
            "source_annotation": {"label_file": "train/labels/test.txt"},
            "original_manifest_record": base,
            "derived_faces": derived_faces,
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            manifest_path = temp / "manifest.jsonl"
            candidate_path = temp / "candidates.jsonl"
            manifest_path.write_text(json.dumps(base) + "\n", encoding="utf-8")
            candidate_path.write_text(json.dumps(candidate) + "\n", encoding="utf-8")

            records = load_manifest_jsonl(manifest_path, candidate_path)

        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertTrue(rec.has_face_corners)
        self.assertTrue(rec.has_face_supervision)
        self.assertEqual(rec.supervision_status, "full_face_and_bbox")
        self.assertEqual(len(rec.faces), 3)
        self.assertTrue(all(not f.has_occlusion_label for f in rec.faces))
        self.assertTrue(all(not f.has_landmark_confidence_label for f in rec.faces))
        self.assertTrue(all(f.stickers_9 == [] for f in rec.faces))

        sorted_faces = sort_faces_deterministically(rec.faces, max_faces=4)
        self.assertEqual(len(sorted_faces), 3)
        self.assertTrue(all(not f.has_occlusion_label for f in sorted_faces))
        self.assertTrue(all(not f.has_landmark_confidence_label for f in sorted_faces))

        # The flags must survive both horizontal-flip and non-flip augmentation paths.
        aug_cfg = {
            "brightness_range": [1.0, 1.0],
            "contrast_range": [1.0, 1.0],
            "blur_prob": 0.0,
            "shadow_prob": 0.0,
            "noise_std_range": [0.0, 0.0],
            "glare_prob": 0.0,
            "mask_stickers_on_horizontal_flip": True,
        }
        for seed in range(12):
            _, augmented_faces, _ = augment_image_and_targets(
                np.zeros((64, 64, 3), dtype=np.uint8),
                rec.faces,
                rec.cube_bbox_norm,
                aug_cfg,
                random.Random(seed),
                np.random.default_rng(seed),
            )
            self.assertTrue(all(not f.has_occlusion_label for f in augmented_faces))
            self.assertTrue(
                all(not f.has_landmark_confidence_label for f in augmented_faces)
            )

        targets = encode_batch_targets_with_masks(records, 4, 7, {})
        (
            y_faces, m_corners, y_bbox, m_bbox, y_stickers, m_stickers,
            w_sample, m_cube_cls, m_face_cls, m_occ, m_lm,
        ) = targets

        self.assertEqual(float(m_corners.sum()), 3.0)
        self.assertEqual(float(m_occ.sum()), 0.0)
        self.assertEqual(float(m_lm.sum()), 0.0)
        self.assertEqual(float(m_stickers.sum()), 0.0)
        self.assertEqual(float(m_face_cls[0]), 1.0)
        self.assertEqual(float(m_cube_cls[0]), 1.0)
        self.assertEqual(float(m_bbox[0]), 1.0)

        # Corner loss remains active, while the unavailable auxiliary losses are zero.
        p_faces = np.full((1, 4, 11), 0.5, dtype=np.float32)
        p_bbox = np.full((1, 5), 0.5, dtype=np.float32)
        p_stickers = np.zeros((1, 4, 9, 7), dtype=np.float32)
        loss = compute_masked_losses_np(
            p_faces,
            p_bbox,
            p_stickers,
            targets,
            {
                "face_presence_bce": 1.0,
                "face_corner_wing": 1.0,
                "face_occlusion_mse": 1.0,
                "face_landmark_conf_bce": 1.0,
                "cube_presence_bce": 1.0,
                "cube_bbox_l1": 1.0,
                "sticker_ce": 1.0,
            },
        )
        self.assertGreater(loss["face_corner_wing"], 0.0)
        self.assertEqual(loss["face_occlusion_mse"], 0.0)
        self.assertEqual(loss["face_landmark_conf_bce"], 0.0)
        self.assertEqual(loss["sticker_ce"], 0.0)
        self.assertTrue(np.isfinite(loss["total_loss"]))


    def test_pseudo_validation_never_replaces_primary_bbox_record(self):
        from train_mobilenetv3_cube_keypoints import (
            FaceAnnotation,
            SampleRecord,
            partition_training_validation_records,
        )

        def make_face(x0, y0, x1, y1, pseudo=False):
            return FaceAnnotation(
                corners_norm=[
                    (x0, y0), (x1, y0), (x1, y1), (x0, y1)
                ],
                occlusion_score=0.0,
                center_color="unknown",
                stickers_9=[],
                has_occlusion_label=not pseudo,
                has_landmark_confidence_label=not pseudo,
            )

        candidate_base = SampleRecord(
            image_path="candidate_val.jpg",
            source_id="hf_seandavidreed",
            domain="real",
            split="val",
            group_id="candidate-group",
            has_cube_bbox=True,
            cube_bbox_norm=[0.05, 0.05, 0.95, 0.95],
            has_face_corners=False,
            has_sticker_labels=True,
            faces=[],
        )

        candidate_overlay = SampleRecord(
            **{
                **candidate_base.__dict__,
                "has_face_corners": True,
                "has_face_supervision": True,
                "supervision_status": "full_face_and_bbox",
                "faces": [
                    make_face(0.10, 0.10, 0.35, 0.35, pseudo=True),
                    make_face(0.40, 0.10, 0.65, 0.35, pseudo=True),
                    make_face(0.10, 0.45, 0.35, 0.70, pseudo=True),
                ],
            }
        )

        train_base = SampleRecord(
            image_path="candidate_train.jpg",
            source_id="hf_seandavidreed",
            domain="real",
            split="train",
            group_id="candidate-train-group",
            has_cube_bbox=True,
            cube_bbox_norm=[0.05, 0.05, 0.95, 0.95],
            has_face_corners=False,
            has_sticker_labels=True,
            faces=[],
        )
        train_overlay = SampleRecord(
            **{
                **train_base.__dict__,
                "has_face_corners": True,
                "has_face_supervision": True,
                "supervision_status": "full_face_and_bbox",
                "faces": candidate_overlay.faces,
            }
        )

        existing_gt_val = SampleRecord(
            image_path="existing_gt_val.jpg",
            source_id="bop_existing",
            domain="synthetic_pbr",
            split="val",
            group_id="existing-gt-group",
            has_cube_bbox=True,
            cube_bbox_norm=[0.1, 0.1, 0.9, 0.9],
            has_face_corners=True,
            has_sticker_labels=False,
            faces=[make_face(0.2, 0.2, 0.8, 0.8)],
        )

        base_records = [candidate_base, train_base, existing_gt_val]
        overlay_records = [
            candidate_overlay, train_overlay, existing_gt_val
        ]

        train_recs, primary_val, pseudo_val = (
            partition_training_validation_records(
                base_records,
                overlay_records,
                {"candidate_val.jpg", "candidate_train.jpg"},
            )
        )

        self.assertIn("candidate_train.jpg", {r.image_path for r in train_recs})
        self.assertNotIn("candidate_val.jpg", {r.image_path for r in train_recs})

        primary_by_path = {r.image_path: r for r in primary_val}
        pseudo_by_path = {r.image_path: r for r in pseudo_val}

        # Original candidate remains in primary val for its genuine bbox labels.
        self.assertIn("candidate_val.jpg", primary_by_path)
        self.assertTrue(primary_by_path["candidate_val.jpg"].has_cube_bbox)
        self.assertFalse(primary_by_path["candidate_val.jpg"].has_face_corners)
        self.assertEqual(primary_by_path["candidate_val.jpg"].faces, [])

        # Its derived faces are available only in the separate pseudo stream.
        self.assertIn("candidate_val.jpg", pseudo_by_path)
        self.assertEqual(len(pseudo_by_path["candidate_val.jpg"].faces), 3)
        self.assertTrue(
            all(
                not f.has_occlusion_label
                and not f.has_landmark_confidence_label
                for f in pseudo_by_path["candidate_val.jpg"].faces
            )
        )

        # Original genuine validation annotations remain in primary validation.
        self.assertTrue(primary_by_path["existing_gt_val.jpg"].has_face_corners)
        self.assertEqual(len(pseudo_val), 1)


    def test_existing_face_annotations_keep_legacy_auxiliary_supervision(self):
        from train_mobilenetv3_cube_keypoints import (
            FaceAnnotation,
            SampleRecord,
            encode_batch_targets_with_masks,
        )

        face = FaceAnnotation(
            corners_norm=[
                (0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)
            ],
            occlusion_score=0.25,
            center_color="white",
            stickers_9=["white"] * 9,
        )
        self.assertTrue(face.has_occlusion_label)
        self.assertTrue(face.has_landmark_confidence_label)

        rec = SampleRecord(
            image_path="legacy.jpg",
            source_id="legacy_test",
            domain="synthetic_procedural",
            split="train",
            group_id="legacy-group",
            has_cube_bbox=True,
            cube_bbox_norm=[0.1, 0.1, 0.9, 0.9],
            has_face_corners=True,
            has_sticker_labels=True,
            faces=[face],
        )
        targets = encode_batch_targets_with_masks([rec], 4, 7, {})
        _, m_corners, _, _, _, _, _, _, _, m_occ, m_lm = targets

        # Existing annotations retain the exact prior auxiliary-mask behavior.
        np = __import__("numpy")
        np.testing.assert_array_equal(m_occ, m_corners)
        np.testing.assert_array_equal(m_lm, m_corners)
        self.assertEqual(float(m_occ[0, 0]), 1.0)
        self.assertEqual(float(m_lm[0, 0]), 1.0)


class TestExperiment2Fixes(unittest.TestCase):
    """Regression tests for Experiment 2 (double-norm, slot matching, diagnostics, isolation)."""

    def _face(self, x0, y0, x1, y1, color="white"):
        return FaceAnnotation(
            corners_norm=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
            occlusion_score=0.0,
            center_color=color,
            stickers_9=[color] * 9,
        )

    def test_val_slot_matching_1_2_3_4_faces_uses_sorted_slot_index(self):
        from train_mobilenetv3_cube_keypoints import (
            compute_corner_nme,
            match_validation_face_slots,
            sort_faces_deterministically,
        )

        # Build 4 distinct non-overlapping faces in intentionally unsorted order
        quads = [
            self._face(0.55, 0.55, 0.85, 0.85, "green"),   # slot 3 (bottom-right)
            self._face(0.10, 0.10, 0.40, 0.40, "white"),   # slot 0 (top-left)
            self._face(0.10, 0.55, 0.40, 0.85, "red"),     # slot 2 (bottom-left)
            self._face(0.55, 0.10, 0.85, 0.40, "blue"),    # slot 1 (top-right)
        ]

        for n_faces in (1, 2, 3, 4):
            gt_subset = quads[:n_faces]
            sorted_gt = sort_faces_deterministically(gt_subset, max_faces=4)
            pred_slots = np.zeros((4, 11), dtype=np.float32)
            # Assign slot 0 highest confidence (0.99), but give every slot its OWN exact GT corners
            for s, fa in enumerate(sorted_gt):
                pred_slots[s, 0] = 0.99 - 0.15 * s
                for k, (px, py) in enumerate(fa.corners_norm):
                    pred_slots[s, 3 + 2 * k] = px
                    pred_slots[s, 4 + 2 * k] = py

            nmes = match_validation_face_slots(pred_slots, gt_subset, max_faces=4)
            self.assertEqual(len(nmes), n_faces)
            for err in nmes:
                self.assertAlmostEqual(err, 0.0, places=6)

            # Corrupt slot 0 ONLY when n_faces >= 2: old argmax bug would blow up ALL faces!
            if n_faces >= 2:
                corrupted = pred_slots.copy()
                corrupted[0, 3:11] = [0.0, 0.0, 0.05, 0.0, 0.05, 0.05, 0.0, 0.05]
                nmes_corrupt = match_validation_face_slots(corrupted, gt_subset, max_faces=4)
                self.assertGreater(nmes_corrupt[0], 0.5)
                for s in range(1, n_faces):
                    self.assertAlmostEqual(nmes_corrupt[s], 0.0, places=6)

    def test_shared_corner0_tie_break_and_flip_corner_and_sticker_safety(self):
        from train_mobilenetv3_cube_keypoints import (
            augment_image_and_targets,
            order_face_corners_cw_tl_norm,
            sort_faces_deterministically,
        )

        # Two faces sharing EXACT corners_norm[0] = (0.45, 0.40) (mirroring 2,125 real manifest ties!)
        f_top = FaceAnnotation([(0.45, 0.40), (0.55, 0.25), (0.70, 0.35), (0.60, 0.50)], 0.0, "white", ["white"] * 9)
        f_bot = FaceAnnotation([(0.45, 0.40), (0.60, 0.50), (0.50, 0.70), (0.35, 0.60)], 0.0, "green", ["green"] * 9)
        s_ab = sort_faces_deterministically([f_top, f_bot], max_faces=4)
        s_ba = sort_faces_deterministically([f_bot, f_top], max_faces=4)
        self.assertEqual([f.center_color for f in s_ab], [f.center_color for f in s_ba])
        self.assertEqual(s_ab[0].center_color, "white")  # smaller centroid y

        # Normalized TL anchor ordering is idempotent on non-square aspect ratios
        raw_pts = [(0.45625, 0.40625), (0.503125, 0.352083), (0.61875, 0.452083), (0.589063, 0.522917)]
        ord1 = order_face_corners_cw_tl_norm(raw_pts)
        ord2 = order_face_corners_cw_tl_norm(ord1)
        self.assertEqual(ord1, ord2)

        # Force horizontal flip and confirm corners reorder cleanly AND stickers_9 cleared so colors never corrupt
        img = np.full((64, 64, 3), 120, dtype=np.float32)
        aug_cfg = {"brightness_range": [1.0, 1.0], "contrast_range": [1.0, 1.0], "blur_prob": 0.0, "shadow_prob": 0.0, "noise_std_range": [0.0, 0.0], "glare_prob": 0.0}
        saw_flip = False
        for sd in range(25):
            _, out_faces, _ = augment_image_and_targets(img, [f_top], [0.45, 0.25, 0.70, 0.50], aug_cfg, random.Random(sd), np.random.default_rng(sd))
            if out_faces[0].stickers_9 == []:
                saw_flip = True
                self.assertEqual(out_faces[0].corners_norm, order_face_corners_cw_tl_norm(out_faces[0].corners_norm))
                break
        self.assertTrue(saw_flip, "Expected horizontal flip to mask stickers_9 to []")

    def test_preprocessing_and_freeze_backbone_contract_in_source(self):
        import inspect
        import train_mobilenetv3_cube_keypoints as tr

        sig = inspect.signature(tr.build_cubeguide_multitask_model)
        self.assertIn("include_preprocessing", sig.parameters)
        self.assertIs(sig.parameters["include_preprocessing"].default, False)
        self.assertIn("freeze_backbone", sig.parameters)
        src = inspect.getsource(tr.build_cubeguide_multitask_model)
        self.assertIn("include_preprocessing=include_preprocessing", src)
        self.assertIn("Rescaling(scale=1.0 / 127.5, offset=-1.0", src)
        self.assertIn("backbone.trainable = not freeze_backbone", src)

    def test_loss_components_and_optimizer_update_tracking(self):
        from train_mobilenetv3_cube_keypoints import (
            OptimizerUpdateTracker,
            compute_masked_losses_np,
            encode_batch_targets_with_masks,
        )

        cfg = json.loads((REPO_ROOT / "ml" / "config" / "mobilenetv3_small_320_exp2.json").read_text(encoding="utf-8"))
        rec = SampleRecord(
            image_path="syn.png",
            source_id="synthetic_procedural",
            domain="synthetic_procedural",
            split="train",
            group_id="g0",
            has_cube_bbox=True,
            cube_bbox_norm=[0.1, 0.1, 0.9, 0.9],
            has_face_corners=True,
            has_sticker_labels=True,
            faces=[self._face(0.2, 0.2, 0.8, 0.8, "red")],
        )
        t = encode_batch_targets_with_masks([rec], 4, 7, cfg)
        pf = np.full((1, 4, 11), 0.5, dtype=np.float32)
        pb = np.full((1, 5), 0.5, dtype=np.float32)
        ps = np.zeros((1, 4, 9, 7), dtype=np.float32)
        loss_d = compute_masked_losses_np(pf, pb, ps, t, cfg["loss_weights"])
        for k in (
            "face_presence_bce",
            "face_corner_wing",
            "face_occlusion_mse",
            "face_landmark_conf_bce",
            "cube_presence_bce",
            "cube_bbox_l1",
            "sticker_ce",
            "face_loss",
            "aux_loss",
            "total_loss",
        ):
            self.assertIn(k, loss_d)
            self.assertTrue(np.isfinite(loss_d[k]))

        ut = OptimizerUpdateTracker()
        ut.record_step(opt_it_before=0, opt_it_after=1, loss_scale_before=32768.0, loss_scale_after=32768.0, grad_norm=1.5, grads_finite=True)
        ut.record_step(opt_it_before=1, opt_it_after=1, loss_scale_before=32768.0, loss_scale_after=16384.0, grad_norm=float("inf"), grads_finite=False)
        ut.record_step(opt_it_before=1, opt_it_after=2, loss_scale_before=16384.0, loss_scale_after=16384.0, grad_norm=0.8, grads_finite=True)
        s = ut.summary()
        self.assertEqual(s["attempted_batches"], 3)
        self.assertEqual(s["applied_updates"], 2)
        self.assertEqual(s["skipped_updates"], 1)
        self.assertEqual(s["non_finite_grad_batches"], 1)
        self.assertEqual(s["loss_scale_changes"], 1)

    def test_exp2_isolation_and_exp1_resume_guard(self):
        from train_mobilenetv3_cube_keypoints import validate_resume_compatibility

        exp1_cfg = json.loads((REPO_ROOT / "ml" / "config" / "mobilenetv3_small_320.json").read_text(encoding="utf-8"))
        exp2_cfg = json.loads((REPO_ROOT / "ml" / "config" / "mobilenetv3_small_320_exp2.json").read_text(encoding="utf-8"))

        self.assertNotEqual(exp1_cfg["experiment_name"], exp2_cfg["experiment_name"])
        self.assertIs(exp2_cfg["include_preprocessing"], False)
        self.assertIs(exp2_cfg["freeze_backbone"], True)
        self.assertNotEqual(exp2_cfg["checkpoint_subdir"], "checkpoints")
        self.assertLessEqual(exp2_cfg["epochs"], 10)  # controlled run, NOT 60!
        self.assertIn("include_preprocessing", exp2_cfg)

        # Attempting to resume Exp 1 state inside Exp 2 MUST raise RuntimeError
        exp1_state = {"config": exp1_cfg}
        with self.assertRaisesRegex(RuntimeError, "Experiment"):
            validate_resume_compatibility(exp1_state, exp2_cfg)
        # Matching Exp 2 state succeeds
        validate_resume_compatibility({"config": exp2_cfg}, exp2_cfg)


class TestExpandedDatasetAndExp3Contract(unittest.TestCase):
    """Validates Phase 2 expanded multi-orientation dataset and Phase 3/4 ONNX contract parity."""

    def test_exp3_config_and_kotlin_onnx_detector_contract_parity(self):
        cfg = json.loads(
            (REPO_ROOT / "ml" / "config" / "mobilenetv3_small_320_exp3_expanded_v2.json").read_text(encoding="utf-8")
        )
        self.assertIs(cfg["include_preprocessing"], False)
        self.assertEqual(cfg["input_size"], 320)
        self.assertEqual(cfg["max_faces"], 4)
        self.assertEqual(cfg["export"]["model_asset_path"], "models/cubeguide_mbv3_small_320_fp32.onnx")

        kt = (
            REPO_ROOT / "app/src/main/kotlin/com/cubeguide/app/vision/hybrid/OnnxMobileNetV3FaceDetector.kt"
        ).read_text(encoding="utf-8")
        self.assertIn("models/cubeguide_mbv3_small_320_fp32.onnx", kt)
        self.assertIn("MobileNetV3KeypointDecoder.STRIDE", kt)

    def test_expanded_manifest_v2_preserves_project_test_and_zero_leakage(self):
        inv_path = REPO_ROOT / "ml" / "data" / "expanded_dataset_inventory.json"
        if not inv_path.is_file():
            self.skipTest("Expanded inventory not generated yet")
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
        self.assertEqual(inv["base_manifest"]["records"], 19485)
        self.assertEqual(inv["base_manifest"]["preserved_project_test_records"], 1577)
        self.assertGreater(inv["expanded_manifest"]["records"], 21000)
        self.assertEqual(inv["usable_raw_dataset_count"], 8)
        self.assertEqual(inv["integrity"]["group_leaks"], 0)
        self.assertEqual(inv["integrity"]["sha256_leaks"], 0)
        self.assertEqual(inv["integrity"]["hex_dhash_leaks"], 0)
        self.assertEqual(inv["integrity"]["bop_scene_leaks"], 0)
        self.assertEqual(inv["integrity"]["stem_leaks"], 0)
        self.assertEqual(inv["completeness"]["missing_files"], 0)


if __name__ == "__main__":
    unittest.main()
