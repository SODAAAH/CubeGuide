#!/usr/bin/env python3
"""
CubeGuide Phase 2 — Upgraded MobileNetV3-Small Multi-Task Keypoint & Detection Trainer
======================================================================================

Reuses & upgrades the existing CubeGuide ML contract:
  - Input:  [B, 320, 320, 3] RGB float32 in [0..255] (exported as UINT8 for Android direct feed)
  - Backbone: MobileNetV3-Small (alpha=0.75, ImageNet pretrained, Apache-2.0)
  - Spatial Neck: Two SeparableConv2D(128, 3) + BatchNorm + ReLU blocks
      + strided Conv2D(64, 3, strides=2) preserving a coarse 5x5 spatial grid before dense projection
      (100% standard Keras built-in layers for Keras 3 resume & strict TFLITE_BUILTINS_INT8 safety;
      no custom CoordConv/Lambda layers).
  - Multi-Task Training Outputs (explicitly masked — missing annotations NEVER act as negatives!):
      1. face_keypoint_slots : [B, 4, 11] sigmoid -> [face_prob, occlusion, landmark_conf, x0..y3]
         (DEPLOYED Android output; model selection uses val_face_loss on this head!)
      2. cube_bbox           : [B, 5]     sigmoid -> [cube_prob, x1, y1, x2, y2] (auxiliary, stripped at export)
      3. sticker_logits      : [B, 4, 9, 7]       -> 6 colors + UNKNOWN (auxiliary, stripped at export)
  - Deployment Inference Export:
      `extract_android_inference_model()` strips auxiliary heads and exports a SINGLE-output
      `face_keypoint_slots` ([1, 4, 11] FLOAT32) graph 100% compatible with
      `LiteRtMobileNetV3FaceDetector.kt`.

Hardware Honesty, Sampling & Checkpointing:
  - Explicitly verifies GPU model, VRAM, and live `/GPU:0` matmul execution.
  - NEVER silently runs full training on CPU (requires `--allow-cpu-smoke-test` capped at <=2 epochs).
  - Domain-balanced batch sampling caps black-bg studio cutouts at 16% and excludes unlabeled unknowns.
  - Saves native `tf.train.Checkpoint` (model + AdamW optimizer state + epoch + global_step + loss scale),
    `best_model.keras` (best deployed `val_face_loss`), and `training_state.json` (history + RNG state).
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import pathlib
import random
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "ml" / "config" / "mobilenetv3_small_320.json"
STICKER_COLOR_TO_ID = {
    "white": 0,
    "yellow": 1,
    "red": 2,
    "orange": 3,
    "blue": 4,
    "green": 5,
    "unknown": 6,
}


@dataclass
class FaceAnnotation:
    corners_norm: List[Tuple[float, float]]  # 4 clockwise normalized (x, y) in [0, 1]
    occlusion_score: float                   # 0.0 (unoccluded) .. 1.0 (fully occluded)
    center_color: str
    stickers_9: List[str]


@dataclass
class SampleRecord:
    image_path: str
    source_id: str
    domain: str                              # real | synthetic_pbr | synthetic_procedural
    split: str                               # train | val | test
    group_id: str
    has_cube_bbox: bool
    cube_bbox_norm: Optional[List[float]]    # [x1, y1, x2, y2] in [0, 1]
    has_face_corners: bool
    has_sticker_labels: bool
    faces: List[FaceAnnotation]
    lighting_tag: str = "mixed"
    background_tag: str = "mixed"
    cube_finish: str = "unknown"
    is_negative: bool = False
    has_cube_supervision: Optional[bool] = None
    has_face_supervision: Optional[bool] = None
    supervision_status: str = ""
    sha256: str = ""
    dhash: str = ""

    def __post_init__(self):
        if self.has_cube_supervision is None:
            self.has_cube_supervision = bool(self.has_cube_bbox or self.is_negative)
        if self.has_face_supervision is None:
            self.has_face_supervision = bool((self.has_face_corners and self.faces) or self.is_negative)
        if not self.supervision_status:
            if self.is_negative:
                self.supervision_status = "hard_negative"
            elif self.has_face_corners and self.faces and self.has_cube_bbox:
                self.supervision_status = "full_face_and_bbox"
            elif self.has_face_corners and self.faces:
                self.supervision_status = "face_corners_only"
            elif self.has_cube_bbox:
                self.supervision_status = "bbox_only"
            else:
                self.supervision_status = "unlabeled_unknown"


# ---------------------------------------------------------------------------
# Pure-Python / NumPy Utilities (callable locally without TensorFlow)
# ---------------------------------------------------------------------------
def group_split_anti_leakage(records: List[SampleRecord], train_ratio: float = 0.70, val_ratio: float = 0.15) -> Dict[str, List[SampleRecord]]:
    buckets: Dict[str, List[SampleRecord]] = defaultdict(list)
    for rec in records:
        buckets[rec.group_id].append(rec)
    splits: Dict[str, List[SampleRecord]] = {"train": [], "val": [], "test": []}
    for key in sorted(buckets.keys()):
        h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        if h < train_ratio:
            splits["train"].extend(buckets[key])
        elif h < train_ratio + val_ratio:
            splits["val"].extend(buckets[key])
        else:
            splits["test"].extend(buckets[key])
    return splits


def _extract_bop_scene(source_id: str, image_path: str) -> Optional[str]:
    if source_id != "hf_liujingyuan_test":
        return None
    for pt in str(image_path).replace("\\", "/").split("/"):
        if len(pt) == 6 and pt.isdigit():
            return pt
    return None


def _extract_orig_stem(source_id: str, image_path: str) -> str:
    name = pathlib.PurePosixPath(str(image_path).replace("\\", "/")).name
    if source_id == "hf_seandavidreed":
        return name.split(".rf.")[0]
    return pathlib.PurePosixPath(name).stem


def _is_hex_hash(val: str) -> bool:
    return bool(val) and all(c in "0123456789abcdefABCDEF" for c in val)


def validate_manifest_integrity(records: List[SampleRecord], report_near_dups: bool = False) -> Dict:
    """Independently validates anti-leakage, grouping, and explicit supervision integrity."""
    sha_splits: Dict[str, set] = defaultdict(set)
    dhash_splits: Dict[str, set] = defaultdict(set)
    group_splits: Dict[str, set] = defaultdict(set)
    bop_splits: Dict[str, set] = defaultdict(set)
    stem_splits: Dict[Tuple[str, str], set] = defaultdict(set)
    bad_dhash = 0

    for r in records:
        group_splits[r.group_id].add(r.split)
        if r.sha256:
            sha_splits[r.sha256].add(r.split)
        if r.dhash:
            if _is_hex_hash(r.dhash):
                dhash_splits[r.dhash.lower()].add(r.split)
            else:
                bad_dhash += 1
        sc = _extract_bop_scene(r.source_id, r.image_path)
        if sc is not None:
            bop_splits[sc].add(r.split)
        elif r.source_id != "kaggle_bjoernjostein":
            stem_splits[(r.source_id, _extract_orig_stem(r.source_id, r.image_path))].add(r.split)

        # Supervision integrity: never allow unlabeled/positive real images as negatives
        if r.is_negative:
            if r.has_cube_bbox or r.has_face_corners or r.faces:
                raise RuntimeError(f"Contradictory negative record has positive labels: {r.image_path}")
            if r.domain == "real" and r.source_id in ("gh_phonght32", "wikimedia_commons", "kaggle_sank3t", "kaggle_aryan7004", "gh_itsyuimorii", "hf_seandavidreed"):
                raise RuntimeError(f"Unlabeled/real cube source incorrectly marked is_negative=True: {r.source_id} ({r.image_path})")
        if bool(r.has_cube_supervision) != bool((r.has_cube_bbox and r.cube_bbox_norm is not None) or r.is_negative):
            raise RuntimeError(f"Inconsistent has_cube_supervision on {r.image_path}")
        if bool(r.has_face_supervision) != bool((r.has_face_corners and len(r.faces) > 0) or r.is_negative):
            raise RuntimeError(f"Inconsistent has_face_supervision on {r.image_path}")

    group_leaks = {k: sorted(v) for k, v in group_splits.items() if len(v) > 1}
    if group_leaks:
        raise RuntimeError(f"group_id leakage across splits: {list(group_leaks.items())[:5]}")
    sha_leaks = {k: sorted(v) for k, v in sha_splits.items() if len(v) > 1}
    if sha_leaks:
        raise RuntimeError(f"SHA-256 leakage across splits: {len(sha_leaks)} hashes")
    dhash_leaks = {}
    neg_flat_dhash_collisions = 0
    for k, v in dhash_splits.items():
        if len(v) > 1:
            matching = [r for r in records if r.dhash and r.dhash.lower() == k]
            if all(r.source_id == "synthetic_procedural_neg" for r in matching):
                # Distinct-SHA uniform/repeating procedural wall backgrounds collide in 9x8 monotone dHash
                neg_flat_dhash_collisions += 1
            else:
                dhash_leaks[k] = sorted(v)
    if dhash_leaks:
        raise RuntimeError(f"Exact hexadecimal dHash leakage across splits: {len(dhash_leaks)} hashes ({list(dhash_leaks.items())[:5]})")
    bop_leaks = {k: sorted(v) for k, v in bop_splits.items() if len(v) > 1}
    if bop_leaks:
        raise RuntimeError(f"BOP scene leakage across splits: {bop_leaks}")
    stem_leaks = {f"{k[0]}|{k[1]}": sorted(v) for k, v in stem_splits.items() if len(v) > 1}
    if stem_leaks:
        raise RuntimeError(f"Original stem leakage across splits: {stem_leaks}")
    if bad_dhash:
        raise RuntimeError(f"Found {bad_dhash} non-hex dhash values; regenerate manifest with real dHash values.")

    near_dup_info: Dict[str, int] = {}
    if report_near_dups:
        tr_hex = [(int(r.dhash, 16), r.source_id, _extract_bop_scene(r.source_id, r.image_path)) for r in records if r.split == "train" and _is_hex_hash(r.dhash) and r.source_id != "kaggle_bjoernjostein"]
        vt_hex = [(int(r.dhash, 16), r.source_id, _extract_bop_scene(r.source_id, r.image_path)) for r in records if r.split in ("val", "test") and _is_hex_hash(r.dhash)]
        counts = defaultdict(int)
        for d1, s1, sc1 in tr_hex:
            for d2, s2, sc2 in vt_hex:
                if (d1 ^ d2).bit_count() <= 5:
                    if s1 == s2 and sc1 is not None and sc2 is not None and sc1 != sc2:
                        counts[f"cross_bop_scene:{s1}"] += 1
                    elif s1 == s2:
                        counts[f"same_source:{s1}"] += 1
                    else:
                        counts[f"cross_source:{min(s1,s2)}__{max(s1,s2)}"] += 1
        near_dup_info = dict(sorted(counts.items()))

    return {
        "total": len(records),
        "train": sum(1 for r in records if r.split == "train"),
        "val": sum(1 for r in records if r.split == "val"),
        "test": sum(1 for r in records if r.split == "test"),
        "verified_negatives": sum(1 for r in records if r.is_negative),
        "unlabeled_unknown": sum(1 for r in records if r.supervision_status == "unlabeled_unknown"),
        "group_leaks": 0,
        "sha256_leaks": 0,
        "hex_dhash_leaks": 0,
        "synthetic_neg_flat_dhash_collisions": neg_flat_dhash_collisions,
        "bop_scene_leaks": 0,
        "stem_leaks": 0,
        "near_dup_cross_split_pairs_hamming_le_5": near_dup_info,
    }


def verify_dataset_completeness(manifest_path: pathlib.Path, dataset_root: pathlib.Path) -> Dict:
    """Fails loudly if any manifest image file is missing on disk or integrity checks fail."""
    recs = load_manifest_jsonl(manifest_path)
    missing = [r.image_path for r in recs if not (dataset_root / r.image_path).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} image files referenced by {manifest_path} "
            f"(first 5: {missing[:5]}). Stage the complete dataset cache before training."
        )
    summary = validate_manifest_integrity(recs)
    summary["missing_files"] = 0
    return summary


def verify_zero_session_leakage(splits: Dict[str, List[SampleRecord]]) -> None:
    seen: Dict[str, set] = {}
    for split_name, items in splits.items():
        groups = {r.group_id for r in items}
        for other_name, other_groups in seen.items():
            overlap = groups & other_groups
            if overlap:
                raise RuntimeError(f"Leakage between {split_name} and {other_name}: {sorted(overlap)[:5]}")
        seen[split_name] = groups


def compute_corner_nme(pred_corners: List[Tuple[float, float]], gt_corners: List[Tuple[float, float]]) -> float:
    diag = math.hypot(gt_corners[2][0] - gt_corners[0][0], gt_corners[2][1] - gt_corners[0][1])
    diag = max(diag, 1e-6)
    best = float("inf")
    for shift in range(4):
        err = sum(
            math.hypot(pred_corners[(i + shift) % 4][0] - gt_corners[i][0], pred_corners[(i + shift) % 4][1] - gt_corners[i][1])
            for i in range(4)
        ) / 4.0
        best = min(best, err / diag)
    return best


def load_manifest_jsonl(path: pathlib.Path) -> List[SampleRecord]:
    out: List[SampleRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            faces = [
                FaceAnnotation(
                    corners_norm=[(float(pt[0]), float(pt[1])) for pt in fa["corners_norm"]],
                    occlusion_score=float(fa.get("occlusion_score", 0.0)),
                    center_color=str(fa.get("center_color", "unknown")),
                    stickers_9=[str(s) for s in fa.get("stickers_9", [])],
                )
                for fa in row.get("faces", [])
                if len(fa.get("corners_norm", [])) == 4
            ]
            is_neg = bool(row.get("is_negative", False))
            has_bbox = bool(row.get("has_cube_bbox", False)) and row.get("cube_bbox_norm") is not None
            has_corners = bool(row.get("has_face_corners", False)) and len(faces) > 0
            out.append(
                SampleRecord(
                    image_path=row["image_path"],
                    source_id=row.get("source_id", "unknown"),
                    domain=row.get("domain", "real"),
                    split=row.get("split", "train"),
                    group_id=row.get("group_id", row.get("capture_session_id", row["image_path"])),
                    has_cube_bbox=has_bbox,
                    cube_bbox_norm=row.get("cube_bbox_norm"),
                    has_face_corners=has_corners,
                    has_sticker_labels=bool(row.get("has_sticker_labels", False)) and len(faces) > 0,
                    faces=faces,
                    lighting_tag=row.get("lighting_tag", "mixed"),
                    background_tag=row.get("background_tag", "mixed"),
                    cube_finish=row.get("cube_finish", "unknown"),
                    is_negative=is_neg,
                    has_cube_supervision=row.get("has_cube_supervision"),
                    has_face_supervision=row.get("has_face_supervision"),
                    supervision_status=str(row.get("supervision_status", "")),
                    sha256=str(row.get("sha256", "")),
                    dhash=str(row.get("dhash", "")),
                )
            )
    return out


# ---------------------------------------------------------------------------
# Hardware Accelerator Verification
# ---------------------------------------------------------------------------
def detect_and_verify_accelerator(allow_cpu_smoke_test: bool = False) -> Dict:
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    info = {
        "tf_version": tf.__version__,
        "python_version": sys.version.split()[0],
        "gpu_count": len(gpus),
        "gpu_model": None,
        "vram_total_mb": None,
        "selected_device": "CPU",
        "gpu_matmul_verified": False,
    }
    if gpus:
        try:
            for g in gpus:
                tf.config.experimental.set_memory_growth(g, True)
            details = tf.config.experimental.get_device_details(gpus[0])
            info["gpu_model"] = details.get("device_name", str(gpus[0]))
        except Exception:
            info["gpu_model"] = str(gpus[0])
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                info["gpu_model"] = parts[0]
                info["vram_total_mb"] = int(parts[1])
                info["vram_free_mb"] = int(parts[2])
        except Exception:
            pass
        with tf.device("/GPU:0"):
            a = tf.random.normal((256, 256))
            b = tf.random.normal((256, 256))
            c = tf.matmul(a, b)
            _ = float(tf.reduce_sum(c).numpy())
        info["selected_device"] = "/GPU:0"
        info["gpu_matmul_verified"] = True
        print(f"[GPU VERIFIED] {info['gpu_model']} | VRAM={info.get('vram_total_mb')} MB | TF={info['tf_version']}")
    else:
        print(f"[NO GPU DETECTED] TensorFlow {info['tf_version']} sees 0 GPUs.")
        if not allow_cpu_smoke_test:
            raise RuntimeError(
                "No cloud GPU attached! Switch Google Colab runtime to Runtime -> Change runtime type -> T4 GPU. "
                "Pass --allow-cpu-smoke-test ONLY for tiny 1-2 epoch smoke tests."
            )
        print("[CPU SMOKE TEST MODE] Explicitly enabled — do NOT run full training on CPU.")
    return info


# ---------------------------------------------------------------------------
# MobileNetV3-Small Multi-Task Architecture + CoordConv Neck
# ---------------------------------------------------------------------------
def build_cubeguide_multitask_model(
    input_size: int = 320,
    max_faces: int = 4,
    alpha: float = 0.75,
    num_sticker_classes: int = 7,
    weights: Optional[str] = "imagenet",
):
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(input_size, input_size, 3), name="rgb_uint8_input", dtype=tf.float32)
    x = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="norm_minus1_1")(inputs)
    backbone = tf.keras.applications.MobileNetV3Small(
        input_tensor=x,
        alpha=alpha,
        include_top=False,
        weights=weights,
        minimalistic=False,
    )
    feat = backbone.output  # ~ (B, 10, 10, C) for 320x320 input
    # Use 100% standard Keras built-in layers (safe for Keras 3 load_model() resume & strict TFLITE_BUILTINS_INT8):
    # Strided Conv2D preserves the 5x5 spatial grid directly into Flatten -> Dense without custom Lambda/AppendCoords layers.
    f = tf.keras.layers.SeparableConv2D(128, 3, padding="same", use_bias=False, name="neck_sep1")(feat)
    f = tf.keras.layers.BatchNormalization(name="neck_bn1")(f)
    f = tf.keras.layers.ReLU(name="neck_relu1")(f)
    f = tf.keras.layers.SeparableConv2D(128, 3, padding="same", use_bias=False, name="neck_sep2")(f)
    f = tf.keras.layers.BatchNormalization(name="neck_bn2")(f)
    f = tf.keras.layers.ReLU(name="neck_relu2")(f)

    # Strided reduction keeps coarse 5x5 spatial layout instead of collapsing via GAP
    s_feat = tf.keras.layers.Conv2D(64, 3, strides=2, padding="same", activation="relu", name="spatial_grid_conv")(f)
    flat = tf.keras.layers.Flatten(name="spatial_flatten")(s_feat)
    hidden = tf.keras.layers.Dense(192, activation="relu", name="shared_fc")(flat)
    hidden = tf.keras.layers.Dropout(0.15, name="shared_drop")(hidden)

    # Head 1: Android Deployment Face + 4-Corner Keypoint Slots [B, 4, 11]
    raw_slots = tf.keras.layers.Dense(max_faces * 11, activation="sigmoid", name="face_slots_flat")(hidden)
    face_slots = tf.keras.layers.Reshape((max_faces, 11), name="face_keypoint_slots")(raw_slots)

    # Head 2: Whole-Cube Detection BBox [B, 5] -> [cube_prob, x1, y1, x2, y2]
    cube_bbox = tf.keras.layers.Dense(5, activation="sigmoid", name="cube_bbox")(hidden)

    # Head 3: Auxiliary Per-Sticker Color Classification [B, 4, 9, 7]
    raw_stk = tf.keras.layers.Dense(max_faces * 9 * num_sticker_classes, name="sticker_flat")(hidden)
    sticker_logits = tf.keras.layers.Reshape((max_faces, 9, num_sticker_classes), name="sticker_logits")(raw_stk)

    return tf.keras.Model(
        inputs=inputs,
        outputs={
            "face_keypoint_slots": face_slots,
            "cube_bbox": cube_bbox,
            "sticker_logits": sticker_logits,
        },
        name="cubeguide_mbv3_small_multitask",
    )


def extract_android_inference_model(multitask_model):
    """Extracts the single-output [1, 4, 11] graph matching NeuralFaceKeypointDetector.kt."""
    import tensorflow as tf

    return tf.keras.Model(
        inputs=multitask_model.input,
        outputs=multitask_model.get_layer("face_keypoint_slots").output,
        name="cubeguide_mbv3_small_keypoints",
    )


def build_fp32_inference_model_from_multitask(
    multitask_model,
    input_size: int = 320,
    max_faces: int = 4,
    alpha: float = 0.75,
    num_sticker_classes: int = 7,
):
    """
    Rebuilds a pure float32 inference graph from any trained checkpoint (including mixed_float16),
    copying every layer's weights cast explicitly to np.float32 and verifying zero fp16 policy leaks.
    """
    import tensorflow as tf

    tf.keras.mixed_precision.set_global_policy("float32")
    fp32_mt = build_cubeguide_multitask_model(
        input_size=input_size,
        max_faces=max_faces,
        alpha=alpha,
        num_sticker_classes=num_sticker_classes,
        weights=None,
    )
    src_layers = {layer.name: layer for layer in multitask_model.layers}
    copied = 0
    for layer in fp32_mt.layers:
        src = src_layers.get(layer.name)
        if src is None:
            raise RuntimeError(f"Layer mismatch rebuilding FP32 model: missing '{layer.name}'")
        sw = src.get_weights()
        dw = layer.get_weights()
        if len(sw) != len(dw):
            raise RuntimeError(f"Weight count mismatch on layer '{layer.name}': {len(sw)} vs {len(dw)}")
        if sw:
            cast_w = [np.asarray(w, dtype=np.float32) for w in sw]
            for cw, ref in zip(cast_w, dw):
                if cw.shape != ref.shape:
                    raise RuntimeError(f"Weight shape mismatch on '{layer.name}': {cw.shape} vs {ref.shape}")
            layer.set_weights(cast_w)
            copied += 1
        if str(layer.compute_dtype) != "float32" or str(layer.variable_dtype) != "float32":
            raise RuntimeError(f"Layer '{layer.name}' is not pure float32: compute={layer.compute_dtype} var={layer.variable_dtype}")
    if copied == 0:
        raise RuntimeError("No weights were copied into the rebuilt FP32 inference model!")
    return extract_android_inference_model(fp32_mt)


# ---------------------------------------------------------------------------
# Realistic Data Augmentation (Geometry-Safe)
# ---------------------------------------------------------------------------
def augment_image_and_targets(
    img_arr: np.ndarray,
    faces: List[FaceAnnotation],
    cube_bbox: Optional[List[float]],
    aug_cfg: Dict,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Tuple[np.ndarray, List[FaceAnnotation], Optional[List[float]]]:
    from PIL import Image, ImageEnhance, ImageFilter

    img = Image.fromarray(img_arr.astype(np.uint8))
    w, h = img.size

    # Photometric augmentations (preserve exact geometry & colors within safe bounds)
    b_lo, b_hi = aug_cfg.get("brightness_range", [0.65, 1.35])
    c_lo, c_hi = aug_cfg.get("contrast_range", [0.75, 1.30])
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(b_lo, b_hi))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(c_lo, c_hi))

    if rng.random() < aug_cfg.get("blur_prob", 0.20):
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.5)))

    arr = np.asarray(img, dtype=np.float32)

    # Directional shadow gradient
    if rng.random() < aug_cfg.get("shadow_prob", 0.35):
        angle = rng.uniform(0, 2 * math.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = (xx / w - 0.5) * math.cos(angle) + (yy / h - 0.5) * math.sin(angle)
        shade = np.clip(1.0 + proj * rng.uniform(0.25, 0.55), 0.52, 1.12)[..., None]
        arr *= shade

    # Sensor noise
    n_lo, n_hi = aug_cfg.get("noise_std_range", [0.0, 12.0])
    n_std = rng.uniform(n_lo, n_hi)
    if n_std > 0.5:
        arr += np_rng.normal(0.0, n_std, arr.shape)

    # Specular glare spot (adds slight realistic reflection without altering geometric labels)
    if rng.random() < aug_cfg.get("glare_prob", 0.25):
        gx, gy = rng.uniform(0.15 * w, 0.85 * w), rng.uniform(0.15 * h, 0.85 * h)
        rad = rng.uniform(0.04 * min(w, h), 0.12 * min(w, h))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        g = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * rad * rad))[..., None]
        arr += g * rng.uniform(70.0, 145.0)

    # Horizontal flip (flips normalized x -> 1-x and reorders CW corners cleanly)
    out_faces = faces
    out_bbox = cube_bbox
    if rng.random() < 0.5:
        arr = arr[:, ::-1, :]
        if out_bbox is not None:
            x1, y1, x2, y2 = out_bbox
            out_bbox = [max(0.0, 1.0 - x2), y1, min(1.0, 1.0 - x1), y2]
        flipped_faces = []
        for fa in out_faces:
            pts = [(1.0 - x, y) for (x, y) in fa.corners_norm]
            # Re-order clockwise starting at top-left after horizontal mirror
            mx = sum(p[0] for p in pts) / 4.0
            my = sum(p[1] for p in pts) / 4.0
            pts_cw = sorted(pts, key=lambda p: math.atan2(p[1] - my, p[0] - mx))
            tl = min(range(4), key=lambda i: pts_cw[i][0] + pts_cw[i][1])
            pts_cw = pts_cw[tl:] + pts_cw[:tl]
            flipped_faces.append(FaceAnnotation(pts_cw, fa.occlusion_score, fa.center_color, fa.stickers_9))
        out_faces = flipped_faces

    return np.clip(arr, 0.0, 255.0).astype(np.float32), out_faces, out_bbox


# ---------------------------------------------------------------------------
# Explicit Supervision Masks, Domain-Balanced Sampling & Resumable Checkpoints
# ---------------------------------------------------------------------------
def sample_bucket_name(rec: SampleRecord) -> str:
    if rec.is_negative:
        return "hard_negative"
    if rec.domain == "real":
        if not rec.has_cube_bbox and not (rec.has_face_corners and rec.faces):
            return "unlabeled_unknown"
        return "studio_cutout" if rec.background_tag == "masked_black_studio" else "real_in_the_wild"
    if rec.domain == "synthetic_pbr":
        return "synthetic_pbr"
    if rec.domain == "synthetic_procedural":
        return "synthetic_procedural"
    return "unlabeled_unknown"


def _resolve_sample_weight(rec: SampleRecord, cfg: Optional[Dict]) -> float:
    sw_cfg = (cfg or {}).get("sample_weights") or {}
    bucket = sample_bucket_name(rec)
    defaults = {
        "real_in_the_wild": 2.0,
        "studio_cutout": 0.35,
        "synthetic_pbr": 1.2,
        "synthetic_procedural": 1.0,
        "hard_negative": 1.5,
        "unlabeled_unknown": 0.0,
    }
    return float(sw_cfg.get(bucket, defaults.get(bucket, 1.0)))


def encode_batch_targets_with_masks(
    batch: List[SampleRecord],
    max_faces: int,
    num_sticker_classes: int,
    cfg: Optional[Dict] = None,
):
    """
    Returns independent supervision masks so missing labels NEVER act as negatives:
      (y_faces, m_corners, y_bbox, m_bbox, y_stickers, m_stickers, w_sample, m_cube_cls, m_face_cls)
    """
    bs = len(batch)
    y_faces = np.zeros((bs, max_faces, 11), dtype=np.float32)
    m_corners = np.zeros((bs, max_faces), dtype=np.float32)
    y_bbox = np.zeros((bs, 5), dtype=np.float32)
    m_bbox = np.zeros((bs,), dtype=np.float32)
    y_stickers = np.zeros((bs, max_faces, 9), dtype=np.int32)
    m_stickers = np.zeros((bs, max_faces), dtype=np.float32)
    w_sample = np.zeros((bs,), dtype=np.float32)
    m_cube_cls = np.zeros((bs,), dtype=np.float32)
    m_face_cls = np.zeros((bs,), dtype=np.float32)

    for i, rec in enumerate(batch):
        w_sample[i] = _resolve_sample_weight(rec, cfg)

        if rec.is_negative:
            y_bbox[i, 0] = 0.0
            m_cube_cls[i] = 1.0
            m_bbox[i] = 0.0
            m_face_cls[i] = 1.0
            continue

        if rec.has_cube_bbox and rec.cube_bbox_norm is not None:
            y_bbox[i, 0] = 1.0
            y_bbox[i, 1:5] = np.clip(rec.cube_bbox_norm, 0.0, 1.0)
            m_cube_cls[i] = 1.0
            m_bbox[i] = 1.0

        # Order visible faces by top-left corner for deterministic slot assignment
        sorted_faces = sorted(rec.faces, key=lambda fa: (fa.corners_norm[0][1], fa.corners_norm[0][0]))[:max_faces]
        if rec.has_face_corners and sorted_faces:
            m_face_cls[i] = 1.0
            for s, fa in enumerate(sorted_faces):
                y_faces[i, s, 0] = 1.0
                y_faces[i, s, 1] = float(np.clip(fa.occlusion_score, 0.0, 1.0))
                y_faces[i, s, 2] = 1.0 - float(np.clip(fa.occlusion_score, 0.0, 0.6))
                for k, (px, py) in enumerate(fa.corners_norm):
                    y_faces[i, s, 3 + 2 * k] = float(np.clip(px, 0.0, 1.0))
                    y_faces[i, s, 4 + 2 * k] = float(np.clip(py, 0.0, 1.0))
                m_corners[i, s] = 1.0
                if rec.has_sticker_labels and len(fa.stickers_9) == 9:
                    for t_idx, col_name in enumerate(fa.stickers_9):
                        y_stickers[i, s, t_idx] = STICKER_COLOR_TO_ID.get(col_name.lower(), num_sticker_classes - 1)
                    m_stickers[i, s] = 1.0

    return y_faces, m_corners, y_bbox, m_bbox, y_stickers, m_stickers, w_sample, m_cube_cls, m_face_cls


def encode_batch_targets(batch: List[SampleRecord], max_faces: int, num_sticker_classes: int):
    """Backward-compatible 7-tuple wrapper around encode_batch_targets_with_masks."""
    return encode_batch_targets_with_masks(batch, max_faces, num_sticker_classes)[:7]


def compute_masked_losses_np(
    p_faces: np.ndarray,
    p_bbox: np.ndarray,
    p_stk: np.ndarray,
    targets,
    lw: Dict[str, float],
) -> Dict[str, float]:
    """Pure-NumPy mirror of TensorFlow compute_loss for deterministic unit-testing without TF."""
    y_faces, m_corners, y_bbox, m_bbox, y_stickers, m_stickers, w_sample, m_cube_cls, m_face_cls = targets
    eps = 1e-6
    pf = np.clip(p_faces.astype(np.float32), eps, 1.0 - eps)
    pb = np.clip(p_bbox.astype(np.float32), eps, 1.0 - eps)

    bce_face = -(y_faces[:, :, 0] * np.log(pf[:, :, 0]) + (1.0 - y_faces[:, :, 0]) * np.log(1.0 - pf[:, :, 0]))
    l_face_cls = float(np.sum(np.mean(bce_face, axis=1) * m_face_cls * w_sample) / max(float(np.sum(m_face_cls * w_sample)), eps))

    diff = np.abs(pf[:, :, 3:11] - y_faces[:, :, 3:11])
    corner_err = np.mean(np.where(diff < 0.05, 0.5 * diff * diff / 0.05, diff - 0.025), axis=-1)
    l_corners = float(np.sum(corner_err * m_corners * w_sample[:, None]) / max(float(np.sum(m_corners * w_sample[:, None])), eps))

    l_occ = float(np.sum(np.square(pf[:, :, 1] - y_faces[:, :, 1]) * m_corners) / max(float(np.sum(m_corners)), eps))
    bce_lm = -(y_faces[:, :, 2] * np.log(pf[:, :, 2]) + (1.0 - y_faces[:, :, 2]) * np.log(1.0 - pf[:, :, 2]))
    l_lm = float(np.sum(bce_lm * m_corners) / max(float(np.sum(m_corners)), eps))

    bce_cube = -(y_bbox[:, 0] * np.log(pb[:, 0]) + (1.0 - y_bbox[:, 0]) * np.log(1.0 - pb[:, 0]))
    l_cube_cls = float(np.sum(bce_cube * m_cube_cls * w_sample) / max(float(np.sum(m_cube_cls * w_sample)), eps))
    l_cube_box = float(np.sum(np.mean(np.abs(pb[:, 1:5] - y_bbox[:, 1:5]), axis=-1) * m_bbox * w_sample) / max(float(np.sum(m_bbox * w_sample)), eps))

    logits = p_stk.astype(np.float32)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True) + eps)
    gathered = np.take_along_axis(log_probs, y_stickers[..., None], axis=-1)[..., 0]
    ce_stk = -gathered
    l_stk = float(np.sum(np.mean(ce_stk, axis=-1) * m_stickers) / max(float(np.sum(m_stickers)), eps))

    face_loss = (
        lw["face_presence_bce"] * l_face_cls
        + lw["face_corner_wing"] * l_corners
        + lw["face_occlusion_mse"] * l_occ
        + lw["face_landmark_conf_bce"] * l_lm
    )
    aux_loss = lw["cube_presence_bce"] * l_cube_cls + lw["cube_bbox_l1"] * l_cube_box + lw["sticker_ce"] * l_stk
    return {
        "face_presence_bce": l_face_cls,
        "face_corner_wing": l_corners,
        "cube_presence_bce": l_cube_cls,
        "cube_bbox_l1": l_cube_box,
        "sticker_ce": l_stk,
        "face_loss": float(face_loss),
        "aux_loss": float(aux_loss),
        "total_loss": float(face_loss + aux_loss),
    }


def build_balanced_epoch_schedule(
    train_recs: List[SampleRecord],
    cfg: Dict,
    epoch: int,
    seed: int = 42,
    epoch_size: Optional[int] = None,
) -> List[SampleRecord]:
    """
    Deterministic, domain-balanced epoch schedule.
    Caps black-bg studio cutouts at configured share (~16%) and strictly excludes unlabeled unknowns.
    """
    s_cfg = cfg.get("sampling") or {}
    target_n = int(epoch_size or s_cfg.get("epoch_size", 6400))
    shares = {
        "studio_cutout": float(s_cfg.get("studio_cutout_share", 0.16)),
        "real_in_the_wild": float(s_cfg.get("real_in_the_wild_share", 0.22)),
        "synthetic_pbr": float(s_cfg.get("synthetic_pbr_share", 0.42)),
        "synthetic_procedural": float(s_cfg.get("synthetic_procedural_share", 0.12)),
        "hard_negative": float(s_cfg.get("hard_negative_share", 0.08)),
    }
    pools: Dict[str, List[SampleRecord]] = defaultdict(list)
    for r in train_recs:
        b = sample_bucket_name(r)
        if b == "unlabeled_unknown":
            continue
        pools[b].append(r)

    active_buckets = {k: v for k, v in shares.items() if pools.get(k)}
    if not active_buckets:
        raise RuntimeError("No supervised training records available for balanced sampling!")
    w_sum = sum(active_buckets.values())
    quotas: Dict[str, int] = {}
    rem = target_n
    keys = list(active_buckets.keys())
    for k in keys[:-1]:
        q = int(round(target_n * active_buckets[k] / w_sum))
        quotas[k] = q
        rem -= q
    quotas[keys[-1]] = max(0, rem)

    rng = random.Random(seed * 1009 + epoch)
    selected: List[SampleRecord] = []
    for k, q in quotas.items():
        pool = list(pools[k])
        offset = (epoch * q) % len(pool)
        rng.shuffle(pool)
        cycled = [pool[(offset + i) % len(pool)] for i in range(q)]
        selected.extend(cycled)
    rng.shuffle(selected)
    return selected


def summarize_epoch_distribution(epoch_recs: List[SampleRecord], cfg: Dict) -> Dict:
    raw_counts: Dict[str, int] = defaultdict(int)
    w_cube_cls: Dict[str, float] = defaultdict(float)
    w_bbox: Dict[str, float] = defaultdict(float)
    w_face_cls: Dict[str, float] = defaultdict(float)
    w_corners: Dict[str, float] = defaultdict(float)
    for r in epoch_recs:
        b = sample_bucket_name(r)
        w = _resolve_sample_weight(r, cfg)
        raw_counts[b] += 1
        if r.has_cube_supervision:
            w_cube_cls[b] += w
        if r.has_cube_bbox and r.cube_bbox_norm is not None:
            w_bbox[b] += w
        if r.has_face_supervision:
            w_face_cls[b] += w
        if r.has_face_corners and r.faces:
            w_corners[b] += w
    n = max(len(epoch_recs), 1)
    def _shares(d):
        tot = sum(d.values())
        return {k: round(v / tot, 4) for k, v in sorted(d.items())} if tot > 0 else {}
    return {
        "epoch_size": len(epoch_recs),
        "raw_counts": dict(sorted(raw_counts.items())),
        "raw_shares": {k: round(v / n, 4) for k, v in sorted(raw_counts.items())},
        "unlabeled_excluded_count": raw_counts.get("unlabeled_unknown", 0),
        "effective_loss_shares": {
            "cube_presence_bce": _shares(w_cube_cls),
            "cube_bbox_l1": _shares(w_bbox),
            "face_presence_bce": _shares(w_face_cls),
            "face_corner_wing": _shares(w_corners),
        },
    }


def load_resized_rgb(path: pathlib.Path, input_size: int) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((input_size, input_size), Image.BILINEAR), dtype=np.float32)


def _compute_loss_components_tf(preds, y_faces, m_corners, y_bbox, m_bbox, y_stickers, m_stickers, w_sample, m_cube_cls, m_face_cls, lw):
    import tensorflow as tf

    p_faces = tf.cast(preds["face_keypoint_slots"], tf.float32)
    p_bbox = tf.cast(preds["cube_bbox"], tf.float32)
    p_stk = tf.cast(preds["sticker_logits"], tf.float32)

    # Explicit independent masks — NEVER infer negatives or face supervision from y_bbox == 0!
    bce_face = tf.keras.backend.binary_crossentropy(y_faces[:, :, 0], p_faces[:, :, 0])
    l_face_cls = tf.reduce_sum(tf.reduce_mean(bce_face, axis=1) * m_face_cls * w_sample) / (tf.reduce_sum(m_face_cls * w_sample) + 1e-6)

    diff = tf.abs(p_faces[:, :, 3:11] - y_faces[:, :, 3:11])
    corner_err = tf.reduce_mean(tf.where(diff < 0.05, 0.5 * diff * diff / 0.05, diff - 0.025), axis=-1)
    l_corners = tf.reduce_sum(corner_err * m_corners * w_sample[:, None]) / (tf.reduce_sum(m_corners * w_sample[:, None]) + 1e-6)

    l_occ = tf.reduce_sum(tf.square(p_faces[:, :, 1] - y_faces[:, :, 1]) * m_corners) / (tf.reduce_sum(m_corners) + 1e-6)
    l_lm = tf.reduce_sum(tf.keras.backend.binary_crossentropy(y_faces[:, :, 2], p_faces[:, :, 2]) * m_corners) / (tf.reduce_sum(m_corners) + 1e-6)

    bce_cube = tf.keras.backend.binary_crossentropy(y_bbox[:, 0], p_bbox[:, 0])
    l_cube_cls = tf.reduce_sum(bce_cube * m_cube_cls * w_sample) / (tf.reduce_sum(m_cube_cls * w_sample) + 1e-6)
    l_cube_box = tf.reduce_sum(tf.reduce_mean(tf.abs(p_bbox[:, 1:5] - y_bbox[:, 1:5]), axis=-1) * m_bbox * w_sample) / (tf.reduce_sum(m_bbox * w_sample) + 1e-6)

    ce_stk = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y_stickers, logits=p_stk)
    l_stk = tf.reduce_sum(tf.reduce_mean(ce_stk, axis=-1) * m_stickers) / (tf.reduce_sum(m_stickers) + 1e-6)

    face_loss = (
        lw["face_presence_bce"] * l_face_cls
        + lw["face_corner_wing"] * l_corners
        + lw["face_occlusion_mse"] * l_occ
        + lw["face_landmark_conf_bce"] * l_lm
    )
    aux_loss = lw["cube_presence_bce"] * l_cube_cls + lw["cube_bbox_l1"] * l_cube_box + lw["sticker_ce"] * l_stk
    return face_loss, aux_loss, face_loss + aux_loss


def _serialize_rng_state(rng: random.Random, np_rng: np.random.Generator) -> Dict:
    return {
        "python_rng": json.dumps(rng.getstate(), default=lambda o: list(o) if isinstance(o, tuple) else o),
        "np_rng": json.dumps(np_rng.bit_generator.state),
    }


def _restore_rng_state(rng: random.Random, np_rng: np.random.Generator, st: Dict) -> None:
    def _to_tuple(obj):
        if isinstance(obj, list):
            return tuple(_to_tuple(x) for x in obj)
        return obj
    if st.get("python_rng"):
        rng.setstate(_to_tuple(json.loads(st["python_rng"])))
    if st.get("np_rng"):
        np_rng.bit_generator.state = json.loads(st["np_rng"])


def run_resume_smoke_test(args: argparse.Namespace) -> int:
    """Runs a tiny 2-step checkpoint save/restore smoke test verifying optimizer iterations recover."""
    import tensorflow as tf

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    input_size, max_faces, num_stk = int(cfg["input_size"]), int(cfg["max_faces"]), int(cfg["num_sticker_classes"])
    lw = cfg["loss_weights"]
    ckpt_dir = args.checkpoint_dir / "tf_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    m1 = build_cubeguide_multitask_model(input_size, max_faces, float(cfg["alpha"]), num_stk, weights=None)
    opt1 = tf.keras.optimizers.AdamW(learning_rate=float(cfg["initial_learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    ep1 = tf.Variable(0, dtype=tf.int64)
    step1 = tf.Variable(0, dtype=tf.int64)
    ck1 = tf.train.Checkpoint(model=m1, optimizer=opt1, epoch=ep1, global_step=step1)
    mgr1 = tf.train.CheckpointManager(ck1, str(ckpt_dir), max_to_keep=1)

    recs = [r for r in load_manifest_jsonl(args.manifest) if r.split == "train" and r.has_face_corners][:2]
    bx = np.stack([load_resized_rgb(args.dataset_root / r.image_path, input_size) for r in recs], axis=0)
    targets = encode_batch_targets_with_masks(recs, max_faces, num_stk, cfg)
    for _ in range(2):
        with tf.GradientTape() as tape:
            _, _, loss = _compute_loss_components_tf(m1(bx, training=True), *targets, lw)
        grads = tape.gradient(loss, m1.trainable_variables)
        opt1.apply_gradients(zip(grads, m1.trainable_variables))
        step1.assign_add(1)
    ep1.assign(1)
    saved_path = mgr1.save()
    it_before = int(opt1.iterations.numpy())
    if it_before != 2:
        raise RuntimeError(f"Expected 2 optimizer iterations before save, got {it_before}")

    m2 = build_cubeguide_multitask_model(input_size, max_faces, float(cfg["alpha"]), num_stk, weights=None)
    opt2 = tf.keras.optimizers.AdamW(learning_rate=float(cfg["initial_learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    ep2 = tf.Variable(0, dtype=tf.int64)
    step2 = tf.Variable(0, dtype=tf.int64)
    ck2 = tf.train.Checkpoint(model=m2, optimizer=opt2, epoch=ep2, global_step=step2)
    ck2.restore(saved_path).expect_partial()
    if int(opt2.iterations.numpy()) != 2 or int(step2.numpy()) != 2 or int(ep2.numpy()) != 1:
        raise RuntimeError(
            f"Resume restore failed: opt_it={int(opt2.iterations.numpy())} step={int(step2.numpy())} ep={int(ep2.numpy())}"
        )
    # Run 1 resumed step
    with tf.GradientTape() as tape:
        _, _, loss2 = _compute_loss_components_tf(m2(bx, training=True), *targets, lw)
    opt2.apply_gradients(zip(tape.gradient(loss2, m2.trainable_variables), m2.trainable_variables))
    step2.assign_add(1)
    if int(opt2.iterations.numpy()) != 3:
        raise RuntimeError(f"Resumed step did not advance optimizer iterations to 3: {int(opt2.iterations.numpy())}")
    print(f"[RESUME SMOKE TEST PASSED] restored opt_it=2 -> resumed opt_it=3 (does NOT prove convergence)")
    return 0


def run_training(args: argparse.Namespace) -> int:
    import tensorflow as tf

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    accel = detect_and_verify_accelerator(allow_cpu_smoke_test=args.allow_cpu_smoke_test)
    if args.allow_cpu_smoke_test and accel["gpu_count"] == 0 and args.epochs > 2:
        print("[GUARD] Capping CPU smoke-test epochs to 2.")
        args.epochs = 2

    use_fp16 = bool(cfg.get("use_mixed_precision_on_gpu", True) and accel["gpu_count"] > 0)
    if use_fp16:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("[INFO] Enabled mixed_float16 precision on GPU (LossScaleOptimizer active)")

    summary = verify_dataset_completeness(args.manifest, args.dataset_root)
    print(f"[PREFLIGHT OK] {summary}")

    records = load_manifest_jsonl(args.manifest)
    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split == "val" and r.supervision_status != "unlabeled_unknown"]
    print(f"Loaded manifest: train_total={len(train_recs)} | val_supervised={len(val_recs)}")
    if not train_recs or not val_recs:
        print("Empty train or supervised val split!", file=sys.stderr)
        return 2

    input_size = int(cfg["input_size"])
    max_faces = int(cfg["max_faces"])
    num_stk = int(cfg["num_sticker_classes"])
    batch_size = int(args.batch_size or cfg["batch_size"])
    total_epochs = int(args.epochs or cfg["epochs"])
    lw = cfg["loss_weights"]

    ckpt_dir: pathlib.Path = args.checkpoint_dir
    tf_ckpt_dir = ckpt_dir / "tf_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tf_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best_model.keras"
    state_path = ckpt_dir / "training_state.json"

    model = build_cubeguide_multitask_model(input_size=input_size, max_faces=max_faces, alpha=float(cfg["alpha"]), num_sticker_classes=num_stk)
    base_opt = tf.keras.optimizers.AdamW(learning_rate=float(cfg["initial_learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    optimizer = tf.keras.mixed_precision.LossScaleOptimizer(base_opt) if use_fp16 else base_opt

    ep_var = tf.Variable(0, dtype=tf.int64, name="epoch")
    step_var = tf.Variable(0, dtype=tf.int64, name="global_step")
    best_var = tf.Variable(float("inf"), dtype=tf.float32, name="best_val_face_loss")
    ckpt = tf.train.Checkpoint(model=model, optimizer=optimizer, epoch=ep_var, global_step=step_var, best_val_face_loss=best_var)
    ckpt_mgr = tf.train.CheckpointManager(ckpt, str(tf_ckpt_dir), max_to_keep=2)

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    start_epoch = 0
    best_val_face_loss = float("inf")
    best_val_nme = None
    epochs_no_improve = 0
    history: List[Dict] = []

    if ckpt_mgr.latest_checkpoint and state_path.exists() and not args.fresh:
        print(f"[RESUME] Restoring native TF checkpoint {ckpt_mgr.latest_checkpoint} ...")
        ckpt.restore(ckpt_mgr.latest_checkpoint).expect_partial()
        st = json.loads(state_path.read_text(encoding="utf-8"))
        start_epoch = int(ep_var.numpy())
        best_val_face_loss = float(best_var.numpy())
        best_val_nme = st.get("best_val_nme")
        epochs_no_improve = int(st.get("epochs_no_improve", 0))
        history = list(st.get("history", []))
        _restore_rng_state(rng, np_rng, st.get("rng_state") or {})
        print(
            f"[RESUME] epoch={start_epoch + 1}/{total_epochs} | global_step={int(step_var.numpy())} "
            f"| opt_iterations={int(optimizer.iterations.numpy())} | best_val_face_loss={best_val_face_loss:.4f}"
        )

    dataset_root = args.dataset_root

    def make_batch(items: List[SampleRecord], is_train: bool):
        xs = np.empty((len(items), input_size, input_size, 3), dtype=np.float32)
        adj_items: List[SampleRecord] = []
        for idx, rec in enumerate(items):
            arr = load_resized_rgb(dataset_root / rec.image_path, input_size)
            if is_train:
                arr, faces_a, bbox_a = augment_image_and_targets(arr, rec.faces, rec.cube_bbox_norm, cfg["augmentation"], rng, np_rng)
                adj_items.append(SampleRecord(**{**rec.__dict__, "faces": faces_a, "cube_bbox_norm": bbox_a}))
            else:
                adj_items.append(rec)
            xs[idx] = arr
        return xs, encode_batch_targets_with_masks(adj_items, max_faces, num_stk, cfg)

    patience = int(cfg["early_stopping_patience"])
    lr0 = float(cfg["initial_learning_rate"])
    lr_min = float(cfg["min_learning_rate"])

    for epoch in range(start_epoch, total_epochs):
        prog = epoch / max(1, total_epochs - 1)
        lr = lr_min + 0.5 * (lr0 - lr_min) * (1.0 + math.cos(math.pi * prog))
        (base_opt if use_fp16 else optimizer).learning_rate.assign(lr)

        epoch_recs = build_balanced_epoch_schedule(train_recs, cfg, epoch=epoch, seed=seed)
        dist = summarize_epoch_distribution(epoch_recs, cfg)
        print(f"[EPOCH {epoch + 1} SAMPLING] size={dist['epoch_size']} shares={dist['raw_shares']} unlabeled_in_epoch={dist['unlabeled_excluded_count']}")

        t_face_losses, t_aux_losses, t_total_losses = [], [], []
        for b_start in range(0, len(epoch_recs), batch_size):
            batch_items = epoch_recs[b_start : b_start + batch_size]
            if not batch_items:
                continue
            bx, targets = make_batch(batch_items, is_train=True)
            with tf.GradientTape() as tape:
                preds = model(bx, training=True)
                f_loss, a_loss, tot_loss = _compute_loss_components_tf(preds, *targets, lw)
                opt_loss = optimizer.get_scaled_loss(tot_loss) if use_fp16 else tot_loss
            grads = tape.gradient(opt_loss, model.trainable_variables)
            if use_fp16:
                grads = optimizer.get_unscaled_gradients(grads)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            step_var.assign_add(1)
            t_face_losses.append(float(f_loss.numpy()))
            t_aux_losses.append(float(a_loss.numpy()))
            t_total_losses.append(float(tot_loss.numpy()))

        v_face_losses, v_aux_losses, v_total_losses = [], [], []
        val_nmes: List[float] = []
        val_neg_tot = val_neg_fp = 0
        for b_start in range(0, len(val_recs), batch_size):
            batch_items = val_recs[b_start : b_start + batch_size]
            bx, targets = make_batch(batch_items, is_train=False)
            preds = model(bx, training=False)
            f_loss, a_loss, tot_loss = _compute_loss_components_tf(preds, *targets, lw)
            v_face_losses.append(float(f_loss.numpy()))
            v_aux_losses.append(float(a_loss.numpy()))
            v_total_losses.append(float(tot_loss.numpy()))

            pf_np = np.asarray(preds["face_keypoint_slots"], dtype=np.float32)
            for bi, rec in enumerate(batch_items):
                if rec.is_negative:
                    val_neg_tot += 1
                    if any(float(s[0]) >= 0.55 and float(s[1]) <= 0.45 and float(s[2]) >= 0.35 for s in pf_np[bi]):
                        val_neg_fp += 1
                elif rec.has_face_corners and rec.faces:
                    for gt_f in rec.faces[:max_faces]:
                        best_slot = max(pf_np[bi], key=lambda s: float(s[0]))
                        pts = [(float(best_slot[3 + 2 * k]), float(best_slot[4 + 2 * k])) for k in range(4)]
                        val_nmes.append(compute_corner_nme(pts, gt_f.corners_norm))

        tr_tot = float(np.mean(t_total_losses)) if t_total_losses else float("nan")
        va_face = float(np.mean(v_face_losses)) if v_face_losses else float("nan")
        va_aux = float(np.mean(v_aux_losses)) if v_aux_losses else float("nan")
        va_tot = float(np.mean(v_total_losses)) if v_total_losses else float("nan")
        va_nme = round(float(np.mean(val_nmes)), 5) if val_nmes else None
        va_neg_fp = round(val_neg_fp / max(val_neg_tot, 1), 4) if val_neg_tot else None

        # Select best checkpoint STRICTLY by deployed `face_keypoint_slots` val loss
        # (never letting stripped auxiliary heads dominate selection!)
        improved = va_face < best_val_face_loss
        if improved:
            best_val_face_loss = va_face
            best_val_nme = va_nme
            best_var.assign(va_face)
            epochs_no_improve = 0
            model.save(best_path)
        else:
            epochs_no_improve += 1

        ep_var.assign(epoch + 1)
        ckpt_mgr.save()
        history.append({
            "epoch": epoch + 1,
            "global_step": int(step_var.numpy()),
            "lr": round(lr, 7),
            "train_loss": round(tr_tot, 5),
            "train_face_loss": round(float(np.mean(t_face_losses)), 5) if t_face_losses else None,
            "val_face_loss": round(va_face, 5),
            "val_aux_loss": round(va_aux, 5),
            "val_total_loss": round(va_tot, 5),
            "val_corner_nme_synthetic": va_nme,
            "val_hard_neg_fp_rate_procedural": va_neg_fp,
            "sampling_shares": dist["raw_shares"],
        })
        state_path.write_text(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "global_step": int(step_var.numpy()),
                    "optimizer_iterations": int(optimizer.iterations.numpy()),
                    "best_val_face_loss": best_val_face_loss,
                    "best_val_nme": best_val_nme,
                    "selection_metric": "val_face_loss (deployed face_keypoint_slots head only)",
                    "epochs_no_improve": epochs_no_improve,
                    "accelerator": accel,
                    "config": cfg,
                    "rng_state": _serialize_rng_state(rng, np_rng),
                    "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "history": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"Epoch {epoch + 1:03d}/{total_epochs} | lr={lr:.6f} | tr={tr_tot:.4f} "
            f"| val_face={va_face:.4f} (nme_syn={va_nme}, neg_fp={va_neg_fp}) "
            f"| val_aux={va_aux:.4f} {'*BEST*' if improved else ''}",
            flush=True,
        )

        if epochs_no_improve >= patience:
            print(f"[EARLY STOP] No val_face_loss improvement for {patience} epochs.")
            break

    print(f"Training complete. Best checkpoint: {best_path} (best_val_face_loss={best_val_face_loss:.4f})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CubeGuide MobileNetV3-Small Multi-Task Trainer")
    parser.add_argument("--manifest", type=pathlib.Path, help="Path to unified_manifest.jsonl")
    parser.add_argument("--dataset-root", type=pathlib.Path, default=REPO_ROOT, help="Base dir for manifest relative paths")
    parser.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint-dir", type=pathlib.Path, default=REPO_ROOT / "ml" / "checkpoints")
    parser.add_argument("--validate-splits", action="store_true")
    parser.add_argument("--check-near-dups", action="store_true", help="Also count cross-split Hamming<=5 pairs")
    parser.add_argument("--smoke-test-resume", action="store_true", help="Run 2-step TF checkpoint save/restore check")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoint and train from scratch")
    parser.add_argument("--allow-cpu-smoke-test", action="store_true", help="Allow tiny <=2-epoch CPU smoke test ONLY")
    args = parser.parse_args()

    if not args.manifest:
        print("CubeGuide MobileNetV3-Small Multi-Task Trainer ready.")
        print("Run full GPU training in Google Colab using ml/CubeGuide_MobileNetV3_Colab_Training.ipynb.")
        return 0

    if not args.manifest.exists():
        print(f"Manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    if args.validate_splits:
        recs = load_manifest_jsonl(args.manifest)
        report = validate_manifest_integrity(recs, report_near_dups=args.check_near_dups)
        print(json.dumps(report, indent=2))
        print("ZERO_LEAKAGE_VERIFIED=true")
        if not args.train and not args.smoke_test_resume:
            return 0

    if args.smoke_test_resume:
        return run_resume_smoke_test(args)

    if args.train:
        return run_training(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
