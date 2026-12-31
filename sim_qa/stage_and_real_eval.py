import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_onnx_detector as ev

# 1. Run 285 real held-out photos on FP32 & FP16 and merge into onnx_eval_results.json
_, real_test = ev.load_existing_ml_test_records()
fp32 = ev.CubeDetectorRunner(ev.BUNDLED_FP32, num_threads=2)
real_fp32, _, _ = ev.evaluate_domain(fp32, real_test, ev.REPO_ROOT, use_zoom=True)
fp16 = ev.CubeDetectorRunner(ev.ARTIFACT_FP16, num_threads=2)
real_fp16, _, _ = ev.evaluate_domain(fp16, real_test, ev.REPO_ROOT, use_zoom=True)

res_path = ev.REPO_ROOT / "sim_qa/results/onnx_eval_results.json"
data = json.loads(res_path.read_text(encoding="utf-8"))
data["existing_real_wild_test_fp32"] = real_fp32
if data.get("fp16_comparison"):
    data["fp16_comparison"]["real_wild_fp16"] = real_fp16
res_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
print(
    f"Real test (N={real_fp32['pos_total']}): "
    f"FP32 recall50={real_fp32['recall_iou50']:.4f} recall75={real_fp32['recall_iou75']:.4f} "
    f"mean_iou={real_fp32['mean_iou_detected']:.4f} ms={real_fp32['latency_mean_ms']:.2f} | "
    f"FP16 recall50={real_fp16['recall_iou50']:.4f} ms={real_fp16['latency_mean_ms']:.2f}"
)

# 2. Stage clean emulator push bundle (30 E2E 6-face sessions + 40 hard negatives + all 8 sequences)
stage = ev.REPO_ROOT / "sim_qa/emu_stage"
if stage.exists():
    shutil.rmtree(stage)
stage.mkdir(parents=True)

e2e_lines = (ev.REPO_ROOT / "sim_qa/dataset/e2e_6face_manifest.jsonl").read_text(encoding="utf-8").splitlines()[:30]
(stage / "e2e_subset_manifest.jsonl").write_text("\n".join(e2e_lines) + "\n", encoding="utf-8")
for ln in e2e_lines:
    sess = json.loads(ln)
    for v in sess["views"]:
        src = ev.REPO_ROOT / "sim_qa/dataset" / v["image_rel_path"]
        dst = stage / v["image_rel_path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

hn_lines = [
    ln
    for ln in (ev.REPO_ROOT / "sim_qa/dataset/sim_images_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    if json.loads(ln).get("is_negative")
][:40]
(stage / "hard_neg_subset_manifest.jsonl").write_text("\n".join(hn_lines) + "\n", encoding="utf-8")
for ln in hn_lines:
    rec = json.loads(ln)
    src = ev.REPO_ROOT / "sim_qa/dataset" / rec["image_rel_path"]
    dst = stage / rec["image_rel_path"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

shutil.copytree(ev.REPO_ROOT / "sim_qa/dataset/sequences", stage / "sequences")
print("Staged sim_qa/emu_stage cleanly (30 E2E sessions + 40 hard negatives + 8 sequences)")
