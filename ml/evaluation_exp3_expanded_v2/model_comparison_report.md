# CubeGuide Phase 3 — Model Comparison, Evaluation & Export Report

- **Evaluated UTC:** `2026-12-31T14:11:41.375311+00:00`
- **Selected Model:** `candidate_exp4_headcal` (`ml/checkpoints_exp4_headcal/best_model.keras`)
- **Selection Decision:** Selected candidate_exp4_headcal: improved ALL 3 primary val NME metrics (face-w 0.30375->0.30188, img-macro 0.29633->0.29399, grp-macro 0.28152->0.27595), improved expanded multi-orient val NME (0.33921->0.31112, grp 0.33115), and eliminated expanded hard-neg FPR (0.2593->0.0000, primary FPR=0.0000); disclosed tradeoff: primary val IoU@0.50 0.4101->0.3795 at strict 0.55 threshold.
- **Deployment Format:** `FP32 ONNX` (`4.0327 MB`, SHA-256 `4531ae8ba754779a76f8f4a3e64c49b939dae201c3d8e9fdb10dc6e6012d069e`, Keras parity max abs diff `3e-07`, host CPU mean `5.1 ms`)
- **TFLite Exports:** FP32 `4.0291 MB` (parity `3e-07`, 0 FP16 tensors, host `4.11 ms`) | INT8 `1.2774 MB` (parity diff `0.06144`, host `22.54 ms` — reference only)

## Primary Validation (Preserved Original Source-Annotated Val — Model Selection Partition)

| Model | Face Prec | Face Rec | IoU@0.50 | IoU@0.75 | Face-W NME | Img-Macro NME | Grp-Macro NME | Hard-Neg FP | Aux BBox IoU50 | Aux Sticker Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_exp2_cpu` | 0.4219 | 0.4101 | 0.4101 | 0.0356 | 0.30375 | 0.29633 | 0.28152 | 0.0 | 0.9253 | 0.1609 |
| `candidate_v1_sdr_1ep` | 0.4698 | 0.4596 | 0.4596 | 0.0521 | 0.30505 | 0.29753 | 0.27987 | 0.0 | 0.9266 | 0.1619 |
| `candidate_exp3_expanded_v2` | 0.3946 | 0.3818 | 0.3818 | 0.0322 | 0.30273 | 0.29527 | 0.28192 | 0.0 | 0.9183 | 0.163 |
| `candidate_exp4_headcal` | 0.3898 | 0.3795 | 0.3795 | 0.0264 | 0.30188 | 0.29399 | 0.27595 | 0.0 | 0.919 | 0.1602 |

## Expanded Multi-Orientation Validation (1,853 Source-Annotated Records incl. 1f/2f/3f All 6 Faces)

| Model | Face Prec | Face Rec | IoU@0.50 | Face-W NME | Grp-Macro NME | Hard-Neg FP | By Face Count | By Domain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `baseline_exp2_cpu` | 0.3958 | 0.3791 | 0.3791 | 0.33921 | 0.45748 | 0.2593 | `{'1f': 0.27532, '2f': 0.33483, '3f': 0.3541}` | `{'synthetic_pbr': 0.34343, 'synthetic_procedural': 0.29669}` |
| `candidate_v1_sdr_1ep` | 0.4371 | 0.4246 | 0.4246 | 0.33701 | 0.44206 | 0.2593 | `{'1f': 0.27113, '2f': 0.33435, '3f': 0.35102}` | `{'synthetic_pbr': 0.34129, 'synthetic_procedural': 0.29394}` |
| `candidate_exp3_expanded_v2` | 0.3907 | 0.3784 | 0.3784 | 0.31334 | 0.33699 | 0.0 | `{'1f': 0.24663, '2f': 0.31232, '3f': 0.3263}` | `{'synthetic_pbr': 0.31519, 'synthetic_procedural': 0.29477}` |
| `candidate_exp4_headcal` | 0.3854 | 0.3753 | 0.3753 | 0.31112 | 0.33115 | 0.0 | `{'1f': 0.2447, '2f': 0.30996, '3f': 0.32411}` | `{'synthetic_pbr': 0.31341, 'synthetic_procedural': 0.288}` |

## Held-Out Project Test & Expanded Multi-Orientation Test Slices

| Model | BOP PBR IoU50 / NME | Procedural IoU50 / NME | Real BBox Proxy P / R | Project Hard-Neg FP | Expanded v2 1f/2f/3f IoU50 / NME | Expanded Hard-Neg FP | Diagnostic SDR Pseudo-Val Grp NME |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_exp2_cpu` | 0.3869 / 0.30819 | 0.4494 / 0.29727 | 0.793 / 1.0 | 0.0 | 0.2417 / 0.49959 | 0.4909 | 0.45857 |
| `candidate_v1_sdr_1ep` | 0.4397 / 0.30973 | 0.4107 / 0.29722 | 0.8035 / 1.0 | 0.0 | 0.2717 / 0.48113 | 0.4545 | 0.40127 |
| `candidate_exp3_expanded_v2` | 0.3944 / 0.30641 | 0.2649 / 0.296 | 0.8035 / 1.0 | 0.0 | 0.3317 / 0.35708 | 0.0 | 0.33799 |
| `candidate_exp4_headcal` | 0.4057 / 0.30363 | 0.3185 / 0.28857 | 0.7895 / 1.0 | 0.0 | 0.3517 / 0.3497 | 0.0 | 0.30528 |
