# Phase 4 — Final Motorcycle Helmet Model Evaluation Report

**Date:** 2026-12-01  
**Hardware:** AMD Ryzen 5 5500U (6 CPU threads, CPU-only inference, Windows 11, PyTorch 2.14.0+cpu, Ultralytics 8.4.142)  
**Test Dataset:** `C:\Users\lenovo\.gemini\antigravity\scratch\EdgeVision_Helmet_YOLO_Prepared\test` (`238` untouched original images, `238` labels, `446` GT instances: `174 Helmet`, `272 NoHelmet`)

---

## 1. Models Evaluated & Integrity Verification

| Property | New Model (`best.pt`) | Original Model (`helmet_detector.pt`) |
|---|---|---|
| **Path** | `C:\Users\lenovo\.gemini\antigravity\scratch\helmet_experiments\yolo11n_edgevision_640_12ep\weights\best.pt` | `A:\Projects\ANPR_Complete_Project\Automatic_Number_Plate_Recognition\models\helmet_detector.pt` |
| **Architecture / Layers (fused)** | YOLO11n (`100` layers, `2,582,542` params, `6.4` GFLOPs) | YOLOv8n (`72` layers, `3,006,038` params, `8.1` GFLOPs) |
| **File Size** | `5,439,578` bytes (`5.19 MiB`) | `6,229,688` bytes (`5.94 MiB`) |
| **Class Mapping** | `{0: 'Helmet', 1: 'NoHelmet'}` | `{0: 'Hardhat', 1: 'NO-Hardhat'}` |
| **Recorded Training Dataset** | `EdgeVision_Helmet_YOLO_Prepared/data.yaml` (`12` epochs, `imgsz=640`) | `D:\dev\yolov5\datasets\Hard-Hats-2/data.yaml` (`epochs=2`, `imgsz=640`) |
| **SHA-256 (Pre = Post)** | `a9dce2a607d77bb950695552abe6d7147384ebf7feef52d3f96d4f37cedb19b5` | `05ed3a517485292d42d6eb6c9be3987ea51cd162e04807d2741eadcac8a19e6c` |

- **Integrity Verified (`integrity_verified_unchanged = true`):** Both `.pt` checkpoints, `data.yaml` (`30d86866...5e`), and all `238` `.txt` test labels (`labels_sha256 = c23b97c3...4e`) match pre- and post-evaluation. All `model.fuse()` calls occurred strictly in memory. Ultralytics automatically wrote a read-only `test/labels.cache` file during `model.val()`.

---

## 2. Class Mapping & Domain-Mismatch Limitation

- **Class-Index Compatibility:** Both models use semantic class `0 = protected head` (`Helmet` / `Hardhat`) and class `1 = unprotected head` (`NoHelmet` / `NO-Hardhat`), allowing automated metric calculation without label remapping.
- **Training Domain Mismatch:** Checkpoint inspection (`train_args.data`) confirms the original `helmet_detector.pt` was trained on construction hard hats (`D:\dev\yolov5\datasets\Hard-Hats-2/data.yaml`, recorded `epochs=2`), not motorcycle riders. Consequently, its low test performance reflects severe out-of-domain failure (e.g., yellow auto-rickshaw roofs resembling hardhats, and missing bare rider heads/scarves) rather than raw YOLOv8n capacity.

---

## 3. Standard Test-Set Evaluation (`model.val()`, `imgsz=640`, `batch=16`, CPU)

### Overall & Per-Class Metrics

| Model | Scope | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| **New (`best.pt`)** | **All (`446` GT)** | **0.898** | **0.867** | **0.882** | **0.904** | **0.606** |
| Original (`helmet_detector.pt`) | All (`446` GT) | 0.549 | 0.512 | 0.529 | 0.517 | 0.225 |
| **New (`best.pt`)** | **Helmet (`174` GT)** | **0.918** | **0.885** | **0.901** | **0.914** | **0.634** |
| Original (`helmet_detector.pt`) | Hardhat (`174` GT) | 0.388 | 0.707 | 0.501 | 0.568 | 0.227 |
| **New (`best.pt`)** | **NoHelmet (`272` GT)** | **0.878** | **0.849** | **0.863** | **0.894** | **0.578** |
| Original (`helmet_detector.pt`) | NO-Hardhat (`272` GT) | 0.709 | 0.316 | 0.437 | 0.466 | 0.223 |

- F1-Confidence peaks: **New `0.88` at `conf=0.439`** vs **Original `0.47` at `conf=0.193`**.
- **Ultralytics Confusion Matrices (`new_best_test/confusion_matrix.png`, `old_helmet_test/confusion_matrix.png`):**
  - **New (`best.pt`):** Helmet TP=`152` (misclassified as NoHelmet=`10`, missed=`12`); NoHelmet TP=`233` (misclassified as Helmet=`11`, missed=`28`); Background FP: `24` Helmet, `59` NoHelmet.
  - **Original (`helmet_detector.pt`):** Hardhat TP=`120` (misclassified=`4`, missed=`50`); NO-Hardhat TP=`66` (misclassified as Hardhat=`45`, missed=`161`); Background FP: `84` Hardhat, `20` NO-Hardhat.

---

## 4. Operational (`conf=0.35`, `IoU=0.50`) & 2D Scale-Tier Breakdown

### Tier Definition & Accounting Rules
- **Proxy Limitation:** Normalized bounding-box height (`bh = bbox_h / img_h`) is strictly a **2D image-scale proxy**, not physical camera-to-rider distance.
- **Tiers:** `Distant: bh < 0.08` (`156` GT) | `Medium: 0.08 <= bh < 0.16` (`251` GT) | `Close: bh >= 0.16` (`39` GT).
- **TP / FP / FN Attribution (`conf >= 0.35`, greedy highest-confidence 1-to-1 same-class match at `IoU >= 0.50`):**
  - **TP:** Matched prediction assigned to the **GT box's normalized `bh` tier**.
  - **FN:** Unmatched GT box assigned to the **GT box's normalized `bh` tier**.
  - **FP (No matching GT):** Prediction with no available same-class GT box at `IoU >= 0.50` (including cross-class swaps and background hallucinations) assigned to the **predicted box's normalized `pred_bh` tier**, guaranteeing `sum(TP)`, `sum(FP)`, and `sum(FN)` across tiers equal the overall operational totals.

### Overall & Per-Class at `conf=0.35`

| Model | Class | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| **New (`best.pt`)** | **All (`446`)** | **384** | **55** | **62** | **0.875** | **0.861** | **0.868** |
| Original (`helmet_detector.pt`) | All (`446`) | 127 | 79 | 319 | 0.617 | 0.285 | 0.390 |
| **New (`best.pt`)** | **Helmet (`174`)** | **155** | **18** | **19** | **0.896** | **0.891** | **0.893** |
| Original (`helmet_detector.pt`) | Hardhat (`174`) | 100 | 66 | 74 | 0.602 | 0.575 | 0.588 |
| **New (`best.pt`)** | **NoHelmet (`272`)** | **229** | **37** | **43** | **0.861** | **0.842** | **0.851** |
| Original (`helmet_detector.pt`) | NO-Hardhat (`272`) | 27 | 13 | 245 | 0.675 | **0.099** | 0.173 |

- **FP Cause Breakdown (`conf=0.35`):**
  - **New (`55` FPs):** `8` True Helmet -> NoHelmet, `8` True NoHelmet -> Helmet, `10` Background -> Helmet, `29` Background -> NoHelmet.
  - **Original (`79` FPs):** `2` True Helmet -> NoHelmet, `24` True NoHelmet -> Helmet, `42` Background -> Helmet, `11` Background -> NoHelmet.

### Scale-Tier Performance (`conf=0.35`, `IoU=0.50`)

| Tier (`GT`) | Model | TP | FP | FN | Precision | Recall | F1 | Helmet P / R | NoHelmet P / R |
|---|---|---|---|---|---|---|---|---|---|
| **Distant** `bh<0.08` (`156`) | **New** | **114** | **27** | **42** | **0.809** | **0.731** | **0.768** | 0.880 / 0.815 | 0.727 / 0.640 |
| Distant (`156`) | Original | 45 | 44 | 111 | 0.506 | 0.288 | 0.367 | 0.548 / 0.494 | 0.313 / 0.067 |
| **Medium** `0.08<=bh<0.16` (`251`) | **New** | **231** | **23** | **20** | **0.909** | **0.920** | **0.915** | 0.900 / 0.947 | 0.914 / 0.909 |
| Medium (`251`) | Original | 68 | 28 | 183 | 0.708 | 0.271 | 0.392 | 0.654 / 0.671 | 0.944 / 0.097 |
| **Close** `bh>=0.16` (`39`) | **New** | **39** | **5** | **0** | **0.886** | **1.000** | **0.940** | 0.944 / 1.000 | 0.846 / 1.000 |
| Close (`39`) | Original | 14 | 7 | 25 | 0.667 | 0.359 | 0.467 | 0.600 / 0.529 | 0.833 / 0.227 |

---

## 5. Sequential CPU Inference Speed (`6` threads, `imgsz=640`, `conf=0.35`, in-memory `fuse()`, 5-img warmup)

| Metric (238 Test Images) | New (`best.pt`, YOLO11n) | Original (`helmet_detector.pt`, YOLOv8n) | Delta |
|---|---|---|---|
| **Mean Latency / Image** | **76.90 ms** | **73.45 ms** | +3.45 ms (+4.7%) |
| **Median Latency / Image** | **63.14 ms** | **61.79 ms** | +1.35 ms (+2.2%) |
| **P95 Latency / Image** | 145.20 ms | 127.60 ms | +17.60 ms |
| **Throughput (Sequential CPU)** | **13.00 FPS** | **13.62 FPS** | -0.62 FPS |
| **Batch `val` Infer Only (`b=16`)** | 71.3 ms/img | 64.3 ms/img | +7.0 ms/img |

---

## 6. Visual Failure-Mode Inspection

- **Original Model Failures (`error_analysis/old_helmet_errors.jpg`):**
  1. Yellow construction-hardhat bias causes false `Helmet` detections on yellow auto-rickshaw canopies (`Image_00727.jpg`, `Image_00751.jpg`) and scooter mirror cowls (`Image_00028.jpg`).
  2. Fails to detect the majority of unhelmeted riders (`9.9%` `NoHelmet` recall at `conf=0.35`; `245` missed violations out of `272`, e.g., `Image_00465.jpg` `TP=0, FN=4`, `Image_00727.jpg` `TP=0, FN=5`).
  3. Frequently misclassifies hair, scarves, or caps as `Hardhat` (`45` in `val`, `24` at `conf=0.35`).
- **New Model Remaining Errors (`error_analysis/new_best_errors.jpg`):**
  1. **Distant crowded riders (`Image_00705.jpg`, `Image_01541.jpg`):** `42` of `62` missed GTs (`67.7%`) occur when riders are tiny (`bh < 0.08`) or partially occluded in dense traffic. (Inside ANPR, rider detection runs on cropped motorcycle ROIs rather than wide full frames, which increases effective pixel size.)
  2. **Motion blur / overlapping heads (`Image_00866.jpg`):** Overlapping rider/pillion heads merged into a single lower-IoU `NoHelmet` box (`IoU < 0.50` against each GT).
  3. **Edge background hallucinations (`Image_00733.jpg`):** Secondary `NoHelmet` box next to a garment/scarf (`29` background FPs across `238` full-scene traffic images).

---

## 7. Recommendation

1. **Approve Phase 5 Integration of `best.pt` (`yolo11n_edgevision_640_12ep`):** The new model eliminates the hard-hat domain mismatch, boosts overall test **mAP50 from `0.517` to `0.904`** and **mAP50-95 from `0.225` to `0.606`**, lifts **`NoHelmet` violation recall at `conf=0.35` from `9.9%` to `84.2%`** (`100.0%` at `Close` range and `90.9%` at `Medium` range), and matches CPU latency within ~`1.35 ms` median (`76.9 ms` vs `73.5 ms` mean).
2. **Next Step (Awaiting Approval):** Proceed to Phase 5 to safely back up `models/helmet_detector.pt`, deploy `best.pt` as the active helmet model (with class mapping verified `{0: 'Helmet', 1: 'NoHelmet'}`), and verify end-to-end on the ANPR pipeline and backend tests without lowering accuracy.
