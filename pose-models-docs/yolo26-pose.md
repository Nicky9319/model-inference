# Ultralytics YOLO26-pose (`yolo26x-pose`)

Technical notes on the extra-large YOLO26 human pose model: what it is, how it was trained, on what data, and where it fails, with a focus on using it on drawings and sketches.

**How to read the sources.** Statements are taken from the YOLO26 paper, the Ultralytics docs and source code (package version 8.4.257), and the training arguments stored inside the released checkpoint. Where these disagree, the difference is stated. Anything marked **(inference)** is our own reasoning, not a published claim.

## 1. Summary

| | |
|---|---|
| Task | Multi-person 2D pose estimation, single stage |
| Input | RGB image (default long side 640 px) |
| Output | Per person: bounding box, one confidence score, and 17 COCO keypoints as `(x, y, keypoint confidence)` |
| Authors | Glenn Jocher, Jing Qiu, Mengyu Liu, Shuai Lyu, Fatih Cagatay Akyon, Muhammet Esat Kalfaoglu (Ultralytics) |
| Paper | *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models*, arXiv:2606.03748, v1 dated 2 June 2026 (preprint; we found no peer-reviewed venue) |
| Code release | Ultralytics v8.4.0, 14 January 2026 |
| Code | https://github.com/ultralytics/ultralytics |
| Docs | https://docs.ultralytics.com/models/yolo26/ and https://docs.ultralytics.com/tasks/pose/ |
| Weights | https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-pose.pt |
| Licence | AGPL-3.0, or a paid Ultralytics Enterprise License (code and models). The model docs say closed-source or private internal use, including exported models, needs the Enterprise License. |

YOLO26 comes in five sizes (n, s, m, l, x). This document covers **x** only, unless stated.

## 2. Pipeline and architecture

It is a **single network** that finds people and their joints in one forward pass. There is no separate person detector and no crop-then-estimate stage.

```mermaid
flowchart LR
    I[Image] --> L[Letterbox<br/>long side 640, stride 32]
    L --> B[Backbone<br/>Conv + C3k2, SPPF, C2PSA]
    B --> N[Neck<br/>top-down + bottom-up fusion]
    N --> P3[P3, stride 8]
    N --> P4[P4, stride 16]
    N --> P5[P5, stride 32]
    P3 & P4 & P5 --> H{Pose26 head}
    H --> O2M[one-to-many branch<br/>needs NMS: library default]
    H --> O2O[one-to-one branch<br/>NMS-free: opt-in]
    O2M --> R[boxes + score + 17 x 3]
    O2O --> R
```

### 2.1 Backbone and neck

From the model YAML embedded in the checkpoint (depth multiplier 1.00, width multiplier 1.50, max channels 512 before width scaling):

- **Backbone:** strided 3×3 convolutions for downsampling, `C3k2` CSP-style blocks, `SPPF` (spatial pyramid pooling, fast) and `C2PSA` (a partial self-attention block) at the coarsest level.
- **Neck:** nearest-neighbour upsampling and concatenation going up the pyramid, then strided convolutions and concatenation going down again. Outputs are three feature maps at strides 8, 16 and 32 (384, 768 and 768 channels).
- Activation is SiLU, with batch normalisation.

### 2.2 `Pose26` head

At every location of every feature map the head predicts:

| Branch | Output per location | Notes |
|---|---|---|
| Box | 4 distances (left, top, right, bottom) | Direct regression (`reg_max = 1`). YOLO26 removed Distribution Focal Loss (DFL). |
| Class | 1 logit | Only class is `person`. |
| Keypoints | 51 values (17 × x, y, visibility) | 1×1 convolution on a shared 96-channel pose feature. |
| Sigma | 34 values (17 × σx, σy) | **Training only.** Used by the RLE loss and not computed at inference. |

The head also holds a small **RealNVP normalising flow** (six coupling layers, each a tiny MLP with hidden width 64). It is used only to compute the training loss and is discarded when the model is fused for inference.

There are **two copies** of the prediction branches:

- **one-to-many:** trained with many positive locations per person; duplicates must be removed with non-maximum suppression (NMS).
- **one-to-one:** trained with one positive per person; needs no NMS.

**Which one runs by default matters.** In version 8.4.257, the `nms` setting defaults to "external NMS", so `model.predict()` uses the **one-to-many branch with NMS**. The NMS-free branch is selected with `nms=False`. The paper calls the one-to-one head the default (Sec. 3.2.1), which differs from the current library behaviour.

### 2.3 Input, decoding and post-processing

1. **Letterbox:** resize so the long side is `imgsz` (640), keeping aspect ratio; for a single `.pt` inference the padding is the minimum needed to reach a multiple of 32. A square 640×640 input gives 8400 candidate locations (80² + 40² + 20²).
2. **Decode keypoints:** `x = (raw_x + anchor_x) × stride`, the same for y. Visibility passes through a sigmoid.
3. **Filter:** confidence threshold 0.25. On the default path, NMS with IoU 0.5 (library defaults in 8.4.257); `max_det` default 1000.
4. Coordinates are mapped back to the original image.

There are no heatmaps: joint coordinates are regressed directly.

### 2.4 Size

Counted from the released x checkpoint:

| Form | Parameters | GFLOPs (640) |
|---|---|---|
| As stored (both branches + flow) | 62,731,860 | 225.8 |
| Fused for inference | 57,557,832 | 202.3 |

Published figures are the fused ones: 57.6 M parameters, 202.3 B FLOPs (docs); the paper's Table S10 gives 57.6 M and 201.7 B.

## 3. Training

There are two stages: detection pretraining on Objects365-v1, then pose training on COCO-Pose.

### 3.1 What the released pose checkpoint records

The paper documents detection recipes in detail but gives **no pose-specific recipe table**. The values below are the `train_args` stored in `yolo26x-pose.pt` (checkpoint dated 10 January 2026, produced with a development build reporting version 8.3.222).

| Setting | Value |
|---|---|
| Initial weights | `yolo26x-objv1-150.pt` (Objects365-v1, 150 epochs) |
| Data | `coco-pose.yaml` |
| Epochs / image size | 150 / 640 |
| Batch | 129 total across 3 devices |
| Optimiser | MuSGD (`muon_w` 0.5, `sgd_w` 0.5) |
| Learning rate | `lr0` 0.00125, `lrf` 0.5, linear schedule (`cos_lr` off) |
| Momentum / weight decay | 0.937 / 0.0007 |
| Warm-up | 1 epoch (momentum 0.8, bias LR 0.1) |
| Precision / seed | AMP on / seed 0, deterministic |
| Loss gains | box 7.5, cls 0.5, dfl 1.5 (scales the L1 box loss), pose 24, kobj 4.0, rle 1 |
| Augmentation | mosaic 1.0 (off for last 5 epochs), mixup 0.2, scale 0.9, translate 0.1, horizontal flip 0.5, HSV (0.015, 0.7, 0.4); no rotation, shear, perspective or copy-paste |

The stored epoch timings add up to about 49,400 s (about 13.7 hours). The **GPU model is not published**.

(The arguments also list `auto_augment` and `erasing`; these are classification options, so we assume they had no effect on pose training **(inference)**.)

### 3.2 Detection pretraining (paper, Tables S2 and S3, x size)

Objects365-v1, 150 epochs, 640 px, batch 128, MuSGD, `lr0` 0.01, `lrf` 0.01, momentum 0.94, weight decay 0.0005, 2 warm-up epochs, mosaic 1.0 (off for last 8 epochs), mixup 0.2, copy-paste 0.6, scale 0.9.

Note: the paper's COCO fine-tuning schedule for x (40 epochs, `lr0` 0.00038) is for **detection**. It is not what the pose checkpoint records.

### 3.3 Techniques named in the paper

- **MuSGD:** a weighted mix of a Muon update (orthogonalised momentum) and SGD for weight matrices and convolution filters; plain SGD for biases and normalisation parameters (Sec. 3.3.1).
- **Progressive Loss:** `L = α·L_one-to-many + (1−α)·L_one-to-one`, with α decreasing linearly from 0.8 to 0.1 over training (Sec. 3.3.2, 4.1).
- **STAL (small-target-aware label assignment):** boxes thinner than 8 px are enlarged to 16 px when choosing candidate locations only; regression targets are unchanged (Sec. 3.3.3, 4.1).
- **Label assignment:** task-aligned assignment; top-k 10 for one-to-many, top-k 7 then top-1 for one-to-one (Sec. 3.2.1).

### 3.4 Pose losses

| Loss | What it does |
|---|---|
| Box | IoU-based loss plus an L1 term (the L1 term replaced DFL) |
| Class | Binary cross-entropy |
| Keypoint location | OKS-based: distance normalised by person area and a per-joint constant |
| Keypoint visibility (`kobj`) | Binary cross-entropy; target is 1 if the joint is **labelled**, visible or occluded |
| RLE | Residual Log-likelihood Estimation: `log σ − log φ(ε) + log(2σ) + \|ε\|`, with `ε = (x̂ − x*)/σ` and `φ` learned by the RealNVP flow (paper Eq. 11) |

In the code, the RLE term is weighted per joint: 1.0 for head, shoulders and hips; 1.2 for elbows and knees; 1.5 for wrists and ankles.

**Caveat: today's code is not exactly the code that trained these weights.** The released weights are from January 2026. Since then the training code has changed: a clamp of the RLE loss at zero was added (v8.4.14) and is present in 8.4.257, and v8.4.180 changed the pose label assignment to use keypoint OKS as well as box overlap. Upstream PR #27976, merged on 26 December 2026 (after version 8.4.257), removes the clamp again and states that the released weights were trained before it was added.

## 4. Datasets

### 4.1 COCO-Pose (COCO 2017 keypoints)

| | |
|---|---|
| Content | Everyday photographs collected from Flickr, selected to favour "non-iconic" views (objects in context) |
| Annotation | Crowd workers (Amazon Mechanical Turk) for the COCO dataset as a whole; the COCO paper predates the keypoint labels, so we do not describe their protocol here |
| Labels | Person boxes and 17 keypoints: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles. Each has a flag: 0 not labelled, 1 labelled but hidden, 2 visible |
| Size (COCO keypoint task) | Over 200,000 images and 250,000 person instances with keypoints across train, val and test |
| Ultralytics split used for training | **56,599** training images, **2,346** validation images (test-dev: 20,288) |
| Who is labelled | Mostly medium and large, non-crowd people; many small or crowded people have no keypoints |
| Licence | Annotations: CC BY 4.0. Images: not owned by the COCO Consortium; use follows Flickr terms |

### 4.2 Objects365-v1 (pretraining)

A detection-only dataset: 365 object categories, on the order of 600 thousand images and 10 million manually labelled boxes (ICCV 2019). It has **no keypoints**. We did not confirm its licence terms from an official page; check before relying on them.

### 4.3 What the data does not cover

- No hands, fingers, feet, toes, face landmarks, neck, spine or head top. There are only the 17 joints.
- No 3D, depth, or body shape.
- COCO is a photograph dataset. It was not built to include sketches, line art, anime, mannequin outlines or animals as "people" **(inference from how it was collected)**.

## 5. Reported results

### 5.1 COCO keypoints val, 640 px (Ultralytics docs)

| Model | Pose mAP50-95 | Pose mAP50 | CPU ONNX (ms) | GPU TensorRT (ms) | Params (M) | FLOPs (B) |
|---|---|---|---|---|---|---|
| n | 56.9 | 83.1 | 7.16 | 0.448 | 2.9 | 7.6 |
| s | 62.9 | 86.7 | 17.67 | 0.591 | 10.4 | 24.1 |
| m | 68.8 | 89.6 | 48.92 | 0.964 | 21.5 | 73.3 |
| l | 70.3 | 90.6 | 61.87 | 1.298 | 25.9 | 91.7 |
| **x** | **71.7** | **91.0** | **129.20** | **1.926** | **57.6** | **202.3** |

Docs latency hardware: ONNX Runtime FP32 on 8 AMD EPYC 9655 cores; TensorRT FP16 on an RTX PRO 6000. Preprocessing and external NMS are excluded.

### 5.2 Paper, Table S10 (x size)

| Model | mAP50-95 | mAP50 | CPU ONNX (ms) | T4 TensorRT (ms) |
|---|---|---|---|---|
| YOLO11x-pose | 69.5 | 91.1 | 488.0 | 12.1 |
| YOLO26x-pose, NMS-free | 71.6 | 91.6 | 565.4 | 12.2 |
| YOLO26x-pose, with NMS | 71.7 | 91.0 | 574.4 | 12.4 |

Latencies differ widely between the docs and the paper because the hardware differs.

The "+7.2 AP over YOLO11" headline is the **largest** gain across sizes (nano: 50.0 → 57.2). At x size the gain is about 2.1 to 2.2 points.

### 5.3 Metric and test set

mAP here is COCO keypoint AP, matching predictions to ground truth by Object Keypoint Similarity (OKS) and averaging over thresholds 0.50 to 0.95. The Ultralytics validation list has 2,346 images (those with labelled keypoints), not all 5,000 of val2017. Comparing these numbers with results evaluated on the full val2017 may therefore not be like for like **(inference)**.

### 5.4 Paper ablation of the pose loss (Table 9, YOLO26s)

| OKS weight | RLE weight | Pose mAP |
|---|---|---|
| 48 | 0 | 61.5 |
| 48 | 1 | 60.8 |
| **24** | **1** | **63.0** |
| 24 | 2 | 62.5 |
| 12 | 1 | 62.6 |
| 0 | 1 | 61.9 |
| 0 | 2 | 62.4 |

## 6. Common questions and answers

**1. Is it top-down or bottom-up?**
Single stage: each candidate location predicts a box and its own 17 joints together. No separate detector, no heatmaps, no joint grouping step. *(Docs, source code)*

**2. Do I need NMS?**
It depends on the branch. The one-to-one branch does not. The one-to-many branch does, and it is what the current library runs unless you pass `nms=False`. The paper reports the two within 0.2 AP of each other on pose (Sec. 4.5.2, Table S10). *(Paper; default checked in source 8.4.257)*

**3. What changed in the pose head compared with earlier YOLO pose models?**
Earlier heads regressed coordinates and visibility with an OKS loss. YOLO26 adds RLE: an extra training-only uncertainty branch and a normalising flow that learns the shape of the localisation error. The keypoint decoding formula also changed. *(Paper Sec. 3.4.2; source code)*

**4. Why does RLE help?**
Joints that are ambiguous or occluded get a larger predicted σ and so pull less on the loss. *(Paper Sec. 3.4.2)*

**5. Does the model give me that uncertainty at inference?**
No. The sigma branch and the flow are removed. *(Source code)*

**6. What does the third number on each keypoint mean?**
The sigmoid of the visibility logit. Because both "visible" and "labelled but occluded" joints were positive targets, read it as "this joint is probably annotatable here", not as "this joint is unoccluded" and not as a measure of position accuracy. *(Inference from the loss code)*

**7. Can it detect hands, feet or face points?**
Not with these weights. Ultralytics supports training on other keypoint layouts (hands, dogs, custom sets) by changing `kpt_shape` and providing labelled data. *(Docs, pose FAQ and training section)*

**8. How do I fine-tune it on my own data?**
Prepare a dataset YAML with `kpt_shape` and `flip_idx`, then `model.train(data="your-dataset.yaml", epochs=100, imgsz=640)`. A high box mAP with a low pose mAP often points to inconsistent keypoint order or visibility labels. *(Docs, pose page)*

**9. Is higher mAP the same as smaller pixel error?**
No. In upstream issue #23440 users reported higher pose mAP with larger pixel offsets than YOLOv8, and a maintainer replied that the two are different targets and that YOLO26 uses a different loss and decode path. *(Community report and maintainer comment)*

**10. Why remove DFL?**
DFL adds head parameters, complicates export, and limits how far a box side can be from its anchor. The paper reports that removing it costs 0.6 AP on a detection baseline, recovered by the other changes. *(Paper Sec. 3.2.2 and 4.3.1, detection ablation)*

**11. Does a larger input size help?**
The released weights were trained and evaluated at 640. Larger sizes (960, 1280) can be tried for small or thin figures, but no pose numbers are published for them. *(Inference)*

**12. Can it run on a CPU?**
Yes. The docs report about 129 ms per image for x on 8 server cores with ONNX Runtime. PyTorch on a desktop CPU will differ. *(Docs)*

**13. Can I use it in a commercial product?**
Under AGPL-3.0 obligations, or with an Enterprise License. Get the licence checked for your case. *(Docs)*

**14. Is it evaluated on sketches, cartoons or other artwork?**
We found no YOLO26 results on such data, in the paper or elsewhere. *(Our search; absence of evidence)*

## 7. Known drawbacks

### 7.1 Stated by the authors

The paper has **no limitations section** and no failure-case analysis for pose. What it does say:

- Future work includes "broader evaluation beyond COCO-centric benchmarks" and pretraining beyond Objects365-v1 (Sec. 5).
- The one-to-many path "typically yields slightly higher accuracy" at the cost of NMS (Sec. 3.2.1), so the NMS-free path is a trade-off.
- The model docs note that pretrained checkpoints keep the training architecture, so they report more parameters than the published fused figures.

### 7.2 Reported by others

- **Pixel accuracy:** larger keypoint pixel error than YOLOv8 on a custom dataset despite higher pose mAP (issue #23440; user reports, not a controlled study). https://github.com/ultralytics/ultralytics/issues/23440
- **Box recall:** the same issue reports lower box recall than YOLOv8 on a custom dataset.
- **Training loss clamp:** the RLE clamp added after release stops gradients on precise batches. It is still present in 8.4.257 and was removed upstream by PR #27976, merged 26 December 2026. This affects **retraining and fine-tuning**, not inference with the released weights. https://github.com/ultralytics/ultralytics/pull/27976
- **Art is hard for COCO-trained models in general.** The Human-Art paper (CVPR 2023, arXiv:2303.02760) reports that COCO-trained pose pipelines score far lower on artwork; for the *sketch* category, validation AP was 6.3 (Faster R-CNN + HRNet) and 9.1 (ViTPose pipeline), against 75.6 and 79.8 on MSCOCO (Table 3). **YOLO26 was not among the models tested**, so treat this as a warning about the domain, not a measurement of this model.

### 7.3 Observed in this repo

The evidence here is informal. No labelled test set was used, and the number of images tried was not recorded.

- Bare line drawings are **usually not detected**.
- As a workaround, the service retries on a filled silhouette (section 8). A silhouette has no face or interior detail, so left/right and front/back can be wrong and must be checked by eye.

Likely failure modes of that workaround, from reading the code **(inference, not tested)**:

- An outline with a gap wider than the thickening filter closes lets the background leak inside, so no silhouette forms.
- Enclosed empty areas (for example between an arm and the torso) are filled in black as if they were body.
- Very light strokes (grey level above 200) are treated as background.
- The retry happens only when the first pass finds **nothing**. A wrong or partial detection on the original image is kept.

## 8. How we run it in this repo

Folder: `yolo-pose-cpu/`. A small Docker web service on CPU: upload, drag-and-drop or paste an image or SVG; it returns JSON and an overlay.

```bash
cd yolo-pose-cpu
docker compose up -d --build   # then open http://127.0.0.1:8087
```

| Item | Value |
|---|---|
| Weights | `yolo26x-pose.pt` from the v8.4.0 release, pinned by SHA-256 `08ed9e01…026700d` |
| Library | `ultralytics==8.4.257`, CPU build of PyTorch |
| Endpoint | `POST /analyze?confidence=0.25&size=640` (size 640, 960 or 1280) |
| Inference path | Library default: one-to-many branch **with NMS** (not the NMS-free branch) |

Differences from plain upstream use (all added by us, none part of YOLO26):

1. **SVG input** is rasterised to 1280 px wide; transparency is composited onto white.
2. **Silhouette retry:** if no person is found, lines are thickened (5×5 minimum filter), thresholded at grey level 200, the background is flood-filled from the border, everything not reached is painted black, and the model runs again. The response field `detected_on` says which image was used.
3. The overlay is drawn on the **original** drawing, even when detection used the silhouette. The "Input" picture is also the original, although the page captions it "Input as the model sees it".
4. The overlay hides keypoints with confidence below 0.25 (the library's plotting default); the JSON lists all 17.

## 9. Sources

- YOLO26 paper: https://arxiv.org/abs/2606.03748
- YOLO26 model docs: https://docs.ultralytics.com/models/yolo26/
- Pose task docs: https://docs.ultralytics.com/tasks/pose/
- Source code, package 8.4.257 (`nn/modules/head.py`, `nn/modules/block.py`, `utils/loss.py`, `utils/tal.py`, `cfg/default.yaml`, `cfg/datasets/coco-pose.yaml`): https://github.com/ultralytics/ultralytics
- Released checkpoint (model YAML, `train_args`, training history): https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-pose.pt
- Release notes: https://github.com/ultralytics/ultralytics/releases/tag/v8.4.0 and https://github.com/ultralytics/ultralytics/releases/tag/v8.4.180
- Issue #23440: https://github.com/ultralytics/ultralytics/issues/23440
- PR #27976: https://github.com/ultralytics/ultralytics/pull/27976
- COCO paper: https://arxiv.org/abs/1405.0312
- COCO keypoint task, evaluation, format and terms pages: https://cocodataset.org/ (read from https://github.com/cocodataset/cocodataset.github.io)
- Objects365 (ICCV 2019), read only as a search summary of the paper listing: https://mlanthology.org/iccv/2019/shao2019iccv-objects365/
- Human-Art: https://arxiv.org/abs/2303.02760
