# bizarre-pose-estimator: 2D pose estimation for illustrated characters

Chen and Zwicker, "Transfer Learning for Pose Estimation of Illustrated Characters", WACV 2022.

This document describes the released code (commit `b72005c2521c42c34df5c91c3660abab4a86a00c`) and checkpoints, mainly `feat_concat+data.ckpt`. Where a statement comes from reading the source or a checkpoint rather than the paper, it says so. Checked in December 2026.

## 1. Summary

| | |
|---|---|
| Input | One image of **one full-body** illustrated (anime/manga-style) character |
| Output | 25 2D keypoints (17 COCO + 8 limb midpoints), a character mask and a bounding box. No depth, no per-keypoint confidence from the released script, no multi-person support |
| Authors | Shuhong Chen, Matthias Zwicker (University of Maryland, College Park) |
| Venue | WACV 2022 |
| Paper | https://arxiv.org/abs/2108.01819 (v3 read here) |
| Code | https://github.com/ShuhongChen/bizarre-pose-estimator |
| Weights and data | Google Drive links in the repo README; `bizarre_pose_models.zip` is about 2.34 GB |
| Licence | Code: **AGPL-3.0**. No separate licence file ships with the weights. For datasets and derived models, see section 4.5 |

## 2. Pipeline and architecture

Three networks were trained for this work (segmenter, tagger, pose head), and a fourth is taken off the shelf (Detectron2 Keypoint R-CNN).

```mermaid
flowchart LR
  A[input image] --> S[Segmenter<br/>DeepLabv3-R101, short side 256]
  S --> M[mask, threshold 0.5] --> B[bounding box] --> C[square crop 256x256]
  A --> C
  C --> T[Tagger ResNet50<br/>conv1 to layer3, frozen]
  C --> R[Keypoint R-CNN R101-FPN at 800x800<br/>frozen, box = whole crop]
  T --> CT[feature converter<br/>128 ch]
  R --> CR[17 heatmaps, 1x1 conv<br/>32 ch]
  C --> H
  CT --> H[head: conv + 2 ResBlocks<br/>25 heatmaps 128x128]
  CR --> H
  H --> P[sigmoid, Gaussian blur, argmax] --> K[keypoints mapped back to image]
```

### 2.1 Character segmenter (`alaska.py`)

Its only job in the pose pipeline is to find the bounding box. It replaces a person detector: one subject is assumed, so there are no region proposals and no NMS.

- **Base:** torchvision `deeplabv3_resnet101` with pretrained weights, auxiliary classifier removed.
- **Head (code):** ASPP(2048, dilations 12/24/36) → 3×3 conv 256→64 → BN, LeakyReLU → 3×3 conv 64→16 → BN, LeakyReLU. These 16 channels are concatenated with the normalised RGB input, then 3×3 conv 19→16 → 3×3 conv 16→8 → 1×1 conv 8→2 (background, character). The extra layers give finer masks at input resolution (paper §3.3).
- **Size:** about 58.2 M weights (counted from the checkpoint).
- **Inference (code):** the image is resized so its **shorter side is 256**, composited onto white if it has transparency, and run once. The foreground probability is resized back to the original size. The box encloses all pixels above 0.5, grown by 1 px. If nothing passes, the box falls back to the whole image.
- The mask is **not** used to remove the background before pose estimation. The pose network sees the original pixels inside the box.

### 2.2 Cropping

The box is made square (padded on the short axis), expanded, and resized to 256×256. Areas outside the image are black. In the released inference script the expansion is 12.8 px on each side of a 281.6 px window that is then resized to 256, which is about 5% of the box's longer side per side. The paper (§4.1) says boxes are padded "by at least 10% of the edge length on all sides". The training pipeline is not in the repository, so which value was used in training cannot be checked.

### 2.3 Domain-specific source: the illustration tagger (`kate.py`)

A ResNet50 classifier that predicts 1062 illustration tags (section 3.2). Only `conv1`, `layer1`, `layer2` and `layer3` are used for pose (about 8.5 M weights); `layer4` and the classifier are dropped. Its input is the 256×256 crop with ImageNet mean/std normalisation.

| Tap | Channels | Stride on a 256 input |
|---|---|---|
| conv1 (after ReLU) | 64 | 2 |
| layer1 | 256 | 4 |
| layer2 | 512 | 8 |
| layer3 | 1024 | 16 |

### 2.4 Task-specific source: Keypoint R-CNN

Detectron2 `COCO-Keypoints/keypoint_rcnn_R_101_FPN_3x` with its COCO-person weights (66.1 keypoint AP on COCO in the Detectron2 model zoo), frozen. The crop is resized to 800×800. The code skips proposal generation and calls the keypoint head with one box covering the whole crop, so the output is 17 keypoint heatmaps for that box.

### 2.5 Pose model A: feature concatenation (`passup.py`, the best model)

1. **ResNet converter:** each of the four taps goes through a 1×1 conv to 64 channels and is resized to 128×128. They are concatenated (256 ch), passed through BN and LeakyReLU, then a 3×3 conv to 128 ch.
2. **R-CNN converter:** a 1×1 conv from the 17 heatmaps to 32 ch, resized to 128×128.
3. **Head:** concatenate 128 + 32 + 3 (the RGB crop resized to 128) → 3×3 conv to 128 → LeakyReLU, BN → ResBlock (3 convs, 64 ch) → ResBlock (3 convs, 32 ch) → 3×3 conv to **25 heatmaps at 128×128**.

### 2.6 Pose model B: feature matching (`fermat.py`)

Same idea, but Keypoint R-CNN is **not needed at inference**. A small "matcher" (resize to 14×14 → 3×3 conv 128→512 → ReLU, BN) learns to predict R-CNN's last keypoint-head features from the converted tagger features. A 1×1 conv reduces the prediction to 32 ch, and the same head follows.

### 2.7 Parameter counts

| | Feature concatenation | Feature matching |
|---|---|---|
| Paper, Table 1 (inference) | 86.8 M | 9.9 M |
| Trained weights (counted from the checkpoint) | about 0.80 M | about 1.40 M |
| Speed, paper Table 1 | 217.7 ms/image | 147.8 ms/image |

The counted totals in the checkpoint files are a little higher (87.5 M and 88.1 M) because of how buffers are counted and because the matching checkpoint still stores the R-CNN used in training. ResNet `conv1`–`layer3` plus the matching head is 9.95 M, which agrees with the paper's 9.9 M.

### 2.8 Output encoding and post-processing

Each heatmap is passed through a sigmoid, blurred with a Gaussian of σ = 0.1 × 128 = 12.8 px (kernel 25), and the argmax pixel is taken (paper §3.1; values from code). There is no sub-pixel refinement, so positions are quantised to the 128×128 grid, about 2 px of the 256 crop. Points are then mapped back to original image coordinates.

Keypoint order: 0 nose, 1–2 eyes (left, right), 3–4 ears, 5–6 shoulders, 7–8 elbows, 9–10 wrists, 11–12 hips, 13–14 knees, 15–16 ankles. Indices 17–24 are midpoints of upper arms (17, 18), lower arms (19, 20), upper legs (21, 22) and lower legs (23, 24), left before right (author's comment on issue #4). "Left" means the character's left.

## 3. Training

The authors used PyTorch with Lightning and state that every model can be trained on one GTX 1080 Ti (11 GB). Unless noted: Adam, learning rate 0.001, batch size 32, 1000 epochs (paper §5). The paper says training uses random rotation, translation, scaling, flipping and recolouring (§4). Exact augmentation ranges are **not published**, and the training scripts and data loaders are not all in the repository.

### 3.1 Character segmenter

| | |
|---|---|
| Loss | Paper: pixel-wise binary cross-entropy. Code: 2-class cross-entropy (equivalent for two classes) |
| Fine-tuned | The whole network, from pretrained DeepLabv3 |
| Optimiser, schedule (code, checkpoint) | Adam 1e-3, cosine annealing with T_max = 100 |
| Training size, batch (checkpoint) | 256, 32 |
| Released checkpoint | `epoch=0096`, validation F1 0.9508 |
| Data | Synthetic composites: random foreground on random background, 5% of samples with no foreground |

### 3.2 Tagger backbone

| | |
|---|---|
| Init | torchvision ImageNet ResNet50 (code) |
| Task | Multi-label classification over 1062 classes |
| Loss | Class-reweighted binary cross-entropy (below) |
| Batch | 128 (checkpoint), with gradient accumulation to an effective 512 (paper §5.2) |
| Optimiser, schedule (code, checkpoint) | Adam 1e-3, cosine annealing with T_max = 100 |
| Augmentation | Rotation up to 15°, horizontal flip, **no hue jitter**, because some tags depend on colour or orientation |
| Released checkpoint | `epoch=0022`, validation F2 0.4461 |

The loss (paper Eq. 1–3), for C classes, N samples and N_i positives in class i:

```
L(y, ŷ) = (1/C) Σ_i w_i(y_i) · BCE(y_i, ŷ_i)
w_i(z)  = ½ · ( z / r_i + (1 − z) / (1 − r_i) )
r_i     = √N_i / ( √N_i + √(N − N_i) )
```

This is inverse **square-root** frequency weighting. The authors report that plain inverse-frequency weighting was numerically unstable.

### 3.3 Pose head

Both source networks are **frozen**; only the converters, matcher and head are optimised.

- **Target:** for each of the 25 keypoints, a normal distribution centred on the ground truth, with standard deviation proportional to the keypoint's COCO OKS sigma (midpoints use the average of their two endpoints) (paper §3.1). The checkpoint also records a sigma clip of 0.05.
- **Loss:** pixel-wise binary cross-entropy on the heatmaps. Feature matching adds mean-squared error between predicted and true R-CNN features, weighted λ = 0.01 (checkpoint).
- **Batch:** 32. Crop 256, heatmaps 128.

What the released checkpoints actually record:

| Checkpoint | Training set | Saved at epoch | Schedule | Best validation OKS@50 |
|---|---|---|---|---|
| `feat_concat` | original ADD | 611 | cosine, T_max 128 | 0.9260 |
| `feat_concat+data` | extended | 907 | cosine, T_max 128 | 0.8523 |
| `feat_match` | original ADD | 685 | constant 1e-3 | 0.9260 |
| `feat_match+data` | extended | 892 | constant 1e-3 | 0.8569 |

Two points that the paper does not mention (from code and checkpoint state):

- The concatenation model uses cosine annealing with T_max = 128 but trained for far more than 128 epochs, so with PyTorch's scheduler the learning rate **rises and falls repeatedly** (period 256 epochs).
- The validation scores of the "+data" and original models are **not comparable**: their validation sets differ (313 images against 97), and the newer data is deliberately harder.

## 4. Datasets

### 4.1 Pose data (the new "bizarre pose" dataset)

It extends the AnimeDrawingsDataset (ADD) of Khungurn et al. (paper §4.1).

| | Original ADD | Extended (this paper) |
|---|---|---|
| Images | 2000 (57 removed for multiple characters or partial body) | 4000 total |
| Train / val / test | 1373 / 97 / 487 | 3200 / 313 / 487 (same test set) |
| Labels | Joint keypoints; no eyes, ears or boxes | All 17 COCO keypoints + bounding box |
| Back-related tags | 5.45% | 850 images (21.25%) |

- **Source:** single-character, full-body Danbooru illustrations.
- **Annotation:** the authors labelled the missing eye and ear points and the 2043 new images by hand with COCO Annotator. Boxes were generated by the segmenter.
- **Selection of new images:** they targeted under-represented poses: back views, leg tags (soles, bent over, leg up, crossed legs, squatting, kneeling), arm tags (stretch, arms up, hands clasped) and lying (on side, on stomach).
- Number of annotators and inter-annotator agreement: **not published**.

### 4.2 Tagger data

- Subset of the 512 px safe-for-work Danbooru2019 release: 2.83 M images filtered to **837k**, split 80/10/10.
- **Classes:** 1062, built by hand from 2027 raw tags with union rules: 314 body-part, 545 clothing and 203 other (for example composition). Tags describing things not visible in the picture, such as franchise names, are excluded. The counts match the released rulebook file.
- **Filters:** single person only (`solo`, `1girl`, `1boy`), no comics, at least 512 px, and at least 12 positive tags (images with fewer are probably under-tagged).
- Labels are crowd-sourced Danbooru tags, not verified one by one.

### 4.3 Segmentation data

- **Foregrounds:** 18.5k single-character Danbooru images with transparent backgrounds, filtered to remove text, non-transparency and multiple connected components.
- **Backgrounds:** 5.8k Danbooru scenery images and 2.3k textures from the Pixiv Dataset.
- **Ground truth:** the foreground's alpha channel. 2048 fixed pairs are held out (1024 validation, 1024 test).
- About 20× larger than the AniSeg dataset (945 images).

### 4.4 What is not covered

Multiple characters, partial bodies (busts, half-body), occlusion or visibility labels, hands and fingers, dense face landmarks, 3D. The pose images are finished Danbooru illustrations; the paper does not say how many, if any, are pencil sketches or bare line art, so performance on sketches is **unmeasured**.

### 4.5 Licence and content warnings

- The repo does not state a separate dataset licence. Asked about it (issue #3), the author said they had chosen AGPL-3.0 to encourage open-sourcing and asked that derivative work be open-sourced "for now".
- The Danbooru20xx dataset page lists CC0 for the dataset release. That does not by itself clear the copyright of the individual artworks, which belong to their artists (our inference). Get legal advice before commercial use.
- The README warns that NSFW art was filtered by tag but could not all be checked by hand.

## 5. Reported results

### 5.1 How the metrics are computed (read this first)

These are the authors' own implementations (`_util/keypoints_v0.py`), and the numbers **cannot be compared with COCO or MPII leaderboards**:

- **OKS@50 / OKS@75** are the fraction of individual keypoints whose keypoint similarity is at least 0.50 / 0.75. They are not COCO average precision. The code uses box area and σ directly in the exponent, whereas the official COCO evaluation uses segmentation area and 2σ, so this similarity is considerably stricter for the same pixel error.
- **PCKh@50** uses the distance from the nose to the mid-shoulder point as the "head size".
- **PDJ@20** uses the distance from the right shoulder to the left hip as the torso length.
- **PCPm@50** uses mean part lengths.

### 5.2 Table 1: architectures and ablations (ADD test set, 487 images)

| Model | OKS@50 | OKS@75 | PCKh@50 | PDJ@20 | PCPm@50 | Params |
|---|---|---|---|---|---|---|
| **Feature concatenation (+new data)** | **0.8982** | **0.7930** | **0.7866** | 0.8403 | 0.8551 | 86.8 M |
| Feature concatenation | 0.8827 | 0.7723 | 0.7762 | 0.8282 | 0.8435 | 86.8 M |
| Feature matching (+new data) | 0.8953 | 0.7907 | 0.7851 | **0.8423** | **0.8599** | 9.9 M |
| Feature matching | 0.8769 | 0.7680 | 0.7675 | 0.8251 | 0.8343 | 9.9 M |
| Domain features only (tagger + head) | 0.8607 | 0.7467 | 0.7444 | 0.8076 | 0.8215 | 9.6 M |
| Task fine-tuning with domain features | 0.8548 | 0.7209 | 0.7544 | 0.8181 | 0.8084 | 41.1 M |
| Adversarial adaptation (DeepFashion2) | 0.8321 | 0.6804 | 0.7108 | 0.7823 | 0.7778 | 9.9 M |
| Adversarial adaptation (COCO) | 0.8065 | 0.6362 | 0.6788 | 0.7607 | 0.7350 | 9.9 M |
| Task fine-tuning only | 0.8026 | 0.6481 | 0.7032 | 0.7666 | 0.7446 | 77.5 M |
| Mask R-CNN out of the box | 0.7584 | 0.6724 | 0.6960 | 0.7357 | 0.6679 | 77.5 M |
| OpenPose out of the box | 0.4922 | 0.4222 | 0.4447 | 0.4796 | 0.4381 | 52.3 M |

### 5.3 Backbone ablation (all inside feature concatenation)

| Tagger backbone | OKS@50 | OKS@75 | PCKh@50 | PDJ@20 | PCPm@50 |
|---|---|---|---|---|---|
| Authors' 1062-tag, reweighted | **0.8827** | **0.7723** | **0.7762** | **0.8282** | **0.8435** |
| RF5 Danbooru tagger (top 6000 tags) | 0.8547 | 0.7358 | 0.7427 | 0.8015 | 0.8005 |
| ImageNet ResNet50 | 0.8218 | 0.6919 | 0.7060 | 0.7649 | 0.7571 |

As a classifier, on the classes shared with RF5 (supplementary Table 4): F2 0.4744 against 0.2297, F1 0.4249 against 0.1910.

### 5.4 Per-keypoint, best model (Table 2)

| Keypoint | OKS@50 | OKS@75 | PCKh@50 | PDJ@20 | Khungurn et al. PDJ@20 |
|---|---|---|---|---|---|
| nose | 0.9466 | 0.8419 | 0.9918 | 0.9897 | 0.794 |
| eyes | 0.9795 | 0.9363 | 0.9928 | 0.9928 | 0.890* |
| ears | 0.9589 | 0.8573 | 0.9836 | 0.9795 | 0.890* |
| shoulders | 0.9825 | 0.9240 | 0.8973 | 0.9343 | 0.786* |
| elbows | 0.8655 | 0.7320 | 0.7290 | 0.7916 | 0.641 |
| wrists | 0.7341 | 0.5657 | 0.6263 | 0.6961 | 0.503 |
| hips | 0.9630 | 0.8686 | 0.6704 | 0.7854 | 0.786* |
| knees | 0.8686 | 0.7444 | 0.6643 | 0.7577 | 0.610 |
| ankles | 0.8090 | 0.6910 | 0.6263 | 0.7105 | 0.596 |

\* Khungurn et al. did not report these exact joints; their "head" or "body" figure is substituted.

### 5.5 Segmentation and boxes (Table 3, 1024 synthetic composites)

| Model | F-1 | Precision | Recall | Box IoU |
|---|---|---|---|---|
| Ours | **0.9472** | 0.9427 | 0.9576 | **0.9326** |
| YAAS SOLOv2 | 0.9061 | 0.9003 | 0.9379 | 0.9077 |
| YAAS CondInst | 0.8866 | 0.8824 | 0.8999 | 0.9158 |
| AniSeg | 0.5857 | 0.5877 | 0.5954 | 0.6651 |

## 6. Common questions

**1. Why transfer learning instead of training a pose network from scratch?**
*Paper §1, §3.1.* There are only a few thousand labelled illustrations. The design takes features from a large related domain (illustration tags) and a related task (COCO human keypoints) and trains only a small head on the labelled data.

**2. Why is Mask R-CNN not enough on its own?**
*Paper Table 1.* Out of the box it reaches 0.7584 OKS@50. Fine-tuning its head reaches 0.8026. The final model reaches 0.8982.

**3. Which source matters more, the tagger or the R-CNN?**
*Paper §5.1.* The tagger. A head on tagger features alone reaches 0.8607, about 2 points of OKS@50 below feature concatenation on the same data (0.8827) and far above fine-tuning the R-CNN.

**4. Concatenation or matching?**
*Paper §3.1, §5.1.* Concatenation is marginally better on most metrics. Matching has 8.8× fewer parameters and is about one-third faster, and with the new data it is slightly higher on PDJ@20 and PCPm@50.

**5. Why build a new tag list instead of using an existing Danbooru tagger?**
*Paper §3.2, §5.2.* Frequency-selected tags include things not visible in the picture, near-duplicates and inconsistently applied labels, with severe class imbalance. Curating and reweighting the tags raised OKS@50 from 0.8547 (RF5) to 0.8827.

**6. Did adversarial domain adaptation help?**
*Paper §5.1.* No. It was unstable: the best DeepFashion2 run returned NaN at epoch 795 and the COCO run at epoch 354, and both did worse than not using it.

**7. Why is hip PDJ low when hip OKS is high?**
*Paper §5.1.* Hip location is inherently ambiguous. OKS allows for annotator disagreement and PDJ does not.

**8. Are these scores comparable to human pose estimators on photos?**
*Paper §5.1: no,* because illustrated proportions (large heads and eyes, big hair and clothing) differ from the assumptions behind the thresholds. Section 5.1 above adds differences found in the metric code.

**9. Does it handle several characters or cropped bodies?**
*Repo FAQ and issue #5:* no. It assumes one full-body character. The author notes that partial bodies would need a visibility output, which is an architecture change.

**10. Why does it output 25 points when COCO has 17?**
*Paper §3.1; issue #5.* Eight limb midpoints are added, following Khungurn et al. The first 17 are standard COCO.

**11. What was the estimator built for?**
*Paper §6.* Pose-guided illustration retrieval: a 300-value descriptor (all pairwise distances among 25 points), invariant to translation, rotation and scale, searched by nearest neighbour over about 136k Danbooru images. Extraction took about 0.134 s on a GPU and search 0.064 s on a CPU. Retrieval quality was judged only by eye.

**12. Can the confidence of a keypoint be read out?**
*Our inference from the code.* The model returns sigmoid heatmaps, so the value at each peak could be read, but the released script discards it, and the paper does not evaluate it as a confidence. The heatmaps have no "not visible" class.

**13. Does it work on sketches or line art?**
*Not evaluated in the paper.* Our own small test (section 7c) gave a plausible result on one clean line drawing. That is not evidence about rough sketches.

**14. Can it run on a CPU?**
*Our measurement,* yes: about 8 s per image on 4 cores (section 8).

## 7. Known drawbacks

### (a) Stated by the authors

- **Single character only** (paper §3.3, §7; README FAQ). Multi-character work needs new data, because interactions and contact in illustrations are complex.
- **Full body only** (README FAQ; issue #5). Bust shots and other partial views are not supported.
- **Foreshortening and strong perspective** are weak; the author says more data could fix this (issue #5).
- **Extremities are hardest**: wrists and ankles have the lowest scores (Table 2). The supplementary material shows failure cases in retrieval caused by wrong keypoints.
- **Metrics are not comparable** with natural-image pose work (§5.1).
- **Retrieval limits:** no awareness of perspective (§6); keypoints do not capture body-part orientation, hands or feet (issue #4 comment).
- **The training code is, in the author's words, "admittedly a mess"**; they suggested a more standard framework for retraining (issue #5).

### (b) Reported by others

- A user reports inaccurate predictions from the public demo (issue #10, open, unanswered when checked).
- A user reports trouble with bust shots and foreshortening (issue #5).
- A Japanese write-up on Zenn notes the one-character limit, suggests removing backgrounds, and saw some wrong foot positions. It is an informal visual test.
- The Hugging Face demo linked in the README (a third-party contribution) was reported broken (issue #9) and showed a build error when checked.
- **Ageing dependencies** (our observation from the upstream environment file): PyTorch 1.8.1, CUDA 11.1, detectron2 0.6, Python 3.8.

We did not find a later paper that independently benchmarks this model. The search was brief.

### (c) Observed in our tests

Very small and judged by eye only, with no ground truth: a handful of distinct pictures.

| Picture | What happened |
|---|---|
| Upstream sample (reclining character) | Broadly plausible; CPU and GPU gave identical keypoints |
| Clean line drawing, standing, front view | Plausible body and limbs |
| Running character in side view, with a separate bird in the frame | The bounding box stretched to include the bird; left and right joints nearly coincided in the profile view |
| Scene with no real character (a large vehicle with two tiny figures) | Still returned a full set of points, meaningless, with one far outside the image (negative y). There is no "no person" answer |

From the code (not separately tested): the segmenter works at a short side of 256 px, so small characters in large pictures get very few pixels. The pose step discards the alpha channel rather than compositing onto a background, so a transparent PNG with dark line art may reach the pose network as dark lines on a dark background. Composite onto white first.

## 8. How we run it

Folder: `modal-inferences/bizarre-pose/`, a serverless deployment on Modal with a local test page.

- Upstream code is pinned at `b72005c2…`; `_scripts/pose_estimator.py` is executed up to its forward section so models stay loaded between requests.
- Checkpoint: `feat_concat+data.ckpt`.
- Upstream expects a GPU Docker environment. We run a Python 3.8 environment with PyTorch 1.8.1 + CUDA 11.1 and detectron2 0.6 that works on both CPU and an NVIDIA T4.
- We return the first 17 keypoints, the box and the mask; the 8 midpoints are dropped.
- The test page composites uploads onto white before sending. The command-line path does not.
- The weights zip comes from the folder that the authors' original Drive link now redirects to.

Measured on 2026-12-26:

| Hardware | Model time per image | Model load | GPU memory |
|---|---|---|---|
| CPU, 4 cores | 7.8–8.9 s | 15–18 s | n/a |
| NVIDIA T4 | 0.3–0.9 s | 23–29 s | 841–917 MiB |

## 9. Sources

- Paper, arXiv 2108.01819v3, including supplementary pages: https://arxiv.org/abs/2108.01819
- Repository README, license, scripts, model and utility code at commit `b72005c2`: https://github.com/ShuhongChen/bizarre-pose-estimator
- Released checkpoints and tag rulebook (`bizarre_pose_models.zip`): hyperparameters, scheduler state and weight counts
- Issues and comments #3, #4, #5, #8, #9, #10: https://github.com/ShuhongChen/bizarre-pose-estimator/issues
- Detectron2 v0.6 model zoo: https://github.com/facebookresearch/detectron2/blob/v0.6/MODEL_ZOO.md
- Danbooru2021 dataset page: https://gwern.net/danbooru2021
- Zenn write-up (Japanese): https://zenn.dev/tatexh/articles/30139f5eff2def
- Hugging Face Space status: https://huggingface.co/spaces/akhaliq/bizarre-pose-estimator
