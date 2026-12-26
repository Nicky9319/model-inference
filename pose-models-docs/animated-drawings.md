# Meta AnimatedDrawings: drawn character detector and drawn humanoid pose estimator

## 1. Summary

AnimatedDrawings turns one picture of a drawn human-like figure into an animation. It contains two neural networks, both fine-tuned on amateur and children's drawings. This document is about those two networks and the dataset behind them.

| | |
|---|---|
| Input | A raster picture of a drawing (typically a phone photo) |
| Output of the detector | Bounding boxes for one class, `humanoid`, with scores |
| Output of the pose estimator | 17 keypoints in the COCO layout (x, y, score) for one cropped figure |
| Output of the full system | Box, silhouette mask, 2D skeleton, animated 2D mesh |
| Authors | Harrison Jesse Smith, Qingyuan Zheng, Yifei Li, Somya Jain, Jessica K. Hodgins (Meta AI Research; Zheng, Li and Hodgins affiliated elsewhere at publication) |
| Paper | *A Method for Animating Children's Drawings of the Human Figure*, ACM Transactions on Graphics, 2023. [arXiv:2303.12741](https://arxiv.org/abs/2303.12741) |
| Code | [facebookresearch/AnimatedDrawings](https://github.com/facebookresearch/AnimatedDrawings) (archived, read-only, since 3 September 2025) |
| Weights | `drawn_humanoid_detector.mar` and `drawn_humanoid_pose_estimator.mar`, [release v0.0.1](https://github.com/facebookresearch/AnimatedDrawings/releases/tag/v0.0.1) |
| Licence | MIT for code, weights and the Amateur Drawings Dataset (per the repository README) |

Section numbers such as "§3.1" and table numbers refer to arXiv version 2 of the paper. "Released config" or "checkpoint" means something read directly from the published `.mar` files.

## 2. Pipeline and architecture

```mermaid
flowchart LR
  A[drawing] --> B["Detector<br/>Mask R-CNN R50-FPN<br/>(neural)"]
  B -->|box, crop| C["Segmentation<br/>adaptive threshold + flood fill<br/>(classical, not a model)"]
  B -->|box, crop| D["Pose estimator<br/>ResNet-50 + heatmap head<br/>(neural)"]
  C --> E["2D mesh + skeleton<br/>ARAP deformation,<br/>motion retargeting"]
  D --> E
```

### 2.1 Character detector (44.0 M parameters)

Mask R-CNN as implemented in MMDetection, one class (`humanoid`).

| Part | Released config | Parameters |
|---|---|---|
| Backbone | ResNet-50, "caffe" style, frozen BatchNorm | 23.5 M |
| Neck | FPN, 256 channels, 5 levels | 3.3 M |
| Region proposal network | anchors of scale 8, ratios 0.5 / 1 / 2, strides 4 to 64 | 0.6 M |
| Box head | RoIAlign 7×7, two fully connected layers of 1024 | 13.9 M |
| Mask head | RoIAlign 14×14, four 256-channel convolutions, 28×28 mask target | 2.6 M |

* **Test input:** resized with aspect ratio kept to fit within 1333×800, padded to a multiple of 32. BGR, mean subtraction only (103.53, 116.28, 123.675).
* **Post-processing in the model:** RPN NMS at IoU 0.7 (1000 proposals), box score threshold 0.05, NMS at IoU 0.5, at most 100 detections.
* **Post-processing in the served handler:** only detections with score ≥ 0.5 are returned. The mask head's output is discarded; only boxes and scores come back.

### 2.2 Segmentation (not a neural network)

The paper found Mask R-CNN masks inadequate for animation and uses image processing (§3.2, Fig. 5): adaptive Gaussian thresholding, morphological closing and dilation, flood fill from the image edges, keep the largest polygon. The released script takes the per-pixel minimum over colour channels, uses a 115-pixel threshold window with constant C = 8, two iterations each of 3×3 closing and dilation, then fills holes.

The paper's prose (§3.2) describes these two numbers the other way round (neighbourhood 8, C = 115) and mentions a resize to 400 px width that the released script does not do. The script is what actually runs.

### 2.3 Pose estimator (34.0 M parameters)

Top-down heatmap network as implemented in MMPose.

| Part | Released config | Parameters |
|---|---|---|
| Backbone | ResNet-50 | 23.5 M |
| Head | `TopdownHeatmapSimpleHead`: upsampling deconvolutions (MMPose defaults), then 17 output channels | 10.5 M |

* **Input:** 192×256 (width × height), RGB, ImageNet mean and standard deviation.
* **Output encoding:** 17 heatmaps of 48×64, one per COCO keypoint: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles.
* **Box handling:** the served handler passes the whole crop as the person box; MMPose then pads it by 1.25 when fitting it to the network's aspect ratio.
* **Decoding:** flip test (the image and its mirror are both run and averaged) with heatmap shift, then the peak of each heatmap with MMPose's default quarter-pixel refinement. The paper says simply "highest-valued pixel" (§3.3).
* **No rejection:** every one of the 17 keypoints is always returned. The upstream script keeps only x and y and drops the scores.

### 2.4 From keypoints to a skeleton

Only 13 of the 17 keypoints are used: nose, shoulders, elbows, wrists, hips, knees, ankles. The upstream script builds 16 named joints from them:

* `root` and `hip` = midpoint of the two hips.
* `torso` = midpoint of the two shoulders.
* `neck` = **the nose keypoint**, despite its name.
* `hand` = wrist and `foot` = ankle.

The mesh is a Delaunay triangulation of the mask, deformed with as-rigid-as-possible (ARAP) manipulation; 3D motion capture is projected onto frontal or sagittal planes, chosen separately for arms and legs ("twisted perspective", §3.4).

## 3. Training

Both models were fine-tuned or trained with OpenMMLab toolboxes. The paper's description and the released files differ in several places, so both are given.

### 3.1 Detector

| Item | Paper (§3.1) | Released config and checkpoint |
|---|---|---|
| Starting weights | MS-COCO pretrained | Backbone initialised from ImageNet ResNet-50 (`detectron2/resnet50_caffe`); `load_from = None` |
| Frozen layers | "backbone weights are frozen" | `frozen_stages=1` (stem and first stage only) |
| Loss | cross-entropy (head) | RPN: binary cross-entropy + L1. Box head: cross-entropy + L1. Mask: cross-entropy |
| Optimiser | SGD, lr 0.02, momentum 0.9, weight decay 1e-4 | same settings; 500-iteration linear warm-up; step decay at `[8, 11]` |
| Batch | 8 | `samples_per_gpu=1` |
| Length | until convergence | 120,000 iterations |
| Hardware | 8× Tesla V100 (§3.1); the dataset-size experiments used 2× Quadro GP100 (§4.2.1) | checkpoint metadata lists 2× Quadro GP100 |
| Versions | | MMDetection 2.25.0, MMCV 1.5.0, PyTorch 1.11.0; saved 9 November 2022 |

Augmentation in the config: multi-scale resize (short side 640 to 800, long side up to 1333) and horizontal flip with probability 0.5.

Two things follow from the checkpoint. These are **our inferences**, not statements by the authors:

* **The second and later backbone stages were trained.** The saved optimiser holds momentum buffers for 84 tensors. The neck and heads account for 42; the other 42 match the number of convolution weights in ResNet-50 stages 2 to 4.
* **The learning rate was probably 0.0002, not 0.02, for almost all of training.** The checkpoint's saved learning rate is 0.0002. With MMCV's iteration-based runner, the step values `[8, 11]` count iterations rather than epochs, so both ×0.1 decays happen at the very start. This looks like a schedule written in epochs and reused in an iteration-based run.

### 3.2 Pose estimator

| Item | Paper (§3.3) | Released config and checkpoint |
|---|---|---|
| Starting weights | ImageNet | `torchvision://resnet50` |
| Loss | mean squared error on joints | `JointsMSELoss` on Gaussian heatmaps (sigma 2) with per-joint visibility weights |
| Optimiser | Adam, lr 5e-4 | Adam, lr 5e-4; 500-iteration warm-up; step decay at epochs 170 and 500 |
| Batch | 512 | 64 per GPU |
| Length | until convergence | limit 1000 epochs; released weights are the best-AP checkpoint, epoch 72 (101,088 iterations) |
| Hardware | 8× Tesla V100 | checkpoint metadata lists 2× Quadro GP100 |
| Versions | | MMPose 0.24.0, MMCV 1.5.0, PyTorch 1.11.0; saved 10 November 2022 |

Augmentation: horizontal flip (0.5), half-body crop (0.3, when enough joints are present), random rotation (factor 40) and scale (factor 0.5).

The best epoch comes before the first decay step, and the saved learning rate is still 5e-4, so the schedule never decayed. The 1,404 iterations per epoch fit a total batch of 128 (2 GPUs × 64) over roughly 180,000 samples (**inference**).

### 3.3 Which training set the released weights come from

Config file names refer to a training size of 180,000, matching the paper's "noisy" set of 177,666 images. The pose checkpoint records a best validation AP of 0.897, close to the 0.90 reported for that set in Table 1 (**inference**: the released weights are the noisy large-set models, not the hand-cleaned ones). A maintainer wrote that the released keypoint model was trained on substantially more data than the one used in the public web demo ([issue #254](https://github.com/facebookresearch/AnimatedDrawings/issues/254)).

### 3.4 Training code

No training scripts or training annotation splits are in the repository. A maintainer pointed users to the configs inside the `.mar` files and MMDetection / MMPose, and later shared only an incomplete list of the manually selected images ([issue #238](https://github.com/facebookresearch/AnimatedDrawings/issues/238)).

## 4. Datasets

### 4.1 Amateur Drawings Dataset

| Item | Detail (§5 unless noted) |
|---|---|
| Size | 178,166 images with annotations |
| Labels | Character bounding box, segmentation mask, joint locations |
| Source | Uploads to the public Animated Drawings Demo (launched December 2021), from users who consented to research use and release |
| Funnel | Over 3.5 M uploads by 20 April 2022, consent for 1.7 M; 471,405 after clustering-based filtering and de-duplication; 283,146 sent for manual review; 178,166 kept |
| Filtering | ResNet-50 self-supervised embeddings, k-means into 100 clusters (68 discarded as out of domain); near-duplicates removed at embedding distance below 0.5 |
| Manual review | By a contracted agency: freehand physical drawings with at least one full-bodied human figure; no protected characters, personal information or vulgar content |
| Annotation method | Model predictions that users could correct in the demo ("user-accepted"). Users could move joints but not add or delete them (§3.5) |
| Accuracy | Not guaranteed by the authors (§5.2). In a sample of 5,000, users had modified 35% of boxes, 20% of masks and 29% of skeletons |
| Licence | MIT (repository README) |
| Download | [annotations JSON](https://dl.fbaipublicfiles.com/amateur_drawings/amateur_drawings_annotations.json) (about 275 MB), [images](https://dl.fbaipublicfiles.com/amateur_drawings/amateur_drawings.tar) (about 50 GB) |

Of the images rejected in manual review: 30% were not freehand drawings, 24% had no full-bodied human figure, 20% contained personal information, 15% protected intellectual property, 4% were wrongly oriented, 4% out of domain, 3% vulgar.

### 4.2 Splits used in the experiments (§4.2)

* **Noisy training set:** 177,666 images (500 held out).
* **Clean pool:** 2,500 hand-checked images, split into 2,000 for training (subsets of 10 to 2,000) and 500 for validation.
* **Success-rate test set:** 571 further demo uploads, judged by eye.

### 4.3 What the data does not cover

* Artist age was not recorded, so the dataset is "amateur", not verifiably children's, drawings (§5.2).
* Digital vector art, professional sketches, anime art, photographs and painted or rendered characters are outside the target domain. Anime clusters were explicitly discarded (§5.1.1, Fig. 11).
* Drawings containing non-English words were excluded (§5.1.2).
* Animals, quadrupeds and other non-humanoid skeletons have no annotations.
* Per-joint visibility or confidence from a trained annotator: not published.

## 5. Reported results

### 5.1 Validation mAP [.5:.95] (Table 1)

| Fine-tuning images | Box mAP | Mask mAP | Pose mAP |
|---|---|---|---|
| 0 (COCO weights, "person" class) | 0.06 | 0.04 | 0.09 |
| 10 | 0.27 | 0.30 | 0.34 |
| 100 | 0.51 | 0.51 | 0.76 |
| 500 | 0.69 | 0.63 | 0.82 |
| 1000 | 0.77 | 0.68 | 0.84 |
| 2000 (clean) | 0.81 | 0.71 | 0.85 |
| 177,666 (noisy) | 0.82 | 0.49 | 0.90 |

### 5.2 Share of the 571 test images usable without manual correction (Table 2)

| Fine-tuning images | Box | Mask (Mask R-CNN) | Pose | All stages, with image-processing mask |
|---|---|---|---|---|
| 0 | 0.4% | 0.0% | 0.6% | 0.0% |
| 100 | 60.9% | 6.4% | 54.1% | 19.4% |
| 500 | 74.4% | 14.5% | 77.4% | 30.5% |
| 2500 (clean) | 92.5% | 24.7% | 90.2% | 39.4% |
| 177,666 (noisy) | 92.5% | 16.1% | 94.6% | 40.6% |

The image-processing segmentation succeeded on 42.4% of the test images. So the two networks are usually right, and the classical mask step limits the full system.

A pose counted as failed if the nose, shoulders, hips, elbows, knees, wrists or ankles were not on or near the right body part (§4.2). Eyes and ears were not judged.

### 5.3 Perceptual study (§4.3, Table 3)

66 Mechanical Turk subjects compared twisted-perspective with single-plane retargeting; a significant preference for twisted perspective was found in 16 of 20 videos.

## 6. Common questions and answers

The paper has no FAQ. Each answer is labelled with its basis.

**Q1. Can I use a stock COCO pose model or detector on drawings instead?**
Poorly. Without fine-tuning, pose mAP was 0.09 and box mAP 0.06 on the drawing validation set. *(Paper, Table 1.)*

**Q2. How many drawings do I need to fine-tune for my own style?**
In this study, 100 clean images raised pose mAP from 0.09 to 0.76, and 1,000 reached 0.84. *(Paper, Table 1.)* Your style may need a different number. *(Our inference.)*

**Q3. Do noisy labels hurt?**
It depends on the task. The large noisy set helped pose (0.85 → 0.90), barely changed boxes, and damaged masks (0.71 → 0.49), probably because users rarely fixed masks. *(Paper, §4.2.2.)*

**Q4. Why is segmentation not done by the network?**
Mask R-CNN masks often detached or dropped limbs, or fused parts that should be separate. The classical method follows outlines more closely. *(Paper, §3.2 and Fig. 6.)*

**Q5. What happens with several characters in one picture?**
The paper assumes one figure; its demo merged all detections into one box for the user to adjust *(§3.5)*. The released script instead takes the highest-scoring detection only *(released code)*.

**Q6. What if nothing is detected?**
The demo used the whole image as the box *(§3.5)*. The released script stops with an error *(released code)*.

**Q7. Does it output 3D pose?**
No. The keypoints are 2D. Depth-like effects come from projecting 3D motion capture onto 2D planes. *(Paper, §3.3 and §3.4.)*

**Q8. Is there a real neck joint?**
No. COCO has none; the joint the code calls `neck` is the nose. *(Released code.)*

**Q9. Does it give a confidence per joint, and can it say a limb is missing?**
The pose model returns a score per keypoint, but the upstream script discards it, and all joints are always placed somewhere. *(Released code.)*

**Q10. Can it run without a GPU?**
Yes. We run both models on CPU (section 8). The paper reports under 10 seconds for the full flow on its AWS GPU/CPU deployment. *(Paper, §3.5; our setup.)*

**Q11. Are the web demo and the released weights the same?**
Not the keypoint model: the released one was trained on substantially more data, according to a maintainer ([issue #254](https://github.com/facebookresearch/AnimatedDrawings/issues/254)). The demo shows all predicted keypoints, while the animation code uses a subset ([issue #307](https://github.com/facebookresearch/AnimatedDrawings/issues/307)). *(Maintainer replies.)*

**Q12. Did synthetic training data work?**
The authors tried GAN-generated data without success, using under 1,000 real drawings, and switched to collecting data through the demo. They suggest synthetic methods might work better with the full dataset. *(Paper, §6.)*

**Q13. Can I retrain these exact models?**
Only approximately. The configs are inside the `.mar` files and the dataset is public, but training scripts and the full clean split are not published. *([Issue #238](https://github.com/facebookresearch/AnimatedDrawings/issues/238).)*

## 7. Known drawbacks

### 7.1 Stated by the authors

* Detection failures: several boxes for one figure, missed figures, false positives, boxes that cut off body parts (Fig. 4).
* Pose failures: limbs confused by background elements or other body parts, held objects, figures not drawn facing forward (§3.3, Fig. 7).
* Segmentation is the weakest step. It fails with separated or unconnected parts, limbs touching away from joints, outlines with gaps, lined paper, hard shadows and glare (§3.2, §4.2.2, §6).
* Dataset annotations are not guaranteed accurate (§5.2).
* Animation: only motions that project well to a plane look good; direction of facing is not determined; drawings with true perspective and foreshortening suit the method poorly (§6).

### 7.2 Reported by others

* [ChildlikeSHAPES](https://arxiv.org/abs/2504.08022) (2025, with one of the original authors) notes that relying only on a foreground mask, without semantic parts, lets rigid parts such as the head warp, fails when disconnected parts overlap, and can leave a foot facing the wrong way relative to the knee.
* [DrawingSpinUp](https://arxiv.org/abs/2409.08615) (SIGGRAPH Asia 2024) notes that the results stay planar and cannot show the body or head tilting in 3D. It reuses this system's detection, segmentation and joints.
* A user reported worse masks locally than in the web demo; the maintainer traced their example to a box cutting off part of the character and suggested at least 20 px of margin ([issue #254](https://github.com/facebookresearch/AnimatedDrawings/issues/254)). The thread does not confirm the fix.
* The repository is archived, so no fixes are coming. The stack depends on old OpenMMLab 1.x-era packages.

### 7.3 Observed in our tests

The test was very small: **six images of a single anime character** (one flat-colour image, one render, four line drawings at different viewing angles), judged by eye, with no ground truth. Anime renders are outside the training domain.

* Joints looked reasonable on front views and worse on the side view, where one arm was stretched across the torso.
* On the back view the joint positions looked plausible, but **left and right were swapped**: the joint labelled `right_shoulder` sat on the image's left, which is the figure's own left.
* The classical mask failed badly on the flat-colour image (legs lost entirely, parts of head and chest missing) and missed part of a leg on the side view.
* The `neck` (nose) joint landed on a hat hanging on the character's back in the back view, where no nose is visible.

## 8. How we run it

Folder: `animated-drawings-cpu/`.

* Both released `.mar` files are served with TorchServe 0.11.1 on CPU, one worker each, in a container limited to 4 CPUs and 6 GB.
* Python 3.8, PyTorch 2.0.0, MMCV-full 1.7.2, MMDetection 2.27.0, MMPose 0.29.0. These are newer than the training versions, and MMPose's MMCV version cap is patched.
* The upstream `image_to_annotations.py` is used unmodified, pinned to commit `b859684`.
* Added on top: a browser upload page, SVG input (rendered to PNG, with a separate 384 px render for the mask), white compositing of transparent images, and handling of several characters per picture by blanking everything outside each box and re-running the pipeline.
* **Body-part colouring (head, torso, arms, legs) is our own geometric rule, not a model.** Each mask pixel goes to the nearest bone, weighted by an expected part width. Its part regions are rough and say nothing about the accuracy of either network.
* The page's "Minimum score" defaults to 0.8. Values below 0.5 have no additional effect, because the model handler already drops detections under 0.5.
* Measured in the first test: about 3 to 4 s per image, about 1.4 GB memory when idle afterwards.

## 9. Sources

* Paper, full text: <https://arxiv.org/pdf/2303.12741>
* Repository README and licence: <https://github.com/facebookresearch/AnimatedDrawings>
* Release assets: <https://github.com/facebookresearch/AnimatedDrawings/releases/tag/v0.0.1>
* Released model files: configs, handlers and checkpoint metadata inside the two `.mar` archives
* Upstream inference script: <https://github.com/facebookresearch/AnimatedDrawings/blob/b859684857519c7424da51a0b0862fbd1fd258f4/examples/image_to_annotations.py>
* Issues: [#238](https://github.com/facebookresearch/AnimatedDrawings/issues/238), [#254](https://github.com/facebookresearch/AnimatedDrawings/issues/254), [#287](https://github.com/facebookresearch/AnimatedDrawings/issues/287), [#307](https://github.com/facebookresearch/AnimatedDrawings/issues/307)
* Meta AI blog on the dataset: <https://ai.meta.com/blog/ai-dataset-animating-kids-drawings>
* ChildlikeSHAPES: <https://arxiv.org/html/2504.08022v1>
* DrawingSpinUp: <https://arxiv.org/html/2409.08615v1>
* MMCV and MMPose library source, as installed in our container (learning-rate schedule and box handling)
