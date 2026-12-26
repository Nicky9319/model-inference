# MediaPipe Pose Landmarker, heavy (BlazePose GHUM 3D)

> **Read this first.** This model was built and evaluated on photographs of **real humans**. Drawings, anime, cartoons and line art are not mentioned as training or evaluation data in any source read for this document. Google has also **not published** large parts of the training recipe (optimiser, schedule, loss weights, hardware, dataset release, detector training data). Those gaps are marked "Not published" below.

## 1. Summary

| Item | Value |
|---|---|
| Input | One RGB image (or video frames) |
| Output per person | 33 landmarks: image-space `x, y, z`, `visibility`, `presence`; 33 "world" 3D landmarks in metres with the hip centre as origin; optional person segmentation mask |
| Intended use | Single person, on-device, real-time, fitness and AR style applications (model card) |
| Authors | Google. BlazePose: V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang, M. Grundmann. 3D extension: I. Grishchenko, V. Bazarevsky, A. Zanfir, E. G. Bazavan, M. Zanfir, R. Yee, K. Raveendran, M. Zhdanovich, M. Grundmann, C. Sminchisescu |
| Venue | BlazePose: CVPR 2020 Workshop on Computer Vision for AR/VR ([arXiv 2006.10204](https://arxiv.org/abs/2006.10204)). BlazePose GHUM Holistic: [arXiv 2206.11678](https://arxiv.org/abs/2206.11678), 2022. GHUM body model: CVPR 2020 |
| Model card | [BlazePose GHUM 3D](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf), dated 16 April 2021 |
| Code | [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) (inference graphs). Training code: not published |
| Weights | [pose_landmarker_heavy.task](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task) (float16) |
| Licence | Model card: Apache License 2.0 |

## 2. Pipeline and architecture

The `.task` file is a zip with exactly two TFLite networks: `pose_detector.tflite` and `pose_landmarks_detector.tflite`. It is a **top-down** design: find one region of interest per person, then run a single-person landmark network on the crop.

```mermaid
flowchart TD
    A[RGB image] --> B[Letterbox to 224x224]
    B --> C[Pose detector: 2254 anchors, box + 4 keypoints]
    C --> D[Score threshold + weighted NMS]
    D --> E[Rotated square ROI from alignment keypoints, x1.25]
    E --> F[Warp crop to 256x256]
    F --> G[Landmark network]
    G --> H[Presence score]
    G --> I[39x5 image landmarks]
    G --> J[64x64x39 heatmap]
    G --> K[39x3 world landmarks]
    G --> L[256x256 segmentation]
    I --> M[Heatmap refinement, 7x7 window]
    J --> M
    M --> N[Project back to the image: 33 landmarks]
    M -. video mode: auxiliary points give the next ROI .-> E
```

### 2.1 Detector

The idea (paper §2.2): rigid-body NMS fails on articulated bodies, so the detector is derived from the BlazeFace face detector and uses the face as a proxy for the person, assuming **the head is visible**. Besides the face box it predicts alignment parameters: the mid-hip point, the size of a circle around the whole body, and the torso incline.

Read from the released file and the MediaPipe v0.10.35 graph:

- Input `1x224x224x3`, aspect ratio kept, zero padding.
- Outputs `1x2254x12` (4 box values + 4 keypoints x 2) and `1x2254x1` (score).
- SSD anchors: 5 layers, strides 8, 16, 32, 32, 32, fixed anchor size.
- Sigmoid score, **weighted** non-maximum suppression with IoU 0.5 by default.
- Keypoints 0 and 1 set the ROI rotation (target 90 degrees) and size; the ROI is squared and scaled by 1.25.
- About **2.97 M** weights (counted from the file, dense size; many tensors are stored sparse).

### 2.2 Landmark network

Architecture: model card says "MobileNetV2-like with customized blocks". The paper (§2.5, Fig. 4) describes a tiny stacked-hourglass style encoder-decoder that predicts heatmaps and offsets, followed by a regression encoder that outputs coordinates directly, with skip connections between stages. Gradients from the regression encoder are **not** propagated back into the heatmap-trained features.

Input `1x256x256x3`, RGB in [0, 1], person centred on the mid-hip and upright (model card). Outputs, read from the released file:

| Tensor shape | Meaning |
|---|---|
| `1x195` | 39 points x (x, y, z, visibility, presence). The graph uses 33 body points and 2 auxiliary alignment points; the other 4 are not used by this graph |
| `1x1` | Pose presence score for the crop |
| `1x256x256x1` | Person segmentation logits |
| `1x64x64x39` | Heatmaps |
| `1x117` | 39 world points x (x, y, z) |

**Parameter counts** (counted from the released float16 files, not published by Google for the GHUM models):

| Variant | Landmark network weights |
|---|---|
| Lite | about 1.36 M |
| Full | about 3.17 M |
| **Heavy (this document)** | **about 13.75 M** |

For reference, the 2020 paper reports its earlier 2D models as Full 3.5 M params / 6.9 MFlop and Lite 1.3 M / 2.7 MFlop (units as printed). It has no Heavy model. FLOPs for the released Heavy model: not published.

**Note on the heatmaps.** The paper says the heatmap and offset output layers are removed before inference. The released GHUM model still outputs a heatmap, and the current graph uses it to refine landmark positions (`RefineLandmarksFromHeatmapCalculator`, kernel size 7).

### 2.3 Output encoding

- `x, y`: in the model, local to the 256x256 crop; the graph maps them back and the API returns them normalised to the image.
- `z`: depth relative to the hips, on a scale similar to `x`. Negative is towards the camera. It is **not metric** and was not human annotated (model card).
- World landmarks: 3D, metres, origin at the hip centre.
- `visibility`: probability the point is in frame and not occluded. `presence`: probability it is in frame. The network emits logits; the graph applies the sigmoid.

### 2.4 Post-processing and tracking

In **image mode** the detector runs on every image. In **video / live mode** the detector is skipped while enough people are tracked: the next ROI comes from the previous frame's auxiliary landmarks, and temporal smoothing is applied (single pose only).

### 2.5 What is not in this file

The 2022 paper also describes separate hand networks and a **GHUM Lifter** (an MLP-Mixer that turns 3D landmarks into body-model pose and shape parameters). Neither is in the Pose Landmarker bundle. You get landmarks, not joint rotations or a mesh.

## 3. Training

| Item | What is documented |
|---|---|
| Losses | Heatmap, offset and coordinate regression losses, plus a per-point visibility classifier (paper §2.5, §2.6) |
| Order | Google's [2020 blog post](https://research.google/blog/on-device-real-time-body-pose-tracking-with-mediapipe-blazepose/): heatmap and offset losses first train the centre and left towers, then the heatmap output is removed and the regression encoder is trained |
| Augmentation | Random rectangles of various colours to simulate occlusion; 10% scale and shift; limited ranges of angle, scale and translation (paper §2.6). Card: tolerant to 10% shift/scale and 8 degrees roll; input rotation distortion of (-10, 10) degrees |
| Alignment | Crop centred on mid-hip, rotated so the hip to shoulder line is vertical, scaled so the whole body fits |
| Loss weights, optimiser, learning rate, schedule, batch size, epochs | **Not published** |
| Pretraining | **Not published** |
| Training hardware | **Not published** |
| Segmentation head training | **Not published** |
| Detector losses, data and schedule | **Not published** |

### How the 3D labels were made

Humans cannot annotate accurate depth from one photo, so 3D targets are **synthetic fits**, not measurements (arXiv 2206.11678 §2):

1. Take the existing 2D-annotated image set.
2. Fit the GHUM statistical body model to each image, optimising shape and pose against the 2D keypoints and silhouette segmentation, with shape and pose regularisation.
3. Annotators mark which of two skeleton edges is closer, where they are sure. The authors report 98% annotator consistency, and depth ordering errors in fitting falling from 25% to 3%.
4. Use the fitted model's 3D joints, in metric space with the hip centre as origin, as ground truth.

## 4. Datasets

### 4.1 Pose images (paper §2.4)

| Subset | Size | Content |
|---|---|---|
| General | 60K images | One or a few people, common poses |
| Fitness | 25K images | One person doing fitness exercises |

- All annotated by humans with the 33-point topology.
- Only images where the whole person is visible, or hips and shoulders can be annotated confidently.
- Model card: training and evaluation images include consented images (30K) from a mobile AR application, captured on back-facing smartphone cameras in real-world conditions. It also says "the majority of training images (85K)" cover fitness poses, which does not match the paper's 60K + 25K split. The sources do not reconcile this.
- Hard-to-place points were annotated as a "best guess".
- **Not published:** the dataset itself, its licence, the train/validation split, the full source mix, and whether the set grew after 2020.
- **Not covered:** no source mentions drawings, cartoons, anime, statues or rendered characters.

### 4.2 GHUM body model data (used to create 3D labels, not the pose images)

From the GHUM paper (§1, §4):

- GHS3D, Google's scan dataset: over 60,000 dynamic human scan configurations.
- CAESAR body scans: 4,329 subjects (the introduction says "over 4,000 full body scans").
- A capture set of 48 subjects (24 female, 24 male), 55 body poses, 60 hand poses, 40 facial expression sequences; BMI 17.5 to 39.2, height 148 to 192 cm, age 21 to 56; collected with informed consent. 4 subjects held out for evaluation and 4 for testing.
- Body mesh: GHUM 10,168 vertices, GHUML 3,194 vertices, 63 joints.
- The pose prior was trained on Human3.6M, CMU motion capture and GHS3D.
- GHUM is offered for research on request ([README](https://github.com/google-research/google-research/tree/master/ghum)).

## 5. Reported results

**PCK@0.2** (also called PDJ): a 2D point counts as correct if its error is under 20% of torso size.

### 5.1 Model card: 1,400 smartphone photos, 100 from each of 14 regions, tracking mode, 2D only

| Metric | Lite | Full | **Heavy** |
|---|---|---|---|
| PDJ, average over regions | 87.0 | 91.8 | **94.2** |
| PDJ, worst to best region | 83.2 to 89.7 | 89.2 to 94.0 | **91.4 to 96.2** |
| PDJ, average over skin tones 1 to 6 | 86.4 | 91.1 | **93.6** (89.3 to 95.0) |

Heavy, by perceived gender: male 95.3, female 94.2. Human re-annotation of the validation set gives 97.5.

These are **tracking mode** numbers (crop taken from the previous frame's prediction). They do not measure detector plus landmarks on a single still image.

### 5.2 Comparison (MediaPipe legacy documentation; COCO 17 points, one person 2 to 4 m away)

| Model | Yoga mAP / PCK | Dance mAP / PCK | HIIT mAP / PCK |
|---|---|---|---|
| **BlazePose GHUM Heavy** | 68.1 / 96.4 | 73.0 / 97.2 | 74.0 / 97.5 |
| BlazePose GHUM Full | 62.6 / 95.5 | 67.4 / 96.3 | 68.0 / 95.7 |
| BlazePose GHUM Lite | 45.0 / 90.2 | 53.6 / 92.5 | 53.8 / 93.5 |
| AlphaPose ResNet50 | 63.4 / 96.0 | 57.8 / 95.5 | 63.4 / 96.0 |
| Apple Vision | 32.8 / 82.7 | 36.4 / 91.4 | 44.5 / 88.6 |

### 5.3 3D accuracy (arXiv 2206.11678)

| Measure | Result |
|---|---|
| 3D mean absolute error, yoga (Table 1) | Heavy 36 mm, Full 39 mm, Lite 45 mm |
| MPJPE / Procrustes-aligned MPJPE, complex in-the-wild poses (Table 4, "BlazePose GHUM Holistic") | 121 mm / 78 mm |

The ground truth for these is GHUM fits or the authors' own evaluation data, not necessarily motion capture; treat them with that in mind (our inference).

### 5.4 Speed

| Source | Heavy model |
|---|---|
| Model card, Pixel 3 | about 4 FPS CPU (XNNPACK), about 19 FPS GPU |
| 2206.11678 Table 2 | Pixel 4 CPU 147 ms, Pixel 4 GPU 22 ms, desktop 10 ms, in-browser 29 ms |

### 5.5 Original 2D paper (earlier model, not Heavy)

On two 1,000-image in-house sets (Table 1), BlazePose Full scored PCK@0.2 of 84.1 (AR) and 84.5 (yoga); OpenPose body scored 87.8 and 83.4. Annotator agreement was 97.2.

## 6. Common questions and answers

Neither paper has an FAQ. These are questions a reader is likely to ask; each answer is labelled.

**Q1. Will it work on drawings, anime or cartoons?**
It was not designed or evaluated for them (docs: data is real-world smartphone photos). In our small test it found flat-coloured renders of one character but none of the thin outline versions. *Source: model card; repo observation.*

**Q2. Why does it find nothing on my line drawing, even at a very low threshold?**
The detector relies on the face and torso looking like a photographed person, and a white figure with thin lines has almost none of that shading or texture. *Our inference.* In our test, thickening the lines on three images did not help.

**Q3. Does it handle several people?**
The model card says it tracks only one person when several are present and lists multiple people as out of scope. The API has a `num_poses` option that can return more, but people close together can be merged by NMS ([issue #4681](https://github.com/google-ai-edge/mediapipe/issues/4681)). *Docs and user reports.*

**Q4. Must the head be visible?**
Yes by design. The detector assumes a visible head (paper §2.2) and the card lists "head is not visible" as out of scope. *Paper and card.*

**Q5. Is the 3D output real metres?**
World landmarks are expressed in metres around the hip centre, but the labels come from body-model fits to 2D images. The card says `z` is not metric, only up to scale, and lists applications needing metric-accurate depth as out of scope. *Card and 2206.11678 §2.*

**Q6. What is the difference between `visibility` and `presence`?**
`presence`: the point is inside the frame. `visibility`: inside the frame **and** not occluded. *Card, definitions.*

**Q7. Does high visibility mean the point is correct?**
No. It is a learned estimate about framing and occlusion, not an accuracy score. In our test, a view with swapped left and right still had a mean visibility of 0.97. *Card definition; repo observation.*

**Q8. Why both a heatmap and a regression branch?**
Heatmaps supervise a lightweight embedding well; regression is cheap at inference and scales to more points without a full-resolution map each (paper §1, §2.5, §4). *Paper.*

**Q9. Why 33 points instead of COCO's 17?**
It is a superset of the COCO, BlazeFace and BlazePalm topologies. The extra hand, foot and face points give rotation and size for follow-up models (paper §2.3). *Paper.*

**Q10. Which variant should I use?**
Heavy is the most accurate and slowest (tables in §5). For still images on a server, Heavy is the sensible default. *Docs; the recommendation is ours.*

**Q11. Can I fine-tune it on drawings?**
Google publishes no training code or training checkpoint, and fine-tuning is an open feature request ([issue #5295](https://github.com/google-ai-edge/mediapipe/issues/5295)). In practice, a model for drawings means training or fine-tuning a different, open model. *Docs and user report; last sentence is our inference.*

**Q12. Does it give me the body outline?**
It can return a person segmentation mask. On our drawings the mask roughly covered coloured characters; on line drawings it was often incomplete. It does not separate body parts. *Code; repo observation.*

**Q13. Does it give joint rotations for rigging?**
No. The GHUM Lifter in the 2022 paper does that step, and it is not part of this bundle. *Paper §4; file contents.*

## 7. Known drawbacks

### 7.1 Stated by Google (model card unless noted)

- Tracks one person only; multiple people is out of scope.
- People further than about 4 m (14 feet) are out of scope.
- A visible head is required.
- Not for metric-accurate depth; `z` comes from synthetic fitting.
- Sensitive to face position, scale and orientation in the input.
- Poor light, noise, motion or face overlap degrade quality and increase jitter.
- With missing limbs or prosthetics it predicts average point locations.
- Not for life-critical decisions; surveillance and identity recognition are out of scope.
- The 2020 model scored below OpenPose on the general AR set (paper Table 1).

### 7.2 Reported by others

- Two people standing close: one detection is dropped ([#4681](https://github.com/google-ai-edge/mediapipe/issues/4681)).
- Unusual poses such as upside down are handled poorly, with no fine-tuning path ([#5295](https://github.com/google-ai-edge/mediapipe/issues/5295), open).
- `num_poses > 1` confuses users because the model is documented as single-person ([#5842](https://github.com/google-ai-edge/mediapipe/issues/5842)).
- Accuracy of the 3D estimates depends strongly on camera angle and exercise (Dill et al., 2023), and a comparison with a Qualisys motion-capture system reported a mean absolute joint-angle error of 8.57 ± 3.06 degrees (Lafayette et al.). We read both **second-hand**, as summarised in [arXiv 2611.28027](https://arxiv.org/abs/2611.28027), not the original studies.

### 7.3 Observed in our tests

The test is **very small**: one anime-style character, 10 views around it (36 degree steps), judged by eye, no ground truth. It shows failure types, not rates.

| Input set | Person found | Notes |
|---|---|---|
| Flat colour renders, confidence 0.3 | 10 of 10 | Mean visibility 0.73 to 0.97; up to 7 of 33 points marked as guesses |
| Thin black outlines, confidence 0.3 and then 0.1 | **0 of 10** | Lowering the threshold did not help |
| Same outlines with thickened lines (3 views) | 0 of 3 | |
| A second set of detailed line drawings, 0.3 then 0.1 | 6 of 10 | 3 of the 6 only at 0.1; several of the skeletons were wrong |

What went wrong when a person **was** found:

- **Left and right swapped** on at least one front three-quarter view (288 degrees), with mean visibility 0.97.
- Face points placed confidently on a head that is mostly turned away.
- On line drawings, legs collapsed or stopped well above the feet, and in one view the face was placed on the upper back.
- Loose clothing hides hips and knees, so those positions cannot be checked and may be guesses (our inference).

"Person found" therefore does **not** mean the pose is correct.

## 8. How we run it

Folder: `mediapipe-pose-cpu/` (Docker, CPU only, `mediapipe==0.10.35`, a small upload page and `POST /analyze`).

| Setting | Ours | Upstream default |
|---|---|---|
| Model file | Heavy, float16, pinned by sha256 (`64437af8...bc7b`) | your choice |
| Running mode | Image (detector on every upload, no tracking or smoothing) | Image |
| Detection and presence confidence | 0.3 (one value for both) | 0.5 |
| `num_poses` | 1 by default, up to 4 | 1 |
| Segmentation mask | On | Off |
| Pre-processing | Transparent areas composited on white; longest side capped at 1536 px | none |
| "Guess" threshold | Points with visibility under 0.5 drawn grey; distances using them left blank | n/a |
| Robustness | Detector runs in a child process that is restarted if native code aborts | n/a |

No weights are retrained or modified. The comparison script in `pose-comparison/` tries confidence 0.3, then 0.1.

## 9. Sources

Read for this document:

- BlazePose paper: https://arxiv.org/abs/2006.10204
- BlazePose GHUM Holistic paper: https://arxiv.org/abs/2206.11678
- GHUM & GHUML paper (Google-hosted PDF): https://storage.googleapis.com/gweb-research2023-media/pubtools/6346.pdf
- Model card, BlazePose GHUM 3D: https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf
- Pose Landmarker guide: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
- Legacy MediaPipe Pose documentation: https://github.com/google-ai-edge/mediapipe/blob/v0.10.14/docs/solutions/pose.md
- Google Research blog: https://research.google/blog/on-device-real-time-body-pose-tracking-with-mediapipe-blazepose/
- Graph source (v0.10.35): `pose_detector_graph.cc`, `pose_landmarks_detector_graph.cc`, `pose_landmarker_graph.cc` under https://github.com/google-ai-edge/mediapipe/tree/v0.10.35/mediapipe/tasks/cc/vision
- GHUM README: https://github.com/google-research/google-research/tree/master/ghum
- GitHub issues #4681, #5295, #5842 in google-ai-edge/mediapipe
- arXiv 2611.28027 (for the two second-hand accuracy studies): https://arxiv.org/abs/2611.28027
- The released `.task` files (tensor shapes and weight counts)
