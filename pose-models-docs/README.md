# Pose estimation models for character drawings

Technical notes on five pose estimators tried on character sketches. Each file covers architecture, training, datasets, reported results, common questions and known drawbacks.

| Model | File | Built for | Output |
|---|---|---|---|
| Meta AnimatedDrawings | [animated-drawings.md](animated-drawings.md) | Amateur drawings of human figures | Box, mask, 17 2D keypoints |
| Sketch2Pose | [sketch2pose.md](../modal-inferences/sketch2pose/sketch2pose.md) | Character sketches | 3D SMPL-X pose and camera |
| bizarre-pose-estimator | [bizarre-pose-estimator.md](bizarre-pose-estimator.md) | Anime and manga illustrations | 25 2D keypoints, mask, box (one character) |
| MediaPipe Pose Landmarker (heavy) | [mediapipe-pose.md](mediapipe-pose.md) | Photos of real people | 33 landmarks, image and approximate 3D |
| YOLO26x-pose | [yolo26-pose.md](yolo26-pose.md) | Photos of real people | 17 2D keypoints, several people |

## Architecture and training data

| Model | Architecture | Main training data |
|---|---|---|
| AnimatedDrawings | Mask R-CNN (ResNet-50 FPN) detector, then ResNet-50 heatmap pose network | Amateur Drawings Dataset, 178,166 drawings |
| Sketch2Pose | HRNet-W48 joints, HRNet-W32 self-contact, SPIN initial guess, then per-image optimisation | 14,462 hand-annotated skeletons on sketches (paper figure) |
| bizarre-pose-estimator | Features from an illustration tagger (ResNet50) and Keypoint R-CNN (R101-FPN), with a small pose head | 3,200 annotated illustrations for pose; 837k tagged images for the tagger |
| MediaPipe | Detector, then BlazePose encoder-decoder on a 256x256 crop | Real-human photos; dataset not released |
| YOLO26x-pose | Single-stage CNN, about 57.6 M parameters | COCO keypoints, after Objects365 detection pretraining |

## Which to try for what

These are suggestions from the training domains and our few tests, not from a benchmark.

| Need | Start with | Watch for |
|---|---|---|
| Rough or hand-drawn figure, 2D joints | AnimatedDrawings | Left and right swapped on a back view |
| 3D pose from a sketch | Sketch2Pose | Body can face the wrong way; slow; SMPL-X is non-commercial |
| Finished anime illustration, 2D joints | bizarre-pose-estimator | One full-body character only; always returns points |
| Photo of a person | MediaPipe or YOLO26 | Not trained on drawings |

## Comparing the numbers

The accuracy figures in these files **cannot be ranked against each other**. They use different test sets, keypoint sets and metric definitions. For example, bizarre-pose uses its own OKS and PCKh definitions, and MediaPipe's model card reports tracking mode on photos.

No common benchmark on the same sketches has been run here. Our own tests were small, judged by eye and without ground truth.

## Licences

Check these before any product use. This is a summary, not legal advice.

| Model | Licence |
|---|---|
| AnimatedDrawings | MIT (code, weights, dataset) |
| Sketch2Pose | No licence file in the repository; project page links MIT; needs SMPL-X (non-commercial) |
| bizarre-pose-estimator | AGPL-3.0 |
| MediaPipe Pose | Apache 2.0 (model card) |
| YOLO26 | AGPL-3.0 or paid Ultralytics Enterprise licence |
