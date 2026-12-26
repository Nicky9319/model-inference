# bizarre-pose-estimator on Modal

One illustrated character in; 17 body keypoints, a bounding box and a character mask out (2D only).
Upstream: [ShuhongChen/bizarre-pose-estimator](https://github.com/ShuhongChen/bizarre-pose-estimator) at commit `b72005c2…`. Licence: **AGPL-3.0**.

## Test page

```bash
cd modal-inferences/bizarre-pose
MODAL_ENVIRONMENT=paarth-rabbitlabs /home/paarth/workspace/rabbit-labs/.venv/bin/python ui.py   # http://127.0.0.1:8096
```

Drop, paste or choose pictures to preview them, pick CPU or GPU, then press Run. Runs are kept in `results/` (ignored by git). Ctrl+C stops the Modal app.

## Command line

```bash
export MODAL_ENVIRONMENT=paarth-rabbitlabs
M=/home/paarth/workspace/rabbit-labs/.venv/bin/modal
$M run app.py::smoke --image drawing.png          # CPU
$M run app.py::smoke --image drawing.png --gpu    # T4
$M run app.py::setup                              # once; only again if the Volume is deleted
```

## Setup

- Python 3.11 for Modal, plus a Python 3.8 venv for upstream: PyTorch 1.8.1 + CUDA 11.1, detectron2 0.6. The same image runs on CPU and T4.
- `worker.py` keeps the models loaded and runs upstream's `_scripts/pose_estimator.py` code, with checkpoint `feat_concat+data.ckpt`.
- Weights: Volume `bizarre-pose-weights`. The authors' original Drive folder now holds only `redirect.txt`; `app.py` uses the zip it points to.

## Measured on 2026-12-26

| Where | Model time per picture | Model load | GPU memory |
|---|---|---|---|
| CPU, 4 cores | 7.8–8.9 s | 15–18 s | – |
| T4 | 0.3–0.75 s | 23–28 s | 841–916 MiB |

A first picture took about 30 s end to end on either; a later one on a warm T4 took 2.6 s.
CPU and GPU gave identical keypoints on upstream's `megumin.png`. Accuracy was only judged by eye, on two pictures.

## Benchmark, 2026-12-26

11 pictures (`megumin.png` and `pose-comparison/inputs/`), 2 passes, one at a time, warm container. Medians:

| | CPU, 4 cores | T4 |
|---|---|---|
| Model time | 7.45 s (7.26–7.90) | 0.20 s (0.18–0.24) |
| Round trip from the laptop | 8.26 s | 1.10 s |
| Cold start, first picture | 29.7 s | 39.3 s |

CPU thread count and core count were not tuned.

**Caution on the CPU figures:** a later run of one 1024×576 picture took 9.0 s in one container and 2.3 s in another,
so CPU time depends heavily on the machine Modal gives you. The GPU time stayed about 0.2 s.

## Trim white space (page option, on by default)

Crops to the non-white content, then pads the narrow side to a square. The mask network scales the SHORT side
to a fixed size, so a tight narrow crop is no cheaper. One picture, median of 5, same container per device:

| Input | CPU | T4 |
|---|---|---|
| Original 1024×576 | 2.32 s | 0.21 s |
| Tight crop 218×555 | 2.28 s (10.47 s against 9.01 s on another machine) | 0.24 s |
| Trimmed, square 555×555 | 1.75 s | 0.18 s |

Saved keypoints are in the trimmed picture's coordinates.

## Side and back views, 2026-12-26

Facing direction estimated from the dataset's 4,000 annotations (shoulder width against torso length):
front 42%, front three-quarter 37%, side 11%, back three-quarter 8%, back 2%.
By eye, only about 2 to 4 of 24 sampled "side" pictures were plain upright profiles; the rest were lying, bending or twisting.
The paper reports 21% "back-related", counted from Danbooru tags, so it is not the same measure.

On our ten outline views (`pose-comparison/inputs/`), judged by eye: 0°, 36°, 288° and 324° are usable;
72° to 252° put shoulders too low or cross the arms.
