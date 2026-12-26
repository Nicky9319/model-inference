# Sketch2Pose on Modal

One character sketch in, a fitted SMPL-X body out. Upstream: [kbrodt/sketch2pose](https://github.com/kbrodt/sketch2pose) at commit `c027b652…`, the same one as `cpu/`. Background and research notes: [sketch2pose.md](sketch2pose.md).

## Licence

SMPL-X needs registration (https://smpl-x.is.tue.mpg.de) and is **non-commercial**. Its zip is only in the private Volume `sketch2pose-weights`; keep it out of git and images. The upstream repo has no licence file.

## Test page

```bash
cd modal-inferences/sketch2pose
MODAL_ENVIRONMENT=paarth-rabbitlabs /home/paarth/workspace/rabbit-labs/.venv/bin/python ui.py   # http://127.0.0.1:8094
```

Upload one sketch (PNG, JPEG, WebP or SVG; the page turns it into a PNG), watch the fitting stages, then view and download the results. The page also shows the container logs live, and a Report tab with graphs and a verdict for the saved runs. Runs are kept in `results/` (ignored by git). Ctrl+C stops the Modal app.

**Pose only** (checkbox, or `smoke --pose-only`) stops after the 2D joints and SPIN's first 3D guess. That body is not fitted to the sketch. The Report tab counts full runs only.

## Command line

```bash
cd modal-inferences/sketch2pose
export MODAL_ENVIRONMENT=paarth-rabbitlabs
M=/home/paarth/workspace/rabbit-labs/.venv/bin/modal   # profile omkulkar

$M run app.py::smoke --image /path/to/sketch.png       # starts an L4 GPU (costs money)
$M volume get sketch2pose-outputs <run-id> ./results/  # <run-id> is printed by smoke
```

Input: PNG, JPEG or WebP (not SVG). Transparency is put on white.

Already done once, needed again only if the Volume is deleted:

```bash
$M volume put sketch2pose-weights cpu/assets/models_smplx_v1_1.zip /smplx/models_smplx_v1_1.zip
$M run app.py::setup   # CPU: public weights + unpack SMPL-X
$M run app.py::check   # CPU: imports and model loading
```

## Setup

- GPU: L4. Flags: `--device cuda --use-contacts --use-natural --use-cos --use-angle-transf`.
- Image: Python 3.11 for Modal, plus a Python 3.10 venv for the upstream code, run by subprocess.
- torch 2.14.1 / torchvision 0.29.1 (CUDA 12.6); other versions pinned to the working CPU image (`constraints.txt`).
- The two 2D networks run through OpenCV's DNN module, which uses the CPU even on the GPU machine.
- Rendering uses OSMesa (CPU), with the same patches as the CPU version.
- Outputs Volume: `sketch2pose-outputs`, one folder per run.
## Measured on 2026-12-26 (L4, one run each)

| Sketch | `pose.py` | Wall time, command to result | Peak GPU memory | Result |
|---|---|---|---|---|
| Upstream test image `Sketch13.png` | 177 s | 533 s | 10,579 MiB | Pose and facing direction match |
| `pose-comparison/inputs/az0_outline.png` (front view) | 168 s | 256 s | not measured | Limbs roughly fit, **body faces away** |

The back-facing result also happened in the CPU run of the same character. The rendering is not the cause: the mesh itself faces away from the camera. One line drawing does not fix depth, so check the facing direction of every result.
