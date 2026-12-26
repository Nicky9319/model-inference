# AniDiffusion on Modal

A few joint-annotated frames of one character in; that character in new skeleton poses out (2D, 512×512).
Paper: *How to Train Your Dragon* ([arXiv 2503.15586](https://arxiv.org/abs/2503.15586)).
Upstream: [jaclyngu/AniDiffusion](https://github.com/jaclyngu/AniDiffusion) at commit `1d82274e…`. **No licence file.**

Each new character needs its own fine-tune, starting from the authors' checkpoint.

## Run

```bash
cd modal-inferences/anidiffusion
export MODAL_ENVIRONMENT=paarth-rabbitlabs
M=/home/paarth/workspace/rabbit-labs/.venv/bin/modal
$M run --detach app.py::download     # once: weights -> Volume anidiffusion-weights
$M run app.py::check                 # CPU check
$M run --detach app.py::finetune     # 2000 steps, then render (L40S)
$M run app.py::render                # render again from the last fine-tune
$M volume get anidiffusion-outputs /edina/032000/val_test ./results/edina-2000
```

Outputs: `res_img/` is the model's picture, `gt_img/` the real frame, `pose_img/` the skeleton given.
## Pose page

```bash
MODAL_ENVIRONMENT=paarth-rabbitlabs /home/paarth/workspace/rabbit-labs/.venv/bin/python ui.py   # http://127.0.0.1:8097
```

Choose a character card (`edina` or a Luffy angle; `/#luffy_side` opens one directly), start from one of its real poses, then drag the joints. A dot rotates
its bone about the parent joint and carries everything further out; bone lengths are locked. The rig hangs from the neck:
the nose turns the head, and the square at the neck moves the whole skeleton. Press Generate.

Undo is Ctrl+Z. An activity log and the Modal container logs are under the pictures.
A new character gets a card when it has a checkpoint in `anidiffusion-outputs` and a `dataset/<name>` folder, theirs or
ours. It takes no picture uploads.
`worker.py` keeps the model loaded on an A10G (about 8 s per pose, about 35 s from cold; the GPU stops after 3 idle minutes).
Drawings are saved in `results/poses/`. One frame drawn this way matched the full render (mean pixel difference 0.3 of 255).

A pose far from the real ones can break the picture: swinging the tail up 35 degrees detached it from the body (one try).

## Changes needed to run it

- `lambdalabs/sd-image-variations-diffusers` is now `lambda/…` on Hugging Face.
- `av` 11.0.0 → 12.0.0 (no Python 3.10 wheel for 11).
- `setuptools<70` (CLIP and mlflow import `pkg_resources`).
- `wandb` added (imported, not in `requirements.txt`).
- Modal needs Python 3.11+, so their code runs in a 3.10 venv at `/opt/venv`.

Their Python code is unchanged. The wrapper edits a copy of the config for step count and output folder.

## Measured on 2026-12-26, `edina` example, L40S

| | Time | Peak GPU memory |
|---|---|---|
| Fine-tune, 2000 steps | 21.5 min | 25,386 MiB |
| Render, 33 frames | 2.4 min | 13,870 MiB |

The 512 px fine-tune ran out of memory on a 24 GB A10G.

## Result, judged by eye

`edina` is a running fox: 3 training frames (test positions 0, 1 and 32), 33 test frames.
Nine frames were checked. Body, head and pose follow the real frames closely. Some unseen poses have
faults in the far hind leg and tail (a gap at the tail root at frame 4, white patches at frames 8 and 12),
and a faint mottled background.
No numeric score was computed. Only this example has been run; none of our own characters.

## Luffy, three viewing angles (2026-12-27)

```bash
B=<dataset-3d-2d>/Blender-assets/colour/luffy
python3 detect.py $B                 # YOLO26 pose (yolo-pose-cpu on :8087) -> dataset/yolo/
python3 build.py $B                  # -> dataset/luffy_{front,three_quarter,side}/ and overlay-*.png
$M run app.py::check --character luffy_front
$M run --detach app.py::finetune --character luffy_front   # one run per angle; they can run in parallel
```

Each angle trains on its 8 `wave` frames (15 joints). The test set adds 4 `walk` frames, rescaled to the wave camera.
In `side`, the hidden far arm is copied from the near one and the shoulders and hips are held 12 px apart.
`app.py` builds each config from `edina`'s.

2000 steps on L40S took 22 to 23 min per angle, peak 25,390 MiB.
Mean pixel difference from the real frame (0-255), trained / unseen: front 3.3 / 6.6, three-quarter 3.0 / 7.4,
side 2.3 / 7.1. **Judged by eye, the faces are broken** (worst in front), even on trained frames. Body, clothes and arm
poses hold on trained frames; walking legs are roughly right in three-quarter; side walk draws a wrong near arm.

## For our own character

3–5 frames in different poses from one viewing angle, `train.json` and `test.json` with joints and their
connections, and a config copied from `edina`'s with `target_joints` listed back to front.
`build.py` does this for Luffy from YOLO keypoints; their repo has no annotation tool.
