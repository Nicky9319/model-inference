# Modal hosting checklist (temporary)

This folder holds only models hosted and run on Modal. One subfolder per model.
We do one model at a time: host, test, record, then move to the next.
General Modal steps are in `SOP.md`.

## Before the first model

- [x] Modal venv: `/home/paarth/workspace/rabbit-labs/.venv`
- [x] Profile `omkulkar`, environment `paarth-rabbitlabs` (set `MODAL_ENVIRONMENT`; `main` refuses this account)
- [ ] Spending limit for this work: `________`

## Progress

| # | Model | What it does | Data you need | Folder | GPU to start | Status |
|---|---|---|---|---|---|---|
| 1 | FLUX.2 klein 4B | Makes a new image from reference images and a text instruction | Sets of 3 images: frame A, frame B, rough frame | `flux2-klein-4b/` | L40S (48 GB) | Tested on GPU, UI built; runs, quality unreliable |
| 2 | Qwen-Image-Edit-2511 | Edits or combines images following a text instruction | The same 3-image sets as klein | `qwen-image-edit-2511/` | A100 80 GB | Tested on GPU, UI built; in-betweens not usable yet |
| 3 | See-through | Splits an anime character into layers (hair, face, clothing and so on) as a PSD | Single anime-style drawings of one character, ideally coloured | `see-through/` | L4 (24 GB) | Tested on GPU, UI built; unreliable on our outline sketches |
| 4 | Sketch2Pose | Estimates a 3D body pose from a drawing | Single sketches of one character, humanlike body | `sketch2pose/` | L4 (24 GB) | Tested on GPU, UI built; works, one front view faced backwards |
| 5 | CLIPasso | Turns a picture into a line sketch with a chosen number of strokes | Default: the 4 sample images in its repo (camel, flamingo, horse, rose). Our own: one object, ideally square, plain background | `clipasso/` | T4 (16 GB) | Built, tested, UI working, sweep done |

## 1. FLUX.2 klein 4B

Input: frame A, frame B and a rough frame. Output: PNG.
Model: `black-forest-labs/FLUX.2-klein-4B`, `Flux2KleinPipeline`

- [x] Write `app.py` and `README.md`
- [x] Download weights to a Modal Volume
- [ ] Smoke test: one image comes out
- [ ] Confirm it takes all three images together
- [ ] Test on our sample sets
- [ ] Record peak memory, seconds per image and cost in `README.md`
- [ ] Check nothing is left running (`modal app list`)
- [ ] Verdict on output quality: `________`

## 2. Qwen-Image-Edit-2511

Input: frame A, frame B and a rough frame. Output: PNG.
Model: `Qwen/Qwen-Image-Edit-2511`, `QwenImageEditPlusPipeline`

- [x] Write `app.py` and `README.md`
- [x] Download weights to a Modal Volume
- [ ] Smoke test: one image comes out
- [ ] Test on the same sample sets as klein
- [ ] Record peak memory, seconds per image and cost in `README.md`
- [ ] Check nothing is left running (`modal app list`)
- [ ] Verdict on output quality: `________`

## 3. See-through

Input: one anime-style drawing. Output: layered PSD.
Repo: https://github.com/shitagaki-lab/see-through (notes in `../see-through/README.md`)

- [x] Write `app.py` and `README.md` (their repo, Python 3.12, PyTorch 2.8.0)
- [x] Download both sets of weights to a Modal Volume
- [ ] Smoke test: one PSD comes out
- [ ] Test on our drawings
- [ ] Record peak memory, seconds per image and cost in `README.md`
- [ ] Check nothing is left running (`modal app list`)
- [ ] Verdict on how cleanly the parts separate: `________`

## 4. Sketch2Pose

Input: one character sketch. Output: 3D pose files and preview images.
Logic and limits: `SOP.md` section 13.

- [ ] Confirm the non-commercial SMPL-X licence is acceptable for this use
- [x] Write `app.py` and `README.md` (start from `sketch2pose/cpu/Dockerfile`, with GPU PyTorch and `--device cuda`)
- [x] Put the weights and SMPL-X file in a private Modal Volume
- [ ] Smoke test: one sketch gives a 3D result
- [ ] Test on the same sketches as the CPU version
- [ ] Record peak memory, seconds per sketch and cost in `README.md`
- [ ] Check nothing is left running (`modal app list`)
- [ ] Verdict on pose accuracy: `________`

## 5. CLIPasso

Input: a photo and a stroke count. Output: SVG sketch and loss curve.
Goal: test how differentiable rendering behaves with more strokes, and how the loss changes.
Context: `SOP.md` section 14.

- [ ] Confirm the non-commercial licence is acceptable for this use
- [x] Write `app.py`, `Dockerfile`, `plot.py` and `README.md` (not yet run)
- [x] Build diffvg with GPU support in a CUDA 11 image
- [x] Smoke test: one 16-stroke SVG comes out
- [x] Upload page for our own pictures, SVG included (`ui.py`)
- [x] Time one full run, then estimate the sweep cost before starting it
- [x] Check `rose.jpeg` for a background: plain white, masking off
- [x] Sweep the 4 default images x 4, 8, 16, 32, 64, 128 strokes (24 runs), same seed and iterations
- [x] Save for every run: SVG, loss curve, final and best loss, run time, peak memory
- [x] Plot loss against stroke count, and put the sketches side by side
- [x] Note what goes wrong at high stroke counts
- [ ] Check nothing is left running (`modal app list`)
- [ ] Conclusion (to confirm): more strokes lower the loss up to about 32; beyond that it depends on the image

## Done when

All five are hosted, tested and have a recorded verdict.
