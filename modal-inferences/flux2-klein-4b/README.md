# FLUX.2 klein 4B on Modal

In-betweening test: frame A + frame B + rough in-between frame + prompt -> one clean PNG.

**Status: runs on an L40S. In-between quality is not reliable yet (tested 2026-12-26).**

- Model: `black-forest-labs/FLUX.2-klein-4B`, revision `e7b7dc27`, Apache 2.0, public
- GPU: L40S. 1024x1024, 4 steps: about 6 s per image; model load about 9 s; peak memory 17.3 GB allocated, 19.4 GB reserved
- Cold start seen: 2 minutes, and once 10 minutes waiting for a free L40S
- Weights Volume: `flux2-klein-4b-weights` (`/model`). Results: `flux2-klein-4b-outputs`

## What the test showed

Three sets from the turntable renders in `Experiment/sample characters sketches/` (frames at 36 degree
steps, so the true middle frame is known). The roughs were made up: two by distorting the true frame,
one a stick figure.

- Flat colour, detailed rough: follows the rough's pose. With the default prompt it left the legs
  uncoloured and added outlines; "Stick to the rough's pose" fixed the colour, outlines remain.
- Line art, detailed rough: depends on the seed. Seed 0 mixed frame A's upper body with frame B's legs;
  seed 1 followed the rough's angle much better. Try a few seeds.
- Stick-figure rough: mostly frame A with extra arms from frame B. Not usable.

## Test page

```bash
MODAL_ENVIRONMENT=paarth-rabbitlabs /home/paarth/workspace/rabbit-labs/.venv/bin/python ui.py
# then open http://127.0.0.1:8091
```

The page has a Test tab with live container logs, and a Report tab built from the files in `results/`
(hand-written verdicts are in `results/verdicts.json`).

Run it from this folder. Finished runs are kept in `results/from-ui/`. "Test sets" buttons appear for
folders in `results/testdata/` that hold `a.png`, `b.png` and `rough.png`.

## Run

Run from this folder, with the `omkulkar` profile.

```bash
export MODAL_ENVIRONMENT=paarth-rabbitlabs
M=/home/paarth/workspace/rabbit-labs/.venv/bin/modal

$M run app.py::smoke                                   # test drawings (a moving ball)
$M run app.py::smoke --frame-a a.png --frame-b b.png --rough r.png
$M volume get flux2-klein-4b-outputs /smoke-test.png .
```

Many jobs:

```bash
$M run --detach app.py::batch --jobs jobs.json
$M volume get flux2-klein-4b-outputs / ./results
```

`jobs.json` (image paths are relative to this file):

```json
[
  {"id": "shot1-f02", "payload": {"frame_a": "f01.png", "frame_b": "f03.png", "rough": "r02.png",
                                  "prompt": "optional", "seed": 0}}
]
```

Optional payload keys: `prompt`, `seed` (0), `steps` (4), `width`, `height`.

## How the three images are passed

`Flux2KleinPipeline(image=[a, b, rough], prompt=...)`. In diffusers 0.43.0 each image in the list is
encoded separately and added as its own reference, in list order. So the prompt calls them image 1, 2 and 3.
The rough frame is a reference only: nothing forces the output to keep its lines or pose.

- Each reference is capped at about 1 megapixel and cropped to multiples of 16.
- References must be at least 64 px on each side, with an aspect ratio of at most 8:1.
- Output size follows frame A unless `width`/`height` are given.
- Transparent areas are filled with white.
- The model is distilled: `guidance_scale` is ignored, so there is no negative prompt.

## Packages

Pinned in `app.py`. `diffusers==0.43.0` provides `Flux2KleinPipeline`. `torch==2.8.0` is a chosen
stable version, not one the model requires.

The repo's `flux-2-klein-4b.safetensors` (a single-file copy of the transformer) is not downloaded.

No NSFW or content filter is applied. The model card recommends one for deployment.
