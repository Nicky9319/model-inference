# See-through on Modal

One anime illustration in, layered PSD out. Upstream: https://github.com/shitagaki-lab/see-through
(code Apache-2.0), pinned to commit `fc4440db7c076518e313f378e28b1504e9886a95`. Background: `../../see-through/README.md`.

**State (2026-12-26):** runs on an L4. At the default 1280 resolution one image takes about 8 minutes on the GPU
(about $0.12) and peaks at 16.3 GiB (16651 MiB).

Quality from single runs:

| Input | Result |
|---|---|
| Upstream's sample (flat-colour anime, white background) | clean: hair, face, eyes, glasses, top, shorts, arms, legs, shoes |
| Coloured 3D render, white background | usable but incomplete: sleeves and sandals missing, straw hat merged into the top |
| Same render, transparent background | worse: shorts and hat missing as well, so the upload step now puts everything on white |
| Outline drawing, no colour | poor: shorts missing, hair barely split |

A part the model misses is simply absent from the PSD, with no warning.

## Test page

```bash
cd /home/paarth/workspace/model-inference/modal-inferences/see-through
MODAL_ENVIRONMENT=paarth-rabbitlabs /home/paarth/workspace/rabbit-labs/.venv/bin/python ui.py   # http://127.0.0.1:8093
```

Upload (PNG, JPG, WEBP or SVG), run, view each layer and the combined stack, download the PSD.
The page also shows live container logs and a Report tab of the tested runs (notes in `results/report.json`).
Finished runs are kept in `results/from-ui/` (gitignored). Each run is a paid GPU run; runs queue on one GPU.

## Run

```bash
cd /home/paarth/workspace/model-inference/modal-inferences/see-through
export MODAL_ENVIRONMENT=paarth-rabbitlabs      # Modal profile: omkulkar
M=/home/paarth/workspace/rabbit-labs/.venv/bin/modal

$M run app.py::smoke --image /path/to/drawing.png          # starts an L4 GPU (costs money)
$M run app.py::smoke --image /path/to/drawing.png --tblr-split   # also split left/right parts
$M volume get see-through-outputs /drawing .               # fetch results
```

Results are in `see-through-outputs` under `/<image name>/`: `<name>.psd` (layers), `<name>_depth.psd`,
`<name>.psd.json`, and a `<name>/` folder of intermediate PNGs. `--image` takes several paths separated by commas. The smoke command passes the file as it is (no white
background added). The same image name overwrites.

Already done, only needed again after changing models: `$M run --detach app.py::download`, then `$M run app.py::check`.

## Models (in `see-through-weights`, about 13.7 GB)

| Model | Size | Use | Model licence |
|---|---|---|---|
| `layerdifforg/seethroughv0.0.2_layerdiff3d` | 10.2 GB | the part layers | openrail++ |
| `24yearsold/seethroughv0.0.1_marigold` (redirects to `layerdifforg/`) | 3.3 GB | depth, for layer order | openrail++ |
| `dreMaz/AnimeMangaInpainting` `lama_large_512px.ckpt` | 0.2 GB | hair inpainting, only with `--tblr-split` | not checked |

The HF repos are pinned by revision in `app.py`; the LaMa file is taken from `main`.
Runs set `HF_HUB_OFFLINE=1`, so a missing model fails instead of downloading.

`prs-eth/marigold-depth-v1-1` appears in the upstream code, in a function that is never called, so it is not downloaded.

## Packages

Python 3.12, PyTorch 2.8.0 (cu128), upstream `requirements.txt` at the pinned commit. GPU: L4 (24 GB);
upstream states about 12-16 GB at the default 1280 resolution. If it runs out of memory, the script has `--group_offload`
(not exposed in `app.py`).
