# SAM lab: click a part, compare what each model selects

One page for the SAM family, images only. EdgeSAM and FastSAM-s run on this machine's CPU or a GPU; the others run on Modal GPUs (T4).

```bash
./start.sh     # then open http://127.0.0.1:8090; Ctrl+C stops the page and the GPU side
```

`docker compose down` in `cpu/` stops the CPU service.

Drop, paste (Ctrl+V) or click to choose an image. Click to include, right-click or Shift+click to exclude, drag for a box.
Text prompts work with FastSAM (matched by CLIP; FastSAM-s also on CPU) and SAM 3; the other models take clicks and boxes only.
With only CPU models ticked, each click runs straight away; with a GPU model ticked, press Run.
Results show as a highlight, cut-out or mask, zoomed to the whole image, the drawing or the selection.
Click a result to see it full screen; the arrow keys switch between models.

| Folder | What is in it |
|---|---|
| `core/` | model list, EdgeSAM ONNX code, shared request handling |
| `cpu/` | Docker service for EdgeSAM and FastSAM-s (port 8190, no page) |
| `gpu/` | Modal app |
| `web/` | the page and its server |
| `results/`, `gpu/results/` | test outputs (not in git) |

## Models and what they take

Measured on 2026-12-27 on a 1024 x 1024 line drawing with one click. One run each.
GPU is a Tesla T4. "Time" is encoding plus decoding, without loading or network.

| Model | Parameters | Download | Peak GPU memory | GPU time | Licence |
|---|---|---|---|---|---|
| EdgeSAM 3x | 9.6M | 39 MB | 153 MB | 0.07 s | S-Lab 1.0, **non-commercial** |
| MobileSAM | 10.1M | 41 MB | 308 MB | 0.09 s | Apache-2.0 |
| EdgeTAM | 9.1M | 56 MB | 337 MB | 0.08 s | Apache-2.0 |
| FastSAM-s | 11.8M | 24 MB | 187 MB | 0.12 s | AGPL-3.0 |
| FastSAM-x | 72.2M | 145 MB | 610 MB | 0.17 s | AGPL-3.0 |
| SAM 2.1 tiny | 31.4M | 156 MB | 523 MB | 0.14 s | Apache-2.0 |
| SAM 2.1 small | 38.5M | 184 MB | 552 MB | 0.16 s | Apache-2.0 |
| SAM 2.1 base+ | 73.3M | 324 MB | 747 MB | 0.25 s | Apache-2.0 |
| SAM 2.1 large | 216.9M | 898 MB | 1.4 GB | 0.59 s | Apache-2.0 |
| SAM ViT-B | 93.7M | 375 MB | 2.1 GB | 0.35 s | Apache-2.0 |
| SAM ViT-L | 312.3M | 1.2 GB | 3.6 GB | 0.90 s | Apache-2.0 |
| SAM ViT-H | 641.1M | 2.6 GB | 5.0 GB | 1.69 s | Apache-2.0 |
| SAM 3, text | 840.4M | 3.4 GB | 3.9 GB | 1.8 s | SAM Licence, gated |
| SAM 3, click or box | 458.3M | (same file) | 2.4 GB | 1.7 s | SAM Licence, gated |

- Parameters are for the image model loaded here; published SAM 2.1 and EdgeTAM figures can be higher because they include the video parts.
- GPU memory is what PyTorch allocated; the driver adds some on top.
- **EdgeSAM on CPU** (ONNX, 8 threads, Core Ultra 9 185H): about 0.5 s to encode an image, 0.05-0.13 s per further click, about 0.3 GB of RAM.
- **FastSAM-s on CPU**: about 0.5 s per click or box at 1024 px (no reuse between clicks), about 0.6 GB of RAM for clicks only.
- The other models' CPU time and RAM have not been measured.

## What one click did on our drawing

A click on Luffy's chest selected the whole character in every model except SAM 2.1 large, which selected the torso.
This is one click on one drawing, not a ranking. Boxes and exclude points narrow the selection.

## SAM 3

Needs approval at https://huggingface.co/facebook/sam3 and a read token from that account in `sam/.env`
as `HF_TOKEN=...` (not in git). Restart `./start.sh` after adding it.

Text and clicks/boxes use two different models from the same file, so switching between them reloads (a few seconds).
Tested on 2026-12-28 on a coloured drawing: "straw hat", "bird" and "sandal" (both sandals), one click and one box all gave sensible masks.

## GPU side

- From `gpu/`, with `MODAL_ENVIRONMENT=paarth-rabbitlabs`: `modal run app.py::smoke --image picture.png --point 500,340`.
- Containers stop after 120 idle seconds. Weights (about 10 GB) stay in the `sam-weights` Volume, charged as storage.
- A cold start takes about half a minute; loading another model on a warm GPU takes a few seconds.
