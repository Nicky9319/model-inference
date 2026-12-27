# DINO lab: matching, segmentation and depth

One page, each model on CPU (this machine) or GPU (Modal):

Everything for DINO is in this folder:

| Folder | What is in it |
|---|---|
| `core/` | the code that runs the models, used by both sides (`depth-anything/` also borrows it) |
| `cpu/` | the Docker service (port 8189, no page), weight download, benchmark |
| `gpu/` | the Modal app |
| `web/` | the page and its server, `ui.py` |
| `weights/`, `data/`, `results/` | DINOv3 files, saved timings, test outputs (not in git) |

```bash
./start.sh     # then open http://127.0.0.1:8088; Ctrl+C stops the page and the GPU side
```

It starts the CPU service in Docker (port 8189, no page of its own) and then the page. `docker compose down` in `cpu/` stops the CPU service.

Every run made through this page is saved in `data/timings.jsonl` (not in git); **Timing history** at the bottom of the page shows the typical figures.

Click a box to choose a file, drag an image anywhere on the page, or paste with Ctrl+V. Tick models on the left and set CPU or GPU on each.

Four tabs share the uploaded images:

- **Feature matching** (needs A and B): lines join patches that are each other's best match; hover a point to isolate it.
- **Segmentation** (A, B or both): groups similar patches into 2-48 coloured regions, shared between the two images. The regions have no names, and this is not a trained segmentation head.
- **Depth** (A, B or both): colours each picture from near (red) to far (blue). Colours are relative to each picture, not distances.
- **Hybrid** (needs A and B): matches, then removes every match whose two ends fall in different regions. It cannot catch a wrong match inside one region (such as left for right), and it can drop a correct match near a region border.

## Models

DINOv2 S, B and L, and DINOv3 ViT S, B, L, H+ (840M) and ConvNeXt B, L. ConvNeXt gives one patch per 32 x 32 pixels (ViT: 16), so its matches and regions are coarser.

**GPU only:** DINOv3 ViT-7B (27 GB) for matching and segmentation, and DINOv3's own depth model (the same backbone plus its depth head), run on an L40S. A cold start takes a few minutes.

DINOv3 is under Meta's DINOv3 License. Its weights are Meta's original files, run with Meta's code, and are not in git. To fetch them again, request access, save the emailed links as `{"file name": "URL"}` JSON, then `python3 cpu/fetch_weights.py links.json` (CPU) and `modal run app.py::fetch_meta --links links.json` (GPU). The links expire.

### Depth models

| Model | Licence | CPU, seconds per pair | T4, seconds per pair |
|---|---|---|---|
| Depth Anything V2 S | Apache-2.0 | 1.4 | 0.15 |
| Depth Anything V2 B | CC-BY-NC-4.0 (non-commercial) | 3.7 | 0.26 |
| Depth Anything V2 L | CC-BY-NC-4.0 (non-commercial) | 11.5 | 0.53 |
| DINOv2 S + DPT (NYU indoor) | Apache-2.0 | 3.3 | 0.22 |
| DINOv2 B + DPT (NYU indoor) | Apache-2.0 | 6.2 | 0.32 |

One run each at 448, 2026-12-27. All use a DINOv2 backbone. DINOv3's own depth model is listed above. On our one test pair (`luffy_standing_10`), Depth Anything showed the most detail between body parts. The NYU heads were patchy, and DINOv3 7B (0.9 s on L40S) gave mostly a smooth top-to-bottom gradient.

## API

`GET /models` lists model keys (see `core/models.py`; depth keys start with `d-`).

`POST /depth?model=KEY&size=...&crop=0|1&mask=0|1` with the body of `/segment`. `mask=1` (default) colours only the drawing.

`POST /match?model=KEY&size=224|448|672&lines=0|1&all=0|1` with JSON `{"a": <base64 image>, "b": <base64 image>}`. `lines=1` matches only patches holding a line or edge; `all=1` returns the best match for every patch of A, not only mutual pairs.

`POST /segment?model=KEY&size=...&parts=2..48&lines=0|1` with the same body (`b` optional). `lines=1` colours only the drawn lines.

Both endpoints take `crop=0|1` (default 1): cut away the blank canvas around the drawing before resizing, so it fills the model input. Each image is cropped on its own.

`POST /hybrid` takes the parameters of `/match` plus `parts`; each match gets `same: true|false`.

Images may be PNG, JPEG and other raster formats, or SVG (rendered at 1344 px wide, or larger so that a small drawing stays sharp after cropping).

## Limits

- A match is only as precise as one patch.
- Left/right and repeated shapes can be matched wrongly.
- Background removal assumes a plain backdrop, taken from the top-left pixel.

Benchmarking the other sizes: see [cpu/BENCHMARK.md](cpu/BENCHMARK.md).

## GPU side (`gpu/app.py`)

- T4 for every model except the two DINOv3 7B ones, which use an L40S (48 GB). GPU containers stop after 120 idle seconds.
- Volume `dinov3-weights`: Meta's DINOv3 files under `meta/` (about 34 GB, charged as storage), Hugging Face models under `hub/`.
- From `gpu/`: `modal run app.py::fetch_meta --links links.json` fetches Meta's files, checked against the hash in each name; `::smoke_v3 --a A.png --b B.png` runs DINOv3 on one pair, `::smoke` the other models.
