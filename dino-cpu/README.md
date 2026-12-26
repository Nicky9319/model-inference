# DINO image matching on CPU

```bash
docker compose up -d --build   # then open http://127.0.0.1:8088
docker compose logs -f         # which model loaded
docker compose down            # stop (downloaded weights are kept)
```

Click a box to select it and paste with Ctrl+V, drag an image onto either box, or use its Upload button.

Three tabs share the uploaded images:

- **Feature matching** (needs A and B): lines join patches that are each other's best match; hover a point to isolate it.
- **Segmentation** (A, B or both): groups similar patches into 2-48 coloured regions, shared between the two images. The regions have no names, and this is not a trained segmentation head.
- **Hybrid** (needs A and B): matches, then removes every match whose two ends fall in different regions. It cannot catch a wrong match inside one region (such as left for right), and it can drop a correct match near a region border.

Pick a **Model**, or tick **Compare models** to run the same input through several, one after another.

## Models

DINOv2 S, B and L (open) and DINOv3 S, B and L (gated). Weights download on first use and are kept. The 86M model is preselected: DINOv3 if available, else DINOv2. Set `MODEL` to a repository name to preselect another.

## Figures in the table

Each model runs in its own process, which stays loaded after its first use.

- **Model time**: forward pass on the uploaded images. **Total time** adds resizing and drawing.
- **CPU time** and **cores busy**: processor time used, out of `THREADS` (default 6).
- **Peak memory**: that model's process, including Python and PyTorch, during the run.
- **Load time**: starting the model; on first use it includes the download.

To enable DINOv3 (gated):

1. Accept the license at https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m
2. Create a read token at https://huggingface.co/settings/tokens
3. Put `HF_TOKEN=...` in `dino-cpu/.env` (git ignores it), then run `docker compose up -d`. Keep the file: the service needs the token on each start.

## API

`GET /models` lists model keys (`v2-s`, `v2-b`, `v2-l`, `v3-s`, `v3-b`, `v3-l`).

`POST /match?model=KEY&size=224|448|672&lines=0|1&all=0|1` with JSON `{"a": <base64 image>, "b": <base64 image>}`. `lines=1` matches only patches holding a line or edge; `all=1` returns the best match for every patch of A, not only mutual pairs.

`POST /segment?model=KEY&size=...&parts=2..48&lines=0|1` with the same body (`b` optional). `lines=1` colours only the drawn lines.

Both endpoints take `crop=0|1` (default 1): cut away the blank canvas around the drawing before resizing, so it fills the model input. Each image is cropped on its own.

`POST /hybrid` takes the parameters of `/match` plus `parts`; each match gets `same: true|false`.

Images may be PNG, JPEG and other raster formats, or SVG (rendered at 1344 px wide, or larger so that a small drawing stays sharp after cropping).

## Limits

- A match is only as precise as one patch.
- Left/right and repeated shapes can be matched wrongly.
- Background removal assumes a plain backdrop, taken from the top-left pixel.

Benchmarking the other sizes: see [BENCHMARK.md](BENCHMARK.md).
