# Depth lab: Depth Anything next to the DINO depth heads

```bash
docker compose up -d --build   # then open http://127.0.0.1:8089
docker compose down            # stop (downloaded weights are kept)
```

One page and one container. **Run on: CPU / GPU** at the top switches every model; each model also has its own switch. Large models start on the GPU.

- CPU runs happen in the container.
- GPU runs go to Modal and cost money. The container reads your login from `~/.modal.toml` (mounted read-only) and uses the `paarth-rabbitlabs` environment (`MODAL_ENVIRONMENT` to change). Without that file, remove its line in `docker-compose.yml`; the page is then CPU only.

Drag images anywhere on the page, paste with Ctrl+V, or click the box. Up to 6 images; every ticked model runs on all of them.

## Files

Everything for depth is in this folder, CPU and GPU.

- `page.html`, `server.py`: the page and its service. `engine.py`, `models.py`: the models, used on both.
- `gpu.py`, `app.py`: GPU runs on Modal.
- `matcher.py`, `depth.py`, `meta.py` come from `../dino/core`, which the DINO lab also uses.
- `results/`: maps from the smoke test (not in git).

## Modal

- GPUs: T4 (Depth Anything V1/V2, DINOv2), L4 (DA3), L40S (DINOv3 7B). Containers stop after 60 idle seconds.
- Weights: `depth-anything-weights` Volume, downloaded on first use. DINOv3 is read from `dinov3-weights` (see `../dino/gpu`).
- DA3 is not in `transformers`: it is installed from its repository at a pinned commit, with `xformers==0.0.33.post2` to match torch 2.9.1.
- Smoke test, every model: `MODAL_ENVIRONMENT=paarth-rabbitlabs modal run app.py::smoke --a A.png --b B.png`. Last run 2026-12-27, all 18 models.

## The family

| Family | Sizes | Output | Licence | Where here |
|---|---|---|---|---|
| Depth Anything V2 | S 25M, B 97M, L 335M (Giant not released) | relative | S Apache-2.0; B, L CC-BY-NC-4.0 | CPU, GPU |
| V2 metric, indoor and outdoor | S, B, L | metres | check before commercial use (mostly not stated) | CPU, GPU |
| Depth Anything V1 | S, B, L | relative | see the model pages | CPU, GPU |
| Depth Anything 3 | Small, Mono Large, Giant 1.1 (others not added) | relative | Small, Mono Apache-2.0; Giant non-commercial | GPU |
| DINOv2 + DPT (NYU) | S, B | metres | Apache-2.0 | CPU, GPU |
| DINOv3 7B + depth head | 7B | not metres | DINOv3 License | GPU (L40S) |

`V2-Small-hf` is the V2 Small relative model in `transformers` format.

Published zero-shot error on NYU-D (AbsRel, lower is better; [V2 paper](https://arxiv.org/html/2406.09414v2), Table 2): V2 S 0.053, B 0.049, L 0.045; V1 S 0.053, B 0.046, L 0.043. These are photos, not drawings. The DINOv2 NYU heads are not in that table.

## Measured

GPU, 2026-12-27: model time for a pair of images at 518, warm. Peak GPU memory.

| Model | Seconds | Memory (MB) |
|---|---|---|
| V2 S / B / L | 0.14 / 0.31 / 0.75 | 248 / 641 / 1824 |
| V1 S / B / L | 0.15 / 0.33 / 0.75 | 249 / 641 / 1824 |
| DA3 Small / Mono Large / Giant (L4) | 0.17 / 0.15 / 0.44 | 365 / 2280 / 7419 |
| DINOv2 S / B + DPT | 0.30 / 0.42 | 651 / 977 |
| DINOv3 7B (L40S) | 1.09 | 28639 |

T4 unless noted.

CPU (Core Ultra 9 185H, 6 threads): V2 metric indoor S took 0.68 s for a pair at 518, 0.76 GB. From the [DINO lab](../dino/README.md), at 448: V2 S 1.4 s, B 3.7 s, L 11.5 s; DINOv2 S 3.3 s, B 6.2 s. The Large models run on CPU but are slow, so the page selects GPU for them when it can. DA3 was not tried on CPU.

## On our line drawings

One visual check on `luffy_standing_10` (`az0`, `az72`). There is no true depth to score against.

- V2 S, B and L look much alike. Small is enough to start with.
- DINOv3 7B is smooth and plausible, at about 29 GB of GPU memory.
- The DINOv2 NYU heads are patchy, S more than B.
- DA3 Giant copies the drawn strokes into the depth. DA3 Mono is sharp but leaves holes. Cause not investigated.
- Metres are meaningless on drawings: for the same pictures the indoor, outdoor and DINOv2 models disagree several-fold.

## Settings

The service runs one model process at a time (`MAX_LOADED`), on 6 cores and at most 6 GB (`docker-compose.yml`).
