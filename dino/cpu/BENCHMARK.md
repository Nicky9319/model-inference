# Benchmarking the three sizes

Compare ViT-S (21M) and ViT-L (300M) with the ViT-B (86M) the service uses.

| Size | DINOv3 (gated) | DINOv2 (open) |
|---|---|---|
| S | `facebook/dinov3-vits16-pretrain-lvd1689m` | `facebook/dinov2-small` |
| B | `facebook/dinov3-vitb16-pretrain-lvd1689m` | `facebook/dinov2-base` |
| L | `facebook/dinov3-vitl16-pretrain-lvd1689m` | `facebook/dinov2-large` |

For DINOv3, set `HF_TOKEN` as in the README and accept the license on each model page.

## Run

From `dino/cpu/`. Close other heavy programs first, and do not use the web page during a run.

```bash
docker compose up -d --build

SKETCHES="../../Experiment/sample characters sketches/luffy_standing_10"
docker compose cp "$SKETCHES/az0_f0001.png" dino:/tmp/a.png
docker compose cp "$SKETCHES/az36_f0001.png" dino:/tmp/b.png

for model in dinov3-vits16 dinov3-vitb16 dinov3-vitl16; do
  docker compose exec -T dino python benchmark.py facebook/$model-pretrain-lvd1689m /tmp/a.png /tmp/b.png --out /tmp/results
done
# DINOv2 instead: for model in dinov2-small dinov2-base dinov2-large, with facebook/$model

docker compose cp dino:/tmp/results ./results
```

Add `--size 224` or `--size 672` to change resolution, and `--runs 10` for steadier timing. Copy results out before `docker compose down`, which discards `/tmp`.

Each run writes `results/<model>-<size>.json` and a `.png` with the 40 strongest matches. The web page also has a **Compare models** option. Models already used there stay loaded, so `docker compose restart` first to free memory.

## Results

Median seconds for one image pair. The match count is not an accuracy score: judge quality from the `.png`.

| Model | Size | Seconds per pair | Peak memory (GB) | Mutual matches |
|---|---|---|---|---|
| dinov2-small | 448 | 0.75 | 0.52 | 79 |
| dinov2-base | 448 | 1.63 | 0.80 | 90 |
| dinov2-large | 448 | 5.08 | 1.66 | 93 |

Measured 2026-12-26 on a Core Ultra 9 185H, 6 threads, line renders `az0` and `az36`. Times vary between runs with other load on the machine (dinov2-base has measured 1.0-2.1 s). Inputs are cropped to the drawing. DINOv3 has not been run: it needs a token.
