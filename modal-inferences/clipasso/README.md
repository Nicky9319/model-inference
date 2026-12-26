# CLIPasso on Modal

**Status: built and smoke-tested on a T4; the upload page works end to end. The 24-run sweep is done (results below).**

## Question

How does differentiable rendering (diffvg) behave with more strokes, and how does the loss change
at 4, 8, 16, 32, 64 and 128 strokes? Does it keep falling, level off or rise?

## Dataset

We use the four sample images shipped in the CLIPasso repo: `camel.png`, `flamingo.png`, `horse.png`, `rose.jpeg`.
Nothing to prepare.

- `rose.jpeg` has a plain white background, so masking stays off.
- These show how loss changes with stroke count, not how CLIPasso handles our own characters or cartoons.
  Add a few of those later if that matters.

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | CUDA 11.8 image, GPU build of diffvg, pinned CLIPasso |
| `app.py` | download, smoke test and sweep |
| `plot.py` | loss vs strokes, loss curves, sketch grid, results table |
| `ui.py`, `page.html` | local upload page, with a Report tab for the sweep |
| `fetch_report.py` | downloads the sweep for the Report tab (`results/sweep/`) |

## Upload page (test your own pictures)

From this folder:

```bash
MODAL_ENVIRONMENT=paarth-rabbitlabs /home/paarth/workspace/rabbit-labs/.venv/bin/python ui.py
```

Open http://127.0.0.1:8090. Upload a PNG, JPG, WEBP or SVG (converted to a 512 x 512 PNG on white), pick stroke
counts and iterations, and run. Each stroke count is one paid T4 run. Ctrl+C stops the page and any run still going.

## Command line

Use the Modal venv and set `MODAL_ENVIRONMENT=paarth-rabbitlabs`. Run from this folder.

```bash
modal run app.py::download
modal run app.py::smoke
modal run app.py::smoke --num-iter 2001      # time one full run before the sweep
modal run --detach app.py::sweep             # auto stop: N=100, at most 2001 iterations
modal volume get clipasso-outputs / ./results   # includes uploads made through the page
python plot.py results
```

The 24-run cost is roughly 24 x the time of one full run x the T4 price. More strokes may take longer.
Smoke tests stay in the outputs Volume; `plot.py` uses only the longest run length it finds.

## Reading the results

- Same seed, iterations and settings for every stroke count. It is one seed, so treat small gaps as noise.
- The plotted loss is upstream's eval loss: CLIP feature distance with no augmentations.
- `iterations_run` shows where upstream stopped early.
- Object masking is not available: the U2Net step is removed (its only official download hit a Google Drive
  quota, and nothing reads its mask when masking is off). Use pictures with a plain background.
  Because U2Net is no longer built first, random augmentations differ from an upstream run with the same seed.
- `peak_gpu_mib` is sampled every 2 seconds.

## Sweep results (2026-12-26)

T4, 4 sample images, auto stop with N=100 and at most 2001 iterations, seed 0, one run each.

- Loss falls steadily from 4 to 32 strokes on all four images.
- Beyond that it depends on the image: flamingo levels off at 64, horse is still improving slightly at 128,
  camel is flat from 32, rose is flat from 8 and gets worse at 128.
- At 64 and 128 strokes the sketches fill in as solid black areas and look less like line drawings.
- No run reached the 2001 limit.

| image | strokes | min loss | iterations | seconds | seconds / iteration | peak GPU MiB |
|---|---|---|---|---|---|---|
| camel.png | 4 | 0.3247 | 581 | 114 | 0.195 | 2849 |
| camel.png | 8 | 0.2748 | 381 | 103 | 0.269 | 2837 |
| camel.png | 16 | 0.2155 | 811 | 172 | 0.212 | 2849 |
| camel.png | 32 | 0.1975 | 711 | 130 | 0.183 | 2849 |
| camel.png | 64 | 0.2054 | 431 | 107 | 0.247 | 2853 |
| camel.png | 128 | 0.1985 | 421 | 130 | 0.308 | 2849 |
| flamingo.png | 4 | 0.2595 | 351 | 80 | 0.227 | 2849 |
| flamingo.png | 8 | 0.2251 | 481 | 87 | 0.181 | 2849 |
| flamingo.png | 16 | 0.2199 | 521 | 109 | 0.209 | 2837 |
| flamingo.png | 32 | 0.1666 | 361 | 92 | 0.256 | 2839 |
| flamingo.png | 64 | 0.1494 | 481 | 116 | 0.242 | 2849 |
| flamingo.png | 128 | 0.1519 | 341 | 120 | 0.351 | 2849 |
| horse.png | 4 | 0.3438 | 981 | 164 | 0.167 | 2863 |
| horse.png | 8 | 0.3000 | 981 | 153 | 0.156 | 2859 |
| horse.png | 16 | 0.2715 | 661 | 133 | 0.201 | 2849 |
| horse.png | 32 | 0.2439 | 421 | 95 | 0.226 | 2845 |
| horse.png | 64 | 0.2190 | 361 | 83 | 0.230 | 2845 |
| horse.png | 128 | 0.2123 | 321 | 103 | 0.320 | 2849 |
| rose.jpeg | 4 | 0.1864 | 631 | 106 | 0.168 | 2849 |
| rose.jpeg | 8 | 0.1547 | 391 | 84 | 0.214 | 2857 |
| rose.jpeg | 16 | 0.1500 | 431 | 96 | 0.223 | 2849 |
| rose.jpeg | 32 | 0.1475 | 361 | 90 | 0.250 | 2857 |
| rose.jpeg | 64 | 0.1479 | 281 | 82 | 0.290 | 2829 |
| rose.jpeg | 128 | 0.1560 | 141 | 63 | 0.450 | 2851 |

Runs: 24. Total GPU run time: 43.5 minutes.

Graphs and sketches: `results/sweep/` (not in git).

## Licence

CLIPasso is CC BY-NC-SA 4.0: non-commercial.
