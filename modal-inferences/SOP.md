# SOP: Running model inference on Modal

Standard procedure for deploying any Hugging Face model on Modal, running batch inference, and collecting results later. Each model gets its own folder built from `template/app.py`.

Verified against Modal client **1.7.1** (`modal run --detach`, `modal volume put/get/ls`, `modal app list/logs/stop`, `@app.cls`, `@modal.enter()`, `@modal.method()`, `.spawn_map()`, `scaledown_window`).

---

## 0. How it works (read once)

| Where | What runs there |
|---|---|
| **Your laptop** | Only the `modal` CLI: it sends the code and commands and prints output. No model runs here. |
| **Modal's cloud** | Everything else: downloading weights, loading the model on a GPU, running inference, writing results. |
| **Modal Volumes** | Persistent storage. `<model>-weights` holds the model files. `<model>-outputs` holds one JSON per job. |

Key consequences:
- Weights go straight from Hugging Face into the cloud Volume. They don't pass through your laptop.
- A GPU container is billed only while it is running. It stops after `scaledown_window` seconds of idle time.
- Jobs started with `--detach` keep running if your laptop sleeps, disconnects, or you close the terminal.
- Results are in the outputs Volume. You download them whenever you want.

---

## 1. One-time setup (per laptop)

1. Make sure you have a Modal account with billing or free credits (Starter plan: $0 base, $30/month free compute).
2. Install the CLI:
   ```bash
   pip install modal
   ```
3. Log in once (opens a browser):
   ```bash
   modal setup
   ```
   If that command isn't recognized in your version, run `modal --help` and look for the login command.
4. Confirm it works:
   ```bash
   modal volume list
   modal app list
   ```

---

## 2. Gated models: store the Hugging Face token (once)

Only needed if the model's Hugging Face page asks you to accept a license or requires login.

1. Create a read token at huggingface.co → Settings → Access Tokens.
2. Store it in Modal as a secret named `hf-token`:
   ```bash
   modal secret create hf-token HF_TOKEN=hf_xxxxxxxx
   ```
3. In the model's `app.py`, set `SECRETS = [modal.Secret.from_name("hf-token")]`.

Never paste tokens into `app.py` or commit them to git.

---

## 3. Create a folder for the new model

```bash
cd /home/paarth/workspace/model-inference/modal-inferences
mkdir <model-name>
cp template/app.py <model-name>/app.py
```

Use a short lowercase name, for example `qwen3-vl-8b` or `ministral-3`. The folder name and `APP_NAME` should match.

---

## 4. Fill in `app.py`

Work through every `TODO` in the file:

| TODO | What to set |
|---|---|
| 1. `APP_NAME` | Unique name, e.g. `qwen3-vl-8b-inference`. Volumes are derived from it. |
| 1. `MODEL_ID` | Hugging Face repo id, e.g. `Qwen/Qwen3-VL-8B-Instruct`. |
| 1. `GPU` | Pick by model size. Start small and move up if it runs out of memory. |
| 1. `PIP_DEPS` | Packages the model's own README or code requires. Pin versions if the model needs them. |
| 1. `SECRETS` | `[]` for public models, or the `hf-token` secret for gated ones. |
| 2. `load()` | Load the model from `LOCAL_MODEL_PATH` onto the GPU. |
| 3. `infer()` | The inference code. Its `payload` is the dict from `jobs.json`. Output is saved as JSON. |

GPU guide (check current prices at modal.com/pricing):

| GPU | Good for |
|---|---|
| `T4` | Small models, testing |
| `L4` | Small to mid models (≈ 7–8B in bf16 with room to spare) |
| `A100` | Mid to large models |
| `H100` | Largest models or fastest throughput |

---

## 5. Download the weights (once per model)

```bash
cd modal-inferences/<model-name>
modal run --detach app.py::download
```

- Runs in Modal's cloud. The progress is in the terminal, and `--detach` keeps it going if the laptop disconnects.
- Only run this once. Later runs read from the Volume.
- Confirm the files are there:
  ```bash
  modal volume ls <APP_NAME>-weights
  ```

**Already have the weights locally** (e.g. your own fine-tune)? Skip `download` and upload from the laptop instead:
```bash
modal volume put <APP_NAME>-weights ./local-model-folder /model
```
Upload speed depends on your connection, so large models take a while.

---

## 6. Smoke test (every new model)

```bash
modal run app.py::smoke
```

Expected: the container starts, the model loads (check logs), and one result path is printed. If it fails, go to the troubleshooting section below. Do not start a large batch until this passes.

---

## 7. Run a batch

1. Create `jobs.json` next to `app.py`. Keep it out of git if it contains private data.
   ```json
   [
     {"id": "item-001", "payload": {"prompt": "Describe the image.", "image_url": "https://..."}},
     {"id": "item-002", "payload": {"prompt": "Summarize this text: ..."}}
   ]
   ```
   - `id` becomes the output filename, so it must be unique and file-safe.
   - `payload` is passed to `infer()` as-is.
2. Start it detached:
   ```bash
   modal run --detach app.py::batch --jobs jobs.json
   ```
3. Close the laptop if you want. The job keeps running.

---

## 8. Monitor and collect results later

```bash
modal app list                       # is it still running?
modal app logs <app-id>              # last 100 log lines
modal app logs -f <app-id>           # follow live
modal volume ls <APP_NAME>-outputs   # which results exist
modal volume get <APP_NAME>-outputs / ./results/<model-name>
```

`modal app list` shows the app id. `modal volume get` on a folder downloads it recursively.

When every job has finished, the detached app ends and its containers scale down after `scaledown_window`. Confirm with `modal app list`.

---

## 9. Stop a run or clean up

```bash
modal app stop <app-id>                       # stop a run and terminate its containers
modal volume rm <APP_NAME>-outputs <path>     # remove results you no longer need
```

Stop a run whenever you see unexpected cost, a loop of failing jobs, or the wrong model. Stopping a run does not delete Volumes, so weights and results survive.

---

## 10. Cost checklist

- [ ] Run `smoke` before any batch.
- [ ] Use the smallest GPU that fits the model.
- [ ] Keep `scaledown_window` short (60s is the template default).
- [ ] Check `modal app list` after every batch. Nothing should still be running unless you expect it.
- [ ] Delete outputs and weights for models you no longer use (`modal volume list`, then `modal volume delete`). Volumes keep storage charges until deleted.

---

## 11. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `401` / `gated` error during `download` | Model needs a license or token. Do step 2 and add `SECRETS`. |
| Out of GPU memory in `load()` | Model too big for the GPU. Move up one size, or load in a smaller dtype. |
| `ModuleNotFoundError` in container | Missing package in `PIP_DEPS`. Add it and re-run. |
| `load()` says files not found | `download` didn't run or didn't `commit()`. Check `modal volume ls <APP_NAME>-weights`. |
| Results missing from outputs Volume | `infer()` didn't call `outputs.commit()`, or the job failed. Check `modal app logs`. |
| Batch running longer than expected | Jobs are slow, or many are failing. Check logs, then stop with `modal app stop` if needed. |
| Laptop closed and job stopped | The run was started without `--detach`. Start again with `--detach`. |

---

## 12. Per-model record

Keep a short note in the model's folder (`README.md`) with:
- Model id, GPU used, and typical time per job
- Packages pinned and why
- Date of last successful batch and the outputs Volume name

---

## 13. Model notes: Sketch2Pose

Repo: https://github.com/kbrodt/sketch2pose. Our CPU version is in `sketch2pose/cpu/`.

**Idea:** a sketch isn't an accurate picture of a body, so fit a 3D human to what the artist most likely meant.

1. **Find the 2D joints:** a network trained on sketches marks the joints in the drawing.
2. **Make a first 3D guess:** another network (SPIN) proposes a starting body.
3. **Adjust the body repeatedly** (the slow part) until the SMPL-X body model satisfies:
   - joints and bones line up with the drawing
   - foreshortening: a limb drawn short is probably angled toward or away from the viewer
   - contacts: parts touching in the drawing touch in 3D
   - a natural, plausibly balanced pose

**Why a GPU:** step 3 runs the networks and body mesh math many times. A GPU should be much faster (not measured), but not more accurate.

**Known limit:** depth is ambiguous in an outline, so the body can face the wrong way. We saw a backwards-facing body in one test; the cause was not traced.

**Before hosting:**
- SMPL-X needs registration and its licence is non-commercial. The upstream repo has no licence file.
- Hosting puts the SMPL-X file in our Modal workspace. Keep it private and out of git.

---

## 14. Model notes: CLIPasso

Repo: https://github.com/yael-vinker/CLIPasso. Turns a photo into an SVG sketch of N strokes.

**Logic:** place N Bézier strokes, render them with diffvg (a differentiable rasterizer), compare the sketch with the photo using CLIP, and use the gradient to move the strokes. Repeat.

**What we want to learn**
1. How does the differentiable rendering behave with many strokes (quality, speed, memory, failures)?
2. How does the loss change as strokes increase (4, 8, 16, 32, 64, 128)? Does it keep falling, level off or rise?

**Earlier attempt on Colab (from a debrief, not rerun by us)**
- CPU mode worked: one camel sketch at 16 strokes, about 16 s per iteration.
- The GPU build of diffvg failed on CUDA 13 (old `FindCUDA` build files).
- Fixes used: `F._pad` -> `F.pad` in `CLIP_/clip/auxilary.py`; disable the TensorFlow ops in diffvg's `CMakeLists.txt`; newer pybind11 (needed for Python 3.13).

**On Modal (built and smoke-tested):** `clipasso/Dockerfile` builds diffvg with CUDA on a CUDA 11.8 image
that includes the compiler; runs use a T4. See `clipasso/README.md`.

**Fair comparison:** same images, seed, iteration count and settings for every stroke count.
Save the whole loss curve. Run long enough for the curves to flatten, since more strokes may converge more slowly.
The 50 iterations planned on Colab may be too few.

**Dataset:** the four sample images in the CLIPasso repo (camel, flamingo, horse, rose). Our own characters can come later.

**Licence:** CC BY-NC-SA 4.0 (non-commercial).

---

## Folder layout

```
modal-inferences/
├── SOP.md              ← this file
├── template/
│   └── app.py          ← copy this for each new model
└── <model-name>/
    ├── app.py          ← filled-in copy for this model
    ├── jobs.json       ← inputs for batches (keep private data out of git)
    └── README.md       ← model notes (section 12)
```

Sources for the Modal behaviour this SOP relies on: [Modal: storing model weights](https://modal.com/docs/guide/model-weights), [Modal: job processing](https://modal.com/docs/guide/job-queue), [Modal: batch processing](https://modal.com/docs/guide/batch-processing), [Modal CLI: volume](https://modal.com/docs/cli/latest/volume), [Modal CLI: app](https://modal.com/docs/cli/latest/app), [Modal pricing](https://modal.com/pricing).
