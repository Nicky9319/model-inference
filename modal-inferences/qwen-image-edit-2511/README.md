# Qwen-Image-Edit-2511 on Modal

Input: frame A, frame B, a rough frame and a prompt. Output: one PNG.

**Status (2026-12-26):** runs on the GPU. Output quality on line-art in-betweens is **not usable yet**: of three
test sets (synthetic roughs made from the true frame), one came close but with an extra leg, two had extra or
merged limbs. A prompt that does not demand black line art on white gave coloured paintings.

| | |
|---|---|
| Model | `Qwen/Qwen-Image-Edit-2511` at `6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9` (Apache 2.0) |
| Pipeline | diffusers `QwenImageEditPlusPipeline` |
| GPU | A100 80GB, at most one container, stops after 60 s idle |
| Modal | profile `omkulkar`, environment `paarth-rabbitlabs` |
| Weights | `qwen-image-edit-2511-weights:/model` (35 files, 57.7 GB) |
| Outputs | `qwen-image-edit-2511-outputs:/<id>.png` |
| Time per job | about 230 s at 40 steps; model load 26-40 s |
| Peak GPU memory | 65.1 GB (reserved) |

## Run

```bash
cd modal-inferences/qwen-image-edit-2511
export MODAL_ENVIRONMENT=paarth-rabbitlabs

# smoke test with synthetic drawings (starts a GPU)
modal run app.py::smoke

# smoke test with your own frames
modal run app.py::smoke --frame-a a.png --frame-b b.png --rough r.png

# many jobs: copy jobs.example.json to jobs.json and edit it
modal run --detach app.py::batch --jobs jobs.json

# results
modal volume get qwen-image-edit-2511-outputs / ./results
```

`download` is already done. Re-run it only if the weights volume is deleted.

## Test page

```bash
cd modal-inferences/qwen-image-edit-2511
MODAL_ENVIRONMENT=paarth-rabbitlabs python ui.py      # then open http://127.0.0.1:8092
```

Upload frame A, frame B and the rough (SVG and other formats become PNG in the browser), set prompt, seed and
steps. Each run shows its time and peak GPU memory, and is kept in `results/history/` (gitignored). Sample sets
in `results/testsets/<name>/` appear in a drop-down. The page starts an ephemeral app; nothing is deployed, and
Ctrl+C stops it. Clicking Run uses a paid GPU.

The page also streams the container logs live (`modal app logs -f`), and has a Report tab built from
`results/history/`, with hand-written verdicts from `results/verdicts.json`.

## Settings

From the model card: 40 steps, `true_cfg_scale` 4.0, `guidance_scale` 1.0, negative prompt `" "`, seed 0.
A job can override `seed` and `steps`.

- Images are sent in the order frame A, frame B, rough: "Picture 1", "Picture 2", "Picture 3" in the prompt.
- The output is about 1 megapixel with the rough frame's aspect ratio, not necessarily its exact pixel size.
- Transparent inputs are flattened onto white.

## Pinned packages

The model card says to install diffusers from git; this uses the release `0.37.1` instead. It needs
`0.37.0` or later: the model sets `zero_cond_t`, which older versions lack. The other versions are pinned
in `app.py` so the image stays reproducible.

`diffusers` prints a warning that `guidance_scale` is ignored (the model is not guidance-distilled).
It does so in every run.
