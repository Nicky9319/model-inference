# Sketch2Pose on CPU (upload page)

Runs [kbrodt/sketch2pose](https://github.com/kbrodt/sketch2pose) (Brodt & Bessmeltsev, ACM TOG 2022) on the CPU in Docker. Upload one character sketch at http://127.0.0.1:8086 and get the upstream result images and files back.

This is the sketch-specific model we chose. Sketch2PoseNet is not used: its code and weights are not released yet, so it cannot be run.

## Before the first build: the SMPL-X model (you must do this)

The upstream code needs the SMPL-X body model. It is not downloaded by the build:

1. Register at https://smpl-x.is.tue.mpg.de and download `models_smplx_v1_1.zip`.
2. Put it in `assets/`: `modal-inferences/sketch2pose/cpu/assets/models_smplx_v1_1.zip`.
3. The licence is non-commercial. Do not push the built image anywhere.

Without the file, the build stops with a message asking for it.

## Run

```bash
cd modal-inferences/sketch2pose/cpu
docker compose up -d --build
docker compose logs -f
```

Then open http://127.0.0.1:8086.

The first build downloads about 1.7 GB of public assets (the Sketch2Pose weights and test images, SPIN constants, SMPLify-XMC essentials) and installs CPU PyTorch plus the pinned git dependencies. It can take a long time.

## What the build does

- Clones the upstream code at a pinned commit (`c027b652…`). The repo has no licence file, so it is not copied into this folder.
- Runs upstream `scripts/download.sh`, which fetches the public assets, then unzips the SMPL-X model.
- Creates the upstream venv with CPU torch, installs `requirements.txt`, and applies the three upstream patches.
- Runs `src/pose.py` with `--device cpu` and upstream's main configuration (`--use-contacts --use-natural --use-cos --use-angle-transf`).

## Endpoints

- `POST /analyze`: the raw image in the body, with its `Content-Type`. Returns JSON with `run_id`, `elapsed_s`, `files`, and `log_tail`. Errors return 422 with the log tail.
- `GET /files/<run-id>/output/<path>`: one output file.
- `GET /healthz`: `{"ok": true}`.

## Notes

- One run at a time. A run can take minutes on a CPU; the upstream optimisation is slow without a GPU.
- Each run's input and output are kept in the `sketch2pose_work` volume.
- Testing only. The page has no sign-in and listens on localhost only.
- Used together with `../../../pose-comparison/` to compare against MediaPipe.
