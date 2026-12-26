# MediaPipe Pose on CPU (sketch and photo upload UI)

Runs MediaPipe Pose Landmarker (heavy model, 33 landmarks) on the CPU in Docker, with a page where you upload a drawing, sketch or photo. The page returns the landmarks, a skeleton drawn over the picture, the silhouette and a few distances.

This is the CPU baseline from the sketch-pose options. It is a human pose model, so it finds a skeleton on a character, not a full outline or design understanding. Rough or stylised drawings may need a lower confidence setting.

## Run

```bash
cd mediapipe-pose-cpu
docker compose up -d --build
```

Then open **http://127.0.0.1:8085** and upload an image.

- Health check: `curl http://127.0.0.1:8085/healthz`
- Upload API: `POST /analyze` with the raw image file as the request body and its image type in `Content-Type` (see `server.py` for the query options)
- Logs: `docker compose logs -f`
- Stop: `docker compose down`

The first build downloads the pose model (about 30 MB) and checks it against a pinned sha256. Nothing is downloaded at run time.

## Configuration

| Setting | Default | Notes |
|---|---|---|
| Host port | `8085` | Change with `POSE_PORT=8090 docker compose up -d`. Bound to `127.0.0.1` only. |
| Upload limit | 20 MB | `MAX_UPLOAD` in `server.py` |
| Confidence | 0.3 | Lower finds more poses in drawings; MediaPipe's own default is 0.5 |

## Files

- `server.py`, `page.html`: the upload server and page (copied from the doodle character-skeleton test page; this folder is the standalone copy)
- `requirements.txt`: pinned `mediapipe==0.10.35` and `pillow==13.0.0`
- `Dockerfile`: `python:3.12-slim` (digest-pinned), model download with sha256 check

## Notes

- Testing only, not a product. The page has no sign-in, so it stays on localhost.
- The copy here does not track the doodle worktree. If the doodle `server.py` changes, copy it again.
- Pose model: MediaPipe Pose Landmarker heavy (`pose_landmarker_heavy.task`), from the official MediaPipe model storage.
