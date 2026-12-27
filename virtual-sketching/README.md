# Virtual sketching (CPU)

Test page for [MarkMoHR/virtual_sketching](https://github.com/MarkMoHR/virtual_sketching)
(SIGGRAPH 2021, Apache-2.0): a picture goes in, pen strokes come out.

```
docker compose up -d --build     # then open http://127.0.0.1:8093
docker compose down
```

Tasks: line art to vector, rough sketch clean-up, face photo to line drawing. Pictures go in by
drag and drop, paste or click. Results download as PNG, SVG or NPZ.

## Files

- `engine.py`: loads the three models and calls the authors' own sampling loops, unchanged.
- `server.py`, `page.html`: the page.
- `Dockerfile`: Python 3.6 and TensorFlow 1.15 (the code needs TF1), the upstream code at commit
  `41d0fd9`, and the three weights from the authors' Google Drive with checksums.

## What the page shows

- Intermediate results every 20 strokes, live and afterwards with the slider.
- A difference graph (line art and rough sketch only): mean pixel difference between the drawing so
  far and the picture, after stretching the picture's contrast. It is our own measure, not a training
  loss, and lower does not always mean a better drawing. Faces have no graph.
- "Coloured by order": dark blue strokes came first, red last.
- Pasting while a drawing is running stops it and draws the new picture.

## Speed on this laptop (2026-12-27, CPU)

| Picture | Time | Predicted strokes |
|---|---|---|
| Rough sketch, 384 px | 5 to 8 s | 225 to 280 |
| Line art, 384 px | 10 s | 500 |
| Line art, 1024 px | 28 to 32 s | about 900 |
| Face, 256 px | 3 s | 100 |

The container is limited to 4 cores and 4 GB. It kept about 2 cores busy and used under 1 GB,
so no GPU is set up. Time grows with the number of strokes: each one is a separate model call.
Whether a GPU would be faster has not been measured.

## Things to know

- Line art mode turns pixels at or above the paper cut-off (240) into white, because the model
  treats any non-white pixel as ink. This step is ours, not upstream's. Set 255 to switch it off.
- The face model draws the face only (no hair), and can miss an eye or a brow. Try "Draw again".
- Results differ run to run: pen start points are random.
- SVG line widths differ from the PNG (noted by the authors).
