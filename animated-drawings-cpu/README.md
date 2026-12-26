# AnimatedDrawings on CPU: body part labels

Uses Meta's [AnimatedDrawings](https://github.com/facebookresearch/AnimatedDrawings) models (MIT, archived)
to find a drawn character and its joints, then `parts.py` labels head, torso, arms and legs.

## Run

After `up`, open http://127.0.0.1:8095 and drag in, paste (Ctrl+V) or upload one drawing. For a whole folder, use `parts.py`.

    docker compose up -d --build     # wait about 30 s for the models to load
    docker compose exec --user $(id -u):$(id -g) animated-drawings python parts.py /data/inputs /data/results
    docker compose down

Put PNGs or SVGs in `inputs/`. An SVG is rendered at 1000 px on white; its cutout uses a 384 px render,
which closes small gaps between strokes. Each gets a folder in `results/` with `parts.png` (colored overlay),
`joint_overlay.png`, `mask.png` and `labels.png` (0 = background, 1-6 = head, torso, left arm,
left leg, right arm, right leg). Limited to 4 CPUs and 6 GB in `docker-compose.yml`.

## Models

| Model | Parameters |
|---|---|
| Character detector | 44.0 M |
| Pose estimator | 34.0 M |

The page shows every character that scores at least the "Minimum score" (default 0.8), each with its own
skeleton and parts, plus one combined picture. Each part is also shown on its own, as a transparent PNG you can download. The folder command still labels only the best one per image.

## First test (2026-12-25, six Luffy images)

- About 3-4 s per image, about 1.4 GB memory when idle after the run.
- Joints looked reasonable on front and back views, worse on the side view (az72).
- Part regions are rough: they come from simple nearest-bone rules in `parts.py`, not from a model.
- Head swallows the hat and upper chest on angled views.
- The mask (upstream's thresholding) failed badly on the flat-colored image and missed part of a leg on az72.
