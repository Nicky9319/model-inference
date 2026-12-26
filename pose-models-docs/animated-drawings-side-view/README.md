# Animated Drawings on our characters, and the front-to-side experiment

Written 2026-12-26. How the model was built and trained is in [../animated-drawings.md](../animated-drawings.md); this note covers how it behaves for us and what to try next.

All judgements here are by eye, on one character (Luffy). There are no ground-truth joints, so nothing below is an accuracy score.

## Where it stands

- Good enough on front views to get a skeleton and rough body parts.
- **Weak on side profiles**, which is the open problem.
- Run it: `cd animated-drawings-cpu && docker compose up -d --build`, then http://127.0.0.1:8095 (drag and drop, Ctrl+V or upload).

## What it gives

| Output | Where it comes from |
|---|---|
| Character box and score | Mask R-CNN detector (44.0 M parameters) |
| Skeleton, 16 named joints | Pose model (34.0 M parameters) |
| Character cutout | Classical image processing, not a model |
| Head, torso, arm and leg colours | Our nearest-bone rule in `parts.py`, not a model |

Under the coloured overlay, the page shows each part as a separate image ("Separate parts"), with a download link
for a transparent PNG. With several characters, each gets its own set.

The page shows every character scoring at least the "Minimum score" (default 0.8). The folder command still labels only the best one.

## CPU and memory

Measured on a Core Ultra 9 185H (22 threads), no GPU, ten 1024×1024 outline drawings sent one at a time. The container is limited to 4 CPUs and 6 GB. Other work was running on the machine, so times vary.

| | Animated Drawings | YOLO26x pose, for comparison |
|---|---|---|
| Time per drawing, median (range) | 6.4 s (5.6 to 14.1) | 4.3 s (3.9 to 5.0) |
| CPU time per drawing, median | 11 core-seconds | 24 core-seconds |
| Memory while in use | 1.4 to 1.8 GB | about 0.8 GB |
| Peak memory since start | 3.1 GB | 1.5 GB |
| Image size on disk | 4.5 GB | 2.6 GB |

- The peak for Animated Drawings includes earlier multi-character runs.
- YOLO's time covers two passes on these inputs: it found nothing in the bare outline and retried on a filled silhouette.
- Two or three characters in one picture took about 9 to 14 s.

## Positives

- Trained on drawings, so it finds a character in bare line art without the silhouette trick.
- Runs on CPU in seconds.
- One run gives box, cutout and skeleton.
- MIT licence for code, weights and dataset. Ultralytics YOLO is AGPL-3.0.
- Handles several separate characters (our addition).

## Negatives

- **Side profiles.** Arms collapse or cross the torso, and the coloured parts follow the wrong joints. The paper names figures not facing forward as a cause of failure.
- Every joint is always placed somewhere, even a hidden one.
- Head often takes in the hat, shoulders and upper chest; torso takes in the shorts.
- Left and right were swapped on a back view in an earlier test.
- Anime art is outside its training data.
- The bird in our frame scores 0.75 as a "humanoid" and gets a human skeleton if the threshold is lowered.
- The cutout fails on some flat-colour images.
- The upstream repository is archived.

## Examples: ten angles, both models

Top row Animated Drawings, bottom row YOLO26 pose.

![0 to 144 degrees](angles-0-to-144.png)

![180 to 324 degrees](angles-180-to-324.png)

What the sheets show:

- **0° (nearest to front):** joints from both look reasonable.
- **36°, 72°, 252°:** Animated Drawings' arm joints bunch up or cross the body, and the head colour spreads down over the hat and chest.
- **Back views (108° to 216°):** the hat hanging on the back is coloured as head.
- **YOLO is not a clear fix:** its legs often look plausible, but its arms also bunch up on side views.

## Examples: several characters, and a false positive

Three separate characters, each with its own skeleton:

![Three characters](example-three-characters.png)

At minimum score 0.7 the bird is treated as a character:

![Bird false positive](example-bird-false-positive.png)

## Other models we have run

| Model | What we saw | Details |
|---|---|---|
| YOLO26x pose | Needs the filled-silhouette retry on outlines | [../yolo26-pose.md](../yolo26-pose.md) |
| Bizarre Pose Estimator (anime, on Modal) | Plausible on a clean front view. In one side view the box included the bird and left and right joints nearly coincided. CPU 7.5 s, T4 0.2 s per picture | [../bizarre-pose-estimator.md](../bizarre-pose-estimator.md), `modal-inferences/bizarre-pose/` |
| MediaPipe Pose | Found a person in 6 of 10 shaded renders; none in the one outline tried | [../mediapipe-pose.md](../mediapipe-pose.md), `pose-comparison/report.html` |
| Sketch2Pose (2D plus 3D fit) | Slow on CPU | [../sketch2pose.md](../../modal-inferences/sketch2pose/sketch2pose.md), `modal-inferences/sketch2pose/` |
| DINOv2 (patch matching) | Matches points and groups regions between two images; regions have no names. S/B/L: 0.75 / 1.6 / 5.1 s per pair | `dino-cpu/BENCHMARK.md` |
| YOLOE and YOLO26x detection | Boxes and masks for objects, not body parts | `yolo-detect-cpu/README.md` |

## How the limbs are extracted from a front view

![Five steps from drawing to separate limbs](how-front-view-limbs-are-extracted.png)

1. The detector boxes the character and leaves out the bird.
2. Image processing (not a model) makes a silhouette inside the box.
3. The pose model places the joints.
4. Our rule gives each pixel to the nearest bone.
5. Each arm and leg is saved as its own image.

Bone lengths from this run, in pixels of the 144 x 348 crop (upper, lower): left arm 35, 41; right arm 43, 41;
left leg 65, 85; right leg 63, 86.

### Black-and-white sketches work too

![The same five steps on a black-and-white sketch](black-and-white-example.png)

It is not limited to coloured drawings. On this clean, front-facing sketch it boxed the character, left out the
bird and split the limbs much as on the colour frame, with the same fault: the fists stay with the legs. Rough
sketches were not tested, and side views remain weak.

A second black-and-white example, a different character, run from the browser page (7.6 s). The joints follow
both legs and the outstretched arm. The other arm came out as only a small piece around the hand, and the head
and torso regions are rough.

![A black-and-white character and its separate parts](black-and-white-character-from-browser.png)

A third browser example, black-and-white Luffy with all six parts. The joints sit well on the front view, and the
head (with the hat) and both legs are clear pieces. Both arms are mostly sleeve: the fists are in the leg pieces.

![Black-and-white Luffy and all six parts](black-and-white-luffy-all-parts-from-browser.png)

## Segments from the front view

Each part is saved as its own transparent PNG, with `joints.json`, in [segments/color/](segments/color/) and
[segments/outline/](segments/outline/).

![Segments from the colour front view](segments/color/sheet.png)

These are rough, and need hand correction before they can serve as reference labels:

- **Both fists land in the leg cutouts** on the colour frame.
- The hat is merged into the head. There is no class for hat, jacket or sash.
- The torso takes much of the open jacket and the top of the trousers.
- On the outline drawing the detection box cuts off part of the left hand, and the two legs are split by a straight line.
- Nothing marks hidden or covered areas.

In `labels.png` the numbers 1 to 6 mean head, torso, left arm, left leg, right arm, right leg. Left and right are
the character's own side.

## Experiment to run: use the front view to guide the side view

**Status: idea, not run yet.**

**Idea.** We can get a front view of a character at any time, and that is where the model works best. Use it to record what the character is made of, then use that record when the character turns sideways.

**Step 1. Build a part record from the front view.**

- The initial information about the limbs, taken from this model on the front view: which arms and legs are there, their segments, joints and bone lengths.
- Which other body parts are visible, and where they are.
- Which region is torso.
- Which things are not body parts (hat, bag, open jacket, a bird in the frame).
- Correct the segments by hand once per character, so mistakes are not carried forward.

The segments the model gives today are in [segments/](segments/): [colour front view](segments/color/sheet.png) and [outline front view](segments/outline/sheet.png).

**Step 2. Carry it to the side view.** Try these one at a time, against the current side-view result:

1. **Match appearance:** transfer the front labels to the side view with DINO patch matching (the hybrid tab in `dino-cpu`).
2. **Use what is known:** remove accessory regions before assigning parts, so the hat stops counting as head.
3. **Constrain the skeleton:** check side-view bones against the front-view lengths. For a turning character, heights should stay about the same while widths shrink.
4. **Allow "hidden":** mark a part as not visible instead of forcing a position.
5. **Fine-tune:** if the above is not enough, use corrected labels as training data for the pose model, including side and three-quarter views.

**How to judge it.** Mark the joints by hand on the ten angles above (or export them from the 3D source, if it has them). Measure joint error and left/right swaps before and after. Test a second character before trusting the result.

**Risks.** Side views hide one arm and leg, so there is nothing to match for them. Left and right look alike to patch matching. Loose clothing changes shape as the character turns.
