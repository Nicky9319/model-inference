# Sketch2Pose: 3D character pose from a single bitmap sketch

Where this document says **paper**, it means the TOG article. **Code** means the upstream repository at commit `c027b65` (the only commit series published, May 2022). **Inference** means our own reading or arithmetic, not an author statement. Where paper and code disagree, the code is what runs.

## 1. Summary

| | |
|---|---|
| Task | One raster drawing of one character in, a posed 3D human body out |
| Input | A single bitmap sketch. No 2D labels, camera or bounding box |
| Output | SMPL-X pose (axis-angle), camera (scale, 2D translation), mesh. The upstream script writes `.pkl`, `.ply`, rendered `.png` and interactive `.html` per stage |
| Not estimated | Body shape (reset to the default), hand poses, head turn, multiple characters |
| Authors | Kirill Brodt, Mikhail Bessmeltsev (Université de Montréal) |
| Venue | ACM Transactions on Graphics 41(4), Article 85, July 2022 (SIGGRAPH 2022). DOI [10.1145/3528223.3530106](https://doi.org/10.1145/3528223.3530106) |
| Type | Hybrid: two 2D CNNs and a regression network, followed by per-image optimisation |

Links:

- Project page: http://www-labs.iro.umontreal.ca/~bmpix/sketch2pose/
- Paper: http://www-labs.iro.umontreal.ca/~bmpix/sketch2pose/sketch2pose.pdf
- Code: https://github.com/kbrodt/sketch2pose
- Weights: http://www-labs.iro.umontreal.ca/~bmpix/sketch2pose/models.zip
- Dataset: http://www-labs.iro.umontreal.ca/~bmpix/sketch2pose/gesture_drawings.zip
- Hugging Face demo space: https://huggingface.co/spaces/SIGGRAPH2022/sketch2pose

### Licence

- The GitHub repository contains **no licence file**.
- The project page links an [MIT licence](http://www-labs.iro.umontreal.ca/~bmpix/sketch2pose/LICENSE) (copyright 2022 Kirill Brodt). It does not say whether this covers the code, the weights or both.
- The system cannot run without **SMPL-X**, which requires registration and is licensed for [non-commercial research, education and artistic projects](https://smpl-x.is.tue.mpg.de/modellicense.html). Commercial licences are sold separately.
- It also uses the `selfcontact` library, SMPLify-XMC "essentials" files and SPIN constants, each with its own terms (not reviewed here).

## 2. Pipeline and architecture

```mermaid
flowchart TD
  S[Sketch] --> K["2D keypoints: HRNet-W48<br/>18 heatmaps"]
  S --> C["Self-contact: HRNet-W32<br/>1 heatmap"]
  S --> H["SPIN / HMR: ResNet-50<br/>initial SMPL-X guess (stage 'spin')"]
  K --> E["Stage 'eft': 150 Adam steps on HMR weights<br/>2D reprojection"]
  H --> E
  E --> F["Foreshortening targets<br/>cubic remapping of bone-screen angles"]
  C --> M["Contact regions to mesh vertices"]
  E --> M
  K --> D["Stage 'dc': 60 Adam steps on HMR weights<br/>sketch losses"]
  F --> D
  M --> D
  D --> U["Stage 'us': 60 Adam steps on pose and camera<br/>default body shape"]
  U --> O[SMPL-X pose and mesh]
```

### 2.1 2D joint network

| Property | Value |
|---|---|
| Architecture | HRNet-W48 heatmap network. The paper cites Sun et al. 2019 and related work; the file name is `hrn_w48_384x288.onnx` |
| Format | ONNX (254 MB), run with OpenCV's DNN module |
| Input | 288 x 384 (width x height). Aspect ratio preserved, padded, with a 1.25 scale margin around the whole image |
| Output | 18 heatmaps of 72 x 96 (width x height) |
| Parameters | 63.56 M float initialiser elements (counted from the ONNX file) |
| Decoding | Per-channel argmax, a ±0.25 px sub-pixel shift towards the higher neighbour, affine transform back to image pixels. No flip test |

The 18 joints: head, neck, right and left shoulder, "arm" (elbow) and hand, spine, hips, right and left upper leg, leg (knee) and foot, left toe, right toe. They form a 17-bone skeleton.

The per-joint confidence is computed and then **discarded** by `pose.py`, so all 18 joints are used, including uncertain ones.

### 2.2 Self-contact network

| Property | Value |
|---|---|
| Architecture | Paper: "the same architecture" as the joint network. The released file is a **W32** variant at a lower resolution (`contact_hrn_w32_256x192.onnx`, 114 MB) |
| Input | 192 x 256 (width x height) |
| Output | One heatmap of 48 x 64 (width x height) |
| Parameters | 28.51 M float initialiser elements |

Post-processing:

1. The heatmap is **min-max normalised per image**, then thresholded at 0.5 (code). The paper mentions only the 0.5 threshold.
2. Connected components become contact regions. Each is replaced by its convex hull.
3. Each hull is buffered by 12 px (in the 224 px frame) and intersected with the 2D skeleton bones.
4. A precomputed bone-to-vertex parametrisation (`bone_to_param2.npy`) transfers the intersected bone segments to SMPL-X mesh vertices.
5. If no region at all is found, contact vertices come from the current mesh's own self-contacts.

*Inference:* because of step 1, the maximum of every heatmap becomes 1.0, so at least one region passes the threshold even when the drawing shows no self-contact.

### 2.3 Initial 3D regressor (SPIN / HMR)

| Property | Value |
|---|---|
| Backbone | ResNet-50 (layers 3-4-6-3), average pooled to 2048 features |
| Head | Iterative regressor: two 1024-unit layers with dropout, 3 refinement iterations starting from the SMPL mean parameters |
| Input | 224 x 224, ImageNet mean/std. The character is assumed centred; the crop is the longer image side (no person detector) |
| Output | 24 joint rotations in 6D representation (converted to matrices), 10 shape coefficients, 3 camera values |
| Parameters | 26.98 M learnable (counted from the checkpoint) |
| Checkpoint | `spin_model_smplx_eft_18.pt` (324 MB, includes optimiser state) |
| Body model | SMPL-X. The paper's text says "SMPL" in several places; the code loads SMPL-X |

The focal length is fixed at 5000, the SPIN convention, which approximates orthographic projection.

### 2.4 Optimisation: the three stages

For each image the HMR weights are reloaded from the checkpoint, put in training mode with **BatchNorm and dropout frozen**, and optimised for that one drawing. This is Exemplar Fine-Tuning (EFT, Joo et al. 2021): the network is used as a parametrisation of the pose, which acts as an implicit naturalness prior.

| Stage (output prefix) | Variables | Steps | Optimiser | Purpose |
|---|---|---|---|---|
| `spin` | none | 0 | none | Raw network guess |
| `eft` | HMR weights | 150 | Adam, lr 1e-6 | Rough alignment by 2D joint positions |
| `dc` | HMR weights (same optimiser) | 60 | Adam, lr 1e-6 | Sketch-aware losses |
| `us` | Pose vector and camera directly | 60 | Adam, lr 1e-3 | Refit on the default body shape |

The `us` stage is the final result. It is not described in the paper, which only says shape is set to the SMPL default after optimisation. After `us`, the wrist rotations are zeroed, as is the y rotation of neck and head.

**Important:** `dc` and `us` run 60 steps only when `--use-contacts` or `--use-msc` is given. Otherwise the step count is **0** (`n_steps=60 if use_contacts or use_msc else 0`).

### 2.5 Energy terms

The paper's objective (Eq. 4), minimised over network weights θ:

```
L = L_parallel + λ_f·L_f + L_contacts + L_reg        λ_f = 10
L_contacts = λ_cont3D·L_cont3D + λ_cont2D·L_cont2D   λ_cont3D = 0.06, λ_cont2D = 1e-3
```

**Rough alignment (`eft`)**

```
L = MSE_2D (neck and both upper legs excluded) + 1e-3·mean(β²) + exp(-10·s)²
```

β is body shape and s the camera scale; the last term stops the scale collapsing towards zero.

**Parallelism (bone tangents).** For each bone, the squared dot product of the projected 3D bone direction with the normal of the drawn 2D bone. It constrains direction, not length or joint position. Four short bones (neck to shoulders, hips to upper legs) are skipped, leaving 13 of 17.

**Foreshortening.** Paper: `L_f = Σ (‖b2D‖ − L̂·f)²`, with L̂ a bone length fixed after rough alignment and f the target foreshortening. Code: `(l_2D / l_3D − cos α_target)²`, where l_3D is recomputed from the current mesh each step.

The target α comes from a one-time statistical correction:

1. After `eft`, measure the angle ψ between each bone and the screen.
2. Subtract the smallest angle, separately for upper-body and lower-body bones, to discount atypical character proportions.
3. Map it through a cubic `f(ψ) = aψ³ + bψ² + cψ`. The cubic was fitted by matching, with Earth Mover's Distance, the angle distribution of rough fits on the drawing dataset to the distribution in motion capture data (AMASS), under the constraint 0 ≤ f(ψ) ≤ ψ.
4. The target is cos f(ψ').

Paper coefficients: a = 0.312, b = −0.448, c = 0.503. Code: a = 1.212, b = −1.106, c = 0.788, applied to ψ/(π/2) and multiplied back by π/2. *Inference:* the two sets agree (to within rounding) if the paper's polynomial takes radians and returns a fraction of 90°. With the code's form, 30° maps to about 17°, 45° to 24°, 60° to 35° and 90° to 81°.

**2D contact.** For every pair of contact points in a region, preserve their drawn 2D offset in the projection of the 3D skeleton. Paper: the points are heatmap local maxima on each bone. Code: the midpoint of each intersected bone segment.

**3D contact.** From Müller et al. 2021 (paper Appendix A): `L_D + L_C + L_P + L_A`, which pull the predicted contact vertices together, attract near-touching surfaces, push penetrating vertices out and align the normals of touching pairs. Penetration is detected with generalised winding numbers. Two vertices count as in contact if closer than 2 cm while more than 30 cm apart geodesically. In code this is the `selfcontact` loss (inside weight 0.5, contact weight 0.5, outside weight 0) plus a term that pulls each predicted contact vertex to its nearest geodesically distant partner in the set, through a tanh.

**Regularity.** Paper: keep nearly parallel 2D bones parallel in 3D, and keep feet that are nearly parallel to the floor on the floor, with a 17° threshold. Code uses **21°** (chains) and **25°** (feet).

**Naturalness.** No explicit pose prior term. It comes implicitly from optimising the pretrained network's weights.

**Weights as they appear in the code (`dc` and `us`)**

| Term | Effective multiplier |
|---|---|
| Foreshortening | 300 × 10 × 1000 |
| Parallelism | 300 × 10 × 100 (ratio to foreshortening matches λ_f = 10) |
| Straight chains stay straight in 3D | 300 × 1000 |
| Ground-parallel bones | 300 × 1000 |
| 2D contact | 300 × 1 |
| Foot flat / silhouette on ground | 1000 |
| `selfcontact` inside and contact | 1000 |
| `selfcontact` face angle | 0.1 |
| Predicted-contact attraction | 17 500 per region |
| Shape and camera regularisers (`dc` only) | as in `eft` |
| Stay close to the `dc` pose and camera (`us` only) | 1 |

## 3. Training

Training code is **not** in the repository.

### 3.1 2D joint and contact networks

| Item | Published information |
|---|---|
| Data | The authors' sketch dataset (section 4) |
| Architecture | HRNet, as above |
| Loss, target heatmaps, optimiser, learning-rate schedule, batch size, epochs | **Not published** |
| Augmentation | **Not published** |
| Pretraining / fine-tuning from COCO | **Not published** for the released weights |
| Training hardware and time | **Not published** |

In [repository issue #1](https://github.com/kbrodt/sketch2pose/issues/1) an author explains that the training parts use different frameworks, and suggests reproducing the 2D network with [deep-high-resolution-net](https://github.com/leoxiaobin/deep-high-resolution-net.pytorch/) or MMPose, changing only the dataset format.

### 3.2 SMPL-X regressor

- Paper, section 4.2: the regression network is trained on poses produced by SMPLify-X (Pavlakos et al. 2019), which uses a pose prior.
- Paper, section 7, for the baselines: SPIN is trained on SMPLify-X results, improved with EFT, then fine-tuned on those poses.
- Issue #1 suggests the same recipe: SMPLify-X pseudo-labels, then train SPIN.
- Which images were used: **Not published**.
- Checkpoint metadata (read from the file): epoch 150, batch size 64, 31 350 total steps.

### 3.3 Foreshortening cubic

Fitted once over the whole drawing dataset. `src/hist_cub.py` holds the fitting code: a grid search over (a, b, c) on 10-bin histograms. Its input files are not shipped. *Inference from the code:* it passes the two histograms' bin heights to `scipy.stats.wasserstein_distance` as if they were samples, which is not the same as the transport distance between the angle distributions written in Eq. 3.

The paper reports the fit is stable: subsets of 10%, 1%, 0.1% and 0.05% give coefficients within 0.2, and fitting on standing poses only gives a nearly identical curve over 0 to 90°.

## 4. Datasets

| Part of system | Data |
|---|---|
| 2D joint network | D1, the authors' 2D-annotated sketches |
| Contact network | The D1 subset with contact points |
| SPIN regressor | SMPLify-X pseudo-labels; image set not published |
| Foreshortening cubic | D1 drawings (rough fits) and AMASS motion capture |
| Qualitative results | Mostly D2, not used in training |

### 4.1 D1: annotated character sketches (paper section 6)

- More than 3 000 images, **14 462 skeletons**, up to 18 joints each.
- Around 1 000 images also have 2D self-contact locations.
- Collected with image search engines (Google, Bing, Baidu), Flickr and Pinterest; duplicates removed.
- Labelled by a hired annotation service, **one annotator per image**. Annotators were told to mark occluded or undrawn joints when the position is clear from context, and to skip ambiguous ones.
- Mixed styles: greyscale and colour, digital and scanned pen-and-paper.
- Validation: 882 single-character drawings (about 6% of the dataset).

### 4.2 D2: high-resolution sketches

- 310 scans and photographs of gesture, contour and detailed character sketches from several artists.
- Paper: released under CC BY (the text says both "CC-BY" and "CC BY 2.5").

### 4.3 What the public download actually contains

We inspected `gesture_drawings.zip` (December 2026):

| Folder | Annotation files | Tagged skip/problem | Skeletons in untagged files | Images shipped |
|---|---|---|---|---|
| `single` | 1 068 | 135 | 940 | no, links only |
| `multi` | 3 292 | 869 | 8 965 | no, links only |
| `single2` | 184 | 45 | 165 | 77 JPEGs, with a CC BY 4.0 licence file |

- Total skeleton objects including tagged files: 15 458. This does not match the paper's 14 462, and the filtering that produces the paper's figure is not documented.
- The annotation classes are only the pose graph and the two toes. **We found no self-contact labels** in the release.
- It also holds the two experts' files used for the 3D comparison (6 each).
- An author states in [issue #9](https://github.com/kbrodt/sketch2pose/issues/9) that images are not provided because of licensing, only links, and offers the full set on request by email. The issue reports broken links.

### 4.4 Not covered

- No 3D ground truth for sketches: none existed (paper section 2.2).
- No hand, face or head-orientation labels.
- No non-humanoid skeletons.
- Distribution of styles, body types, pose categories or viewpoints in D1: **Not published**.

## 5. Reported results

### 5.1 2D keypoints (paper section 7, D1 validation, 882 images)

| Model | PCK@0.5 | mAP (OKS) |
|---|---|---|
| Authors' network | 0.891 | 0.854 |
| Pretrained HRNet (Sun et al. 2019), 13 shared joints | not given | 0.54 |
| Pretrained OpenPose | not given | 0.002 |

No accuracy figure is published for the contact network.

### 5.2 3D error against manually posed characters (paper Table 1)

Six sketches, two expert 3D artists. Units are not printed in the table. Lower is better.

| Comparison | MPJPE | PA-MPJPE |
|---|---|---|
| SMPLify-X vs Expert 1 / 2 | 266 / 282 | 232 / 237 |
| SPIN vs Expert 1 / 2 | 189 / 223 | 152 / 153 |
| EFT vs Expert 1 / 2 | 107 / 136 | 93 / 100 |
| Müller et al. 2021 vs Expert 1 / 2 | 126 / 150 | 105 / 116 |
| **Sketch2Pose vs Expert 1 / 2** | **103 / 126** | **78 / 88** |
| Expert 1 vs Expert 2 | 116 | 79 |

The authors caution that these metrics are not perceptual and do not necessarily reflect user preference.

### 5.3 User studies (paper section 7)

| Study | Result |
|---|---|
| Agreement with "captures the intended pose", 9 raters (2 artists), scale −2 to +2 | mean 1.06, std 0.38 |
| Ours vs Müller et al. 2021, 12 questions, 14 participants | ours 64%, both 10%, other 8% |
| Ours vs expert manual posing, 6 participants | ours 27%, both 18%, **expert 44%**, neither 11% |

### 5.4 Speed

About 90 s per image ("1.5 minutes on average") on an i7-9700K with an RTX 2080 Ti. About 90% of the optimisation time is winding-number computation for the contact loss. Manual posing by experts took 5 to 15 minutes per pose.

## 6. Common questions and answers

**Q1. Why not just fit the 3D skeleton to the 2D joints?**
*Paper (sections 1, 3.1, Figs. 4 and 6).* Sketches are not projections. Artists distort proportions, and draw bones longer or shorter than any correct projection allows. A least-squares reprojection fit then loses expressiveness or invents foreshortening. So the method trusts 2D bone **directions**, and treats bone length through a corrected foreshortening estimate.

**Q2. How is depth ambiguity resolved?**
*Paper (sections 3.1, 8).* From three cues: predicted foreshortening (how far each bone tilts from the screen), self-contacts (touching parts share depth) and the pose-naturalness prior. The sign of the depth is not observed directly, which the authors give as a limitation.

**Q3. Is the whole thing one trained model?**
*Code.* No. Three networks supply cues and an initial guess; the result comes from 270 optimisation steps run separately for every image (150 + 60 + 60).

**Q4. Why optimise network weights instead of pose angles?**
*Paper (sections 4.2, 5), following EFT.* The pretrained regressor keeps poses plausible without an explicit prior term. *Code:* the last stage does optimise the pose directly, anchored to the previous result with a squared penalty.

**Q5. How were the foreshortening numbers obtained without paired sketch and 3D data?**
*Paper (section 4.4).* Only the distributions are matched: angles from rough fits to drawings against angles in AMASS motion capture, seen from the dataset's default camera. No sketch-to-3D pairs are needed.

**Q6. Which terms matter most?**
*Paper (Fig. 13, one worked example plus supplementary images).* A plain reprojection-based fit, or removing the foreshortening transformation, gives unintended foreshortening; removing contacts puts a hand at the wrong depth; removing regularity bends a knee in a way invisible from the front. The ablation is qualitative; **no numerical ablation is published**.

**Q7. How sensitive is it to the weights λ?**
*Paper (Fig. 19).* Results stay plausible over a wide range. Raising λ_f trusts the drawn foreshortening more; raising the contact weights prioritises contacts.

**Q8. Does it work on clean line art, rough gestures and photos of paper?**
*Paper (section 7).* The authors show gesture drawings, contour drawings, detailed sketches, rasterised vector art and low-quality photos of drawings. No per-style numbers are published. A later paper (section 7b) reports weakness outside charcoal-like sketches.

**Q9. Can the pose drive my own character rig?**
*Paper (Fig. 12).* Yes, by standard retargeting; the authors used Blender. No retargeting tool is included in the repository.

**Q10. Does it recover the character's proportions or body shape?**
*Paper (section 7).* No. Shape is allowed to change during fitting and is reset to the default afterwards.

**Q11. Can hands or head turn be controlled?**
*Paper (Fig. 17) and code.* Not inferred. A user can pick predefined hand poses (`--fist` in the code) and turn the head.

**Q12. Does it need a GPU?**
*Code.* No, `--device cpu` works, but the optimisation is slow. Upstream recommends an NVIDIA GPU. The two ONNX networks run through OpenCV DNN, which uses the CPU regardless.

**Q13. Can it be trained or fine-tuned on new data?**
*Docs.* Not with what is released: no training code. See issue #1 for the authors' suggested route.

## 7. Known drawbacks

### 7a. Stated by the authors (paper sections 7 and 8, Fig. 20)

- Depth order comes only from 2D information and the naturalness prior, so it can be wrong about which part is nearer the viewer.
- One character per sketch.
- No hand poses or head turn; many "neither" answers in the user study were about these.
- Body pose only, not shape.
- Humanoid skeletons only; non-humanoid and facial rigs are future work.
- Manually posed expert results were preferred over the automatic ones more often than the reverse.

### 7b. Reported by others

**Later paper.** Sketch2PoseNet (Wang et al., SIGGRAPH Asia 2025, [arXiv 2510.26196](https://arxiv.org/abs/2510.26196)) describes Sketch2Pose as slow, mostly tailored to hand-drawn lines and struggling beyond charcoal sketches. Its own measurements of Sketch2Pose:

| Test set | MPVE | MPJPE | PA-MPJPE |
|---|---|---|---|
| Expert 1 (6 sketches) | 103.8 | 101.4 | 78.1 |
| Expert 2 (6 sketches) | 145.5 | 135.9 | 86.8 |
| SKEP-120K validation (600 samples) | 152.1 | 125.9 | 100.3 |

It reports 72.6 PA-MPJPE on SKEP-120K for itself and about 500 times lower runtime (67.57 s against 0.12 s). All methods there used that paper's own 2D detector, so the figures are not directly comparable with section 5.2. As of December 2026 its [repository](https://github.com/wangli000/Sketch2PoseNet) holds only a licence and a README saying "Coming Soon": **no code or weights**.

**Repository issues.** Mostly setup problems: the pipeline requires a pinned `smplx` commit plus the supplied patches ([#5](https://github.com/kbrodt/sketch2pose/issues/5), [#6](https://github.com/kbrodt/sketch2pose/issues/6), [#7](https://github.com/kbrodt/sketch2pose/issues/7)), and dataset image links have broken ([#9](https://github.com/kbrodt/sketch2pose/issues/9)). The code has had no updates since May 2022.

### 7c. Observed in this repository

**From reading the code** (not confirmed by the authors, effect on accuracy not measured):

- **Channel order.** The preprocessing for both 2D networks has the BGR to RGB conversion commented out, under the comment `# BUG HERE. Must be uncommented`. Colour drawings reach the networks with red and blue swapped; greyscale drawings are unaffected.
- **Ground-contact terms look inactive.** The test for "leg near the floor" compares a component of a unit direction vector with a pixel coordinate (`abs(bone[0] - plane)`), so it should almost never pass. That would disable the ground-parallel and silhouette-on-ground terms. The separate flat-foot term does work.
- **Contacts are forced.** Per-image normalisation of the contact heatmap means a region is always produced.
- **No contact flag, no sketch fitting.** Without `--use-contacts` or `--use-msc`, the `dc` and `us` stages take zero steps, so the parallelism, foreshortening and regularity terms never act. The upstream README's "or without contacts" command has this property.
- **Low-confidence joints are trusted** as much as clear ones.
- **Centred, single figure assumed** by the 3D regressor's crop.

**From test runs.** This is a very small sample judged by eye, with no ground truth.

| Input | Where | Judgement |
|---|---|---|
| Upstream test image `Sketch13.png` | GPU | Good: pose and facing direction match |
| Outline drawing, side view, walking | GPU | Good: pose and facing direction match |
| Outline drawing, back view | GPU | Mostly good: limbs roughly follow; fitted body leans when seen from the side |
| Outline drawing, front view | GPU and CPU | **Poor: the body faces away from the camera** although the character faces the viewer |

The front-view failure is in the mesh itself, not the rendering. A line drawing alone does not fix front against back, so check the facing direction of every result.

## 8. How we run it in this repository

Two wrappers, both pinned to upstream commit `c027b65` and upstream's main flags (`--use-contacts --use-natural --use-cos --use-angle-transf`):

| Folder | What it is |
|---|---|
| `modal-inferences/sketch2pose/cpu/` | Docker image with CPU PyTorch and a local upload page |
| `modal-inferences/sketch2pose/` | Same code on a cloud L4 GPU (Modal), with a local test page |

Differences from upstream:

- HMR is built with `pretrained=False`; the SPIN checkpoint overwrites all weights anyway.
- The renderer takes its alpha mask from the depth buffer (OSMesa returns RGB), with PyOpenGL 3.1.7.
- Transparent uploads are composited onto white.
- The GPU version adds an optional "pose only" mode that stops after the 2D joints and SPIN's first guess. That body is **not** fitted to the sketch.
- The GPU version uses newer PyTorch (2.14.1, CUDA 12.6).

The optimisation code, losses and weights are unchanged.

You must supply `models_smplx_v1_1.zip` yourself after registering for SMPL-X.

Measured on an L4 GPU (6 full runs): the `pose.py` run took 154 to 179 s, of which `dc` and `us` were about 60 to 67 s each. Peak GPU memory was 10.3 to 10.6 GB. The time from command to result, including start-up, was 245 to 533 s.

## 9. Sources

- Brodt and Bessmeltsev, paper PDF: http://www-labs.iro.umontreal.ca/~bmpix/sketch2pose/sketch2pose.pdf
- Supplementary material (user study PDFs): http://www-labs.iro.umontreal.ca/~bmpix/sketch2pose/supplementary.zip
- Project page and licence: http://www-labs.iro.umontreal.ca/~bmpix/sketch2pose/
- Upstream code at `c027b65` (`src/pose.py`, `pose_estimation.py`, `losses.py`, `hist_cub.py`, `spin/`, `patches/`, `scripts/`, README): https://github.com/kbrodt/sketch2pose
- Released model files (input/output shapes and parameter counts read directly)
- Dataset archive: http://www-labs.iro.umontreal.ca/~bmpix/sketch2pose/gesture_drawings.zip
- Issues and comments: https://github.com/kbrodt/sketch2pose/issues
- Sketch2PoseNet paper: https://arxiv.org/abs/2510.26196 and repository: https://github.com/wangli000/Sketch2PoseNet
- SMPL-X model licence: https://smpl-x.is.tue.mpg.de/modellicense.html
