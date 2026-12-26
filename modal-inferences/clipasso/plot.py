"""Plot the sweep from downloaded results. Needs matplotlib.  Usage: python plot.py results"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
runs = [(p.parent, json.loads(p.read_text())) for p in root.rglob("summary.json")]
if not runs:
    sys.exit(f"no summary.json under {root}")

# Compare one run length only, so smoke tests don't mix into the sweep.
longest = max(s["num_iter"] for _, s in runs)
runs = [r for r in runs if r[1]["num_iter"] == longest]
patience = max(s.get("patience", 0) for _, s in runs)  # prefer the auto-stop sweep over one-off runs
runs = sorted((r for r in runs if r[1].get("patience", 0) == patience), key=lambda r: (r[1]["image"], r[1]["strokes"]))
images = sorted({s["image"] for _, s in runs})
strokes = sorted({s["strokes"] for _, s in runs})

plt.figure(figsize=(7, 5))
for img in images:
    mine = [s for _, s in runs if s["image"] == img]
    plt.plot([s["strokes"] for s in mine], [s["best_loss"] for s in mine], marker="o", label=img)
plt.xscale("log", base=2)
plt.xticks(strokes, strokes)
plt.xlabel("strokes")
plt.ylabel("minimum loss reached")
plt.title("Minimum loss against number of strokes")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(root / "loss_vs_strokes.png", dpi=150)

fig, axes = plt.subplots(len(images), 1, figsize=(7, 3.5 * len(images)), squeeze=False)
for ax, img in zip(axes[:, 0], images):
    for _, s in runs:
        if s["image"] == img:
            ax.plot([i * 10 for i in range(len(s["loss_curve"]))], s["loss_curve"], label=f'{s["strokes"]} strokes')
    ax.set_title(img)
    ax.set_xlabel("iteration")
    ax.set_ylabel("eval loss")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(root / "loss_curves.png", dpi=150)

fig, axes = plt.subplots(len(images), len(strokes), figsize=(2 * len(strokes), 2 * len(images)), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for folder, s in runs:
    ax = axes[images.index(s["image"])][strokes.index(s["strokes"])]
    best = folder / "best_iter.jpg"
    if best.exists():
        ax.imshow(plt.imread(best))
    ax.set_title(f'{s["strokes"]} strokes: {s["best_loss"]:.3f}', fontsize=8)
fig.tight_layout()
fig.savefig(root / "sketch_grid.png", dpi=150)

plt.figure(figsize=(7, 5))
for img in images:
    mine = [s for _, s in runs if s["image"] == img]
    plt.plot([s["strokes"] for s in mine], [s["seconds"] for s in mine], marker="o", label=img)
plt.xscale("log", base=2)
plt.xticks(strokes, strokes)
plt.xlabel("strokes")
plt.ylabel("seconds per run")
plt.title("Run time against number of strokes")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(root / "time_vs_strokes.png", dpi=150)

# Benchmark table. Seconds include model loading inside the container, not the wait for a GPU.
table = ["| image | strokes | min loss | iterations | seconds | seconds / iteration | peak GPU MiB |",
         "|---|---|---|---|---|---|---|"]
for _, s in runs:
    table.append(f'| {s["image"]} | {s["strokes"]} | {s["best_loss"]:.4f} | {s["iterations_run"]} | {s["seconds"]:.0f} '
                 f'| {s["seconds"] / s["iterations_run"]:.3f} | {s["peak_gpu_mib"]} |')
total = sum(s["seconds"] for _, s in runs)
table.append(f"\nRuns: {len(runs)}. Total GPU run time: {total / 60:.1f} minutes.")
(root / "benchmarks.md").write_text("\n".join(table) + "\n")

print("image,strokes,best_loss,final_loss,iterations,seconds,peak_gpu_mib")
for _, s in runs:
    print(s["image"], s["strokes"], round(s["best_loss"], 4), round(s["final_loss"], 4),
          s["iterations_run"], s["seconds"], s["peak_gpu_mib"], sep=",")
