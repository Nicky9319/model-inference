"""results/ -> results/<model>_sheet.png: sketch | plain s0 | plain s1 | named | named colours under the original lines."""
import sys
from PIL import Image, ImageChops, ImageDraw

model = sys.argv[1] if len(sys.argv) > 1 else "anime"
names, size = ["front", "side", "boy", "manga"], 420
sheet = Image.new("RGB", (size * 5, size * 4 + 30), "white")
for c, title in enumerate(["sketch", "plain, seed 0", "plain, seed 1", "colours named", "named + original lines"]):
    ImageDraw.Draw(sheet).text((c * size + 10, 8), title, fill="black")
for r, name in enumerate(names):
    line = Image.open(f"inputs/{name}.png").convert("RGB")
    cells = [line] + [Image.open(f"results/{model}_{name}_{v}.png").convert("RGB")
                      for v in ("plain_0", "plain_1", "named_0")]
    merged = ImageChops.multiply(cells[3].resize(line.size), line)
    merged.save(f"results/{model}_{name}_merged.png")
    for c, img in enumerate(cells + [merged]):
        img = img.copy()
        img.thumbnail((size, size))
        sheet.paste(img, (c * size + (size - img.width) // 2, 30 + r * size))
sheet.save(f"results/{model}_sheet.png")
