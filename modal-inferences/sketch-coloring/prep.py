"""Crop each sketch to its drawing and put it on white -> inputs/<name>.png (long side 1024)."""
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "modal-inferences/sketch2pose/results"
RENDERS = ROOT / "Experiment/sample characters sketches/luffy_standing_outline2"
SOURCES = {
    "front": RENDERS / "az0_outline.png",
    "side": RENDERS / "az72_outline.png",
    "boy": RUNS / "20261226-130041-dcfd05/sketch.png",
    "manga": RUNS / "20261226-214300-6688a5/sketch.png",
}

for name, src in SOURCES.items():
    img = Image.open(src).convert("RGBA")
    img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")
    img = img.crop(ImageOps.invert(img.convert("L")).point(lambda v: 255 if v > 30 else 0).getbbox())
    img = ImageOps.expand(img, border=max(img.size) // 16, fill="white")
    scale = 1024 / max(img.size)
    img = img.resize((round(img.width * scale) // 16 * 16, round(img.height * scale) // 16 * 16), Image.LANCZOS)
    img.save(Path(__file__).parent / "inputs" / f"{name}.png")
    print(name, img.size, src.name)
