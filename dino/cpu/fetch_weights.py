"""Download Meta's DINOv3 files for CPU use: python fetch_weights.py links.json

links.json maps file names to the signed URLs in Meta's access email.
"""

import json
import sys
from pathlib import Path

DINO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DINO / "core"))

import meta  # noqa: E402

links = json.loads(Path(sys.argv[1]).read_text())
folder = DINO / "weights"
folder.mkdir(exist_ok=True)
for _, name in meta.BACKBONES.values():
    print(meta.fetch_file(name, links[name], folder), flush=True)
