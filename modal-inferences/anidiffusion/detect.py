"""Run the local YOLO pose service (yolo-pose-cpu, port 8087) on Luffy's Blender renders and keep the keypoints.

  python3 detect.py <Blender-assets/colour/luffy>     -> dataset/yolo/<angle>.json
"""

import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
ANGLES = ("front", "three_quarter", "side")
source = Path(sys.argv[1])
(HERE / "dataset" / "yolo").mkdir(parents=True, exist_ok=True)

for angle in ANGLES:
    found = {}
    for action in ("wave", "walk"):
        for path in sorted((source / action / angle).glob("*.png")):
            request = urllib.request.Request("http://127.0.0.1:8087/analyze?size=640", data=path.read_bytes(),
                                             headers={"Content-Type": "image/png"})
            reply = json.load(urllib.request.urlopen(request, timeout=300))
            people = sorted(reply["people"], key=lambda p: -p["confidence"])
            found[f"{action}/{path.name}"] = people[0] if people else None
            low = [] if not people else [k["name"] for k in people[0]["keypoints"] if k["confidence"] < 0.5]
            print(angle, action, path.name, len(people), f"{people[0]['confidence']:.2f}" if people else "-", low, flush=True)
    (HERE / "dataset" / "yolo" / f"{angle}.json").write_text(json.dumps(found, indent=1))
