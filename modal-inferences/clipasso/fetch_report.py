"""
Download the sweep for the page's Report tab: numbers and every saved in-progress sketch.

  MODAL_ENVIRONMENT=paarth-rabbitlabs python fetch_report.py
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

ROOT = Path(__file__).parent / "results" / "sweep"
volume = modal.Volume.from_name("clipasso-outputs")


def read(path):
    return b"".join(volume.read_file(path))


runs = [e.path.strip("/") for e in volume.listdir("/") if "_auto100_" in e.path]
with ThreadPoolExecutor(12) as pool:
    for run in runs:
        folder = ROOT / run
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_bytes(read(f"{run}/summary.json"))
        logs = {int(m[1]): e.path for e in volume.listdir(f"{run}/svg_logs") if (m := re.search(r"svg_iter(\d+)\.svg$", e.path))}
        frames = list(pool.map(lambda i: [i, read(logs[i]).decode()], sorted(logs)))
        (folder / "frames.json").write_text(json.dumps(frames))
        print(run, len(frames), "frames", flush=True)
