"""Upstream src/pose.py builds the SPIN HMR network with its ImageNet ResNet50 weights, which torchvision downloads from
download.pytorch.org at run time (this container has no route to it). pose.py then loads the full SPIN checkpoint with
strict=True, which overwrites every one of those weights, so the download is not needed. Build without it. Fails loudly
if upstream changes the call."""

import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
old = "spin.hmr(args.smpl_mean_params_path)"
new = "spin.hmr(args.smpl_mean_params_path, pretrained=False)"
count = text.count(old)
if count != 1:
    sys.exit(f"expected exactly one match in {path}, found {count}")
path.write_text(text.replace(old, new))
print("patched", path)
