"""Upstream src/renderer.py asks pyrender for RGBA, but the OSMesa build returns RGB, so overlay_mesh fails
(the alpha slice gives 2 channels). Take the mask from the depth buffer instead. Fails loudly if upstream changes."""

import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
old = "    color, _ = r.render(scene, flags=pyrender.RenderFlags.RGBA)\n"
new = (
    "    color, depth = r.render(scene, flags=pyrender.RenderFlags.RGBA)\n"
    "    if color.shape[-1] == 3:  # OSMesa returns RGB here; the depth buffer gives the coverage mask\n"
    "        color = np.dstack([color, np.where(depth > 0, 255, 0).astype(np.uint8)])\n"
)
count = text.count(old)
if count != 1:
    sys.exit(f"expected exactly one match in {path}, found {count}")
path.write_text(text.replace(old, new))
print("patched", path)
