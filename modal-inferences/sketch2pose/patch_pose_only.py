"""Lets app.py stop upstream src/pose.py after SPIN's first guess (environment variable POSE_ONLY), skipping the three
fitting stages. Fails loudly if upstream changes."""

import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
old = "        optimizer = optim.Adam(\n"
new = '        if __import__("os").environ.get("POSE_ONLY"):\n            continue\n\n' + old
count = text.count(old)
if count != 1:
    sys.exit(f"expected exactly one match in {path}, found {count}")
path.write_text(text.replace(old, new))
print("patched", path)
