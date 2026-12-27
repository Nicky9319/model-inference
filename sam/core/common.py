"""Request checking and mask encoding shared by the CPU and GPU sides."""

import base64
import io

# Pillow is imported where used: web/ui.py reads prompts here without having it installed.
MAX_SIDE = 2048


def read_image(data: bytes):
    from PIL import Image

    image = Image.open(io.BytesIO(data))
    if max(image.size) > MAX_SIDE:
        raise ValueError(f"the image must be at most {MAX_SIDE} px on each side")
    return image.convert("RGB")


def read_prompts(body: dict) -> dict:
    points = [[float(x), float(y), 1 if label else 0] for x, y, label in body.get("points") or []][:64]
    box = [float(v) for v in body["box"]] if body.get("box") else None
    if box and len(box) != 4:
        raise ValueError("a box is [x0, y0, x1, y1]")
    text = str(body.get("text") or "").strip()[:200]
    return {"points": points, "box": box, "text": text}


def mask_url(mask) -> str:
    """A bool array as a black and white PNG data URL."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(mask.astype("uint8") * 255).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
