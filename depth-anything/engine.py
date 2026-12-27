"""Load a depth model and colour its output. Used by the local worker and by the Modal app."""

import base64
import io
import time

import numpy as np
import torch
from PIL import Image, ImageOps

from matcher import MEAN, STD, render, silhouette  # from ../dino/core

SIZES = (392, 518, 700)  # 518 is what Depth Anything was trained at
GRID = 96  # side of the value grid sent to the page for the hover read-out

# dark blue (far) to red (near), as in the DINO lab
STOPS = np.array([[48, 18, 120], [40, 110, 230], [30, 200, 170], [160, 220, 60], [250, 180, 40], [200, 30, 30]], dtype=np.float32)


def colour(near: np.ndarray) -> np.ndarray:
    position = near.clip(0, 1) * (len(STOPS) - 1)
    low = np.minimum(position.astype(int), len(STOPS) - 2)
    share = (position - low)[..., None]
    return STOPS[low] * (1 - share) + STOPS[low + 1] * share


def data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class HFDepth:
    """Depth Anything V1/V2 and the DINOv2 DPT heads, through transformers. All use 14 px patches."""

    patch = 14

    def __init__(self, path: str, device: str = "cpu"):
        from transformers import AutoModelForDepthEstimation

        self.model = AutoModelForDepthEstimation.from_pretrained(path).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> np.ndarray:
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        out = self.model(pixel_values=((pixels - MEAN) / STD)[None].to(self.device)).predicted_depth
        out = torch.nn.functional.interpolate(out[:, None], size=image.size[::-1], mode="bilinear", align_corners=False)
        return out[0, 0].float().cpu().numpy()


def information(runner) -> dict:
    parameters = list(runner.model.parameters())
    return {
        "parameters_millions": round(sum(p.numel() for p in parameters) / 1e6, 1),
        "weights_mb": round(sum(p.numel() * p.element_size() for p in parameters) / 1e6),
    }


def prepare(data: bytes, size: int, crop: bool, patch: int) -> Image.Image:
    """Decode, optionally crop to the drawing, and pad to a square of whole patches."""
    image = render(data, crop)
    side = round(size / patch) * patch
    return ImageOps.pad(image, (side, side), Image.BICUBIC, color=image.getpixel((0, 0)))


def run(runner, kind: str, datas: list, size: int = 518, crop: bool = True, mask: bool = True) -> dict:
    """With mask, colour only the drawing and stretch the colours over its own depth range."""
    images = [prepare(data, size, crop, runner.patch) for data in datas]
    started = time.perf_counter()
    maps = [runner.predict(image) for image in images]
    inference = time.perf_counter() - started

    larger_is_near = kind == "relative"
    results = []
    for image, values in zip(images, maps):
        inside = silhouette(image) if mask else np.ones(values.shape, dtype=bool)
        if not inside.any():
            inside = np.ones(values.shape, dtype=bool)
        near = values if larger_is_near else -values
        low, high = np.percentile(near[inside], (1, 99))
        scaled = ((near - low) / max(high - low, 1e-6)).clip(0, 1)
        painted = colour(scaled)
        grey = scaled * 255
        if mask:  # keep the lines visible and leave the backdrop as it was
            pixels = np.asarray(image, dtype=np.float32)
            painted = np.where(inside[..., None], painted * (0.35 + 0.65 * pixels.mean(axis=2, keepdims=True) / 255), pixels)
            grey = np.where(inside, grey, 0)

        # nearness in percent (or metres) on a coarse grid; None outside the drawing
        cells = ((np.arange(GRID) + 0.5) * image.width / GRID).astype(int)
        shown = values if kind == "metric" else scaled * 100
        grid = np.where(inside, shown.round(2), np.nan)[np.ix_(cells, cells)]
        result = {
            "input": data_url(image),
            "colour": data_url(Image.fromarray(painted.clip(0, 255).astype(np.uint8))),
            "grey": data_url(Image.fromarray(grey.astype(np.uint8))),
            "grid": [None if np.isnan(v) else round(float(v), 2) for v in grid.ravel()],
        }
        if kind == "metric":
            result["metres"] = [round(float(v), 2) for v in np.percentile(values[inside], (1, 99))]
        results.append(result)
    return {"inference_seconds": round(inference, 3), "unit": "m" if kind == "metric" else "near %",
            "grid_side": GRID, "results": results}
