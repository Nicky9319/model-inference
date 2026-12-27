"""Monocular depth from models with a DINOv2 backbone, shown as a colour map."""

import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForDepthEstimation

from matcher import MEAN, STD, Matcher, silhouette

# dark blue (far) to red (near)
STOPS = np.array([[48, 18, 120], [40, 110, 230], [30, 200, 170], [160, 220, 60], [250, 180, 40], [200, 30, 30]], dtype=np.float32)


def colour(near: np.ndarray) -> np.ndarray:
    """Map values from 0 (far) to 1 (near) onto the colour stops."""
    position = near.clip(0, 1) * (len(STOPS) - 1)
    low = np.minimum(position.astype(int), len(STOPS) - 2)
    share = (position - low)[..., None]
    return STOPS[low] * (1 - share) + STOPS[low + 1] * share


class Depther:
    patch = 14  # all of these models use a DINOv2 ViT/14
    prepare = Matcher.prepare

    def __init__(self, model_id: str, device: str = "cpu"):
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device)
        self.model.eval()
        self.device = device
        # Depth Anything predicts nearness (larger is closer); the NYU heads predict metres.
        self.metres = "nyu" in model_id.lower()

    @torch.inference_mode()
    def features(self, image: Image.Image) -> np.ndarray:
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        out = self.model(pixel_values=((pixels - MEAN) / STD)[None].to(self.device)).predicted_depth
        out = torch.nn.functional.interpolate(out[:, None], size=image.size[::-1], mode="bilinear", align_corners=False)
        return out[0, 0].float().cpu().numpy()

    def depth(self, datas: list, size: int = 448, crop: bool = True, mask: bool = True) -> dict:
        """With mask, colour only the drawing and stretch the colours over its own depth range."""
        images = [self.prepare(data, size, crop) for data in datas]
        started = time.perf_counter()
        maps = [self.features(image) for image in images]
        inference = time.perf_counter() - started

        pictures = []
        for image, values in zip(images, maps):
            inside = silhouette(image) if mask else np.ones(values.shape, dtype=bool)
            if not inside.any():
                inside = np.ones(values.shape, dtype=bool)
            near = -values if self.metres else values
            low, high = np.percentile(near[inside], (1, 99))
            painted = colour((near - low) / max(high - low, 1e-6))
            if mask:  # keep the lines visible and leave the backdrop as it was
                pixels = np.asarray(image, dtype=np.float32)
                painted = np.where(inside[..., None], painted * (0.35 + 0.65 * pixels.mean(axis=2, keepdims=True) / 255), pixels)
            pictures.append(Image.fromarray(painted.clip(0, 255).astype(np.uint8)))
        return {"inference_seconds": round(inference, 3), "images": pictures, "inputs": images}
