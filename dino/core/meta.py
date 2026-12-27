"""Meta's original DINOv3 weight files, run with Meta's own code (https://github.com/facebookresearch/dinov3)."""

import hashlib
import os
import urllib.request
from pathlib import Path

# torch and friends are imported inside the functions: the local machine only needs the names below.

CODE = "/opt/dinov3"  # the cloned repository, inside the Docker and Modal images
COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"
FOLDER = "/weights/meta"

# model key on the page -> (name in hubconf.py, weight file). The part after the last "-" in a file
# name is the start of the file's SHA-256.
BACKBONES = {
    "v3-s": ("dinov3_vits16", "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"),
    "v3-b": ("dinov3_vitb16", "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"),
    "v3-l": ("dinov3_vitl16", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"),
    "v3-h": ("dinov3_vith16plus", "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"),
    "v3-cb": ("dinov3_convnext_base", "dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth"),
    "v3-cl": ("dinov3_convnext_large", "dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth"),
}
DEPTH_KEY = "d-v3-7b"
DEPTH_BACKBONE = "dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"
DEPTH_HEAD = "dinov3_vit7b16_synthmix_dpt_head-02040be1.pth"
BIG_KEY = "v3-7b"  # features from the same 7B backbone the depth model uses; GPU only
FEATURES = BACKBONES | {BIG_KEY: ("dinov3_vit7b16", DEPTH_BACKBONE)}
FILES = [name for _, name in BACKBONES.values()] + [DEPTH_BACKBONE, DEPTH_HEAD]


def needed(key: str) -> list:
    return [DEPTH_BACKBONE, DEPTH_HEAD] if key == DEPTH_KEY else [FEATURES[key][1]]


def fetch_file(name: str, url: str, folder=FOLDER) -> str:
    """Download one weight file and keep it only if its SHA-256 starts as its name says."""
    target = Path(folder, name)
    if target.exists():
        return f"{name}: already there"
    part, digest = Path(f"{target}.part"), hashlib.sha256()
    with urllib.request.urlopen(url, timeout=300) as response, part.open("wb") as out:
        while block := response.read(8 * 1024 * 1024):
            digest.update(block)
            out.write(block)
    expected = name.rsplit("-", 1)[1].removesuffix(".pth")
    if not digest.hexdigest().startswith(expected):
        part.unlink()
        raise ValueError(f"{name}: SHA-256 starts {digest.hexdigest()[:8]}, expected {expected}")
    part.rename(target)
    return f"{name}: {target.stat().st_size} bytes, hash ok"


def link(name: str) -> str:
    """Put the file where torch.hub looks for it, so it is read from the Volume and not copied."""
    import torch

    target = Path(torch.hub.get_dir(), "checkpoints", name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        os.symlink(f"{FOLDER}/{name}", target)
    return f"{FOLDER}/{name}"


def load_matcher(key: str, device: str = "cpu"):
    import numpy as np
    import torch
    from matcher import MEAN, STD, Matcher
    from PIL import Image

    class MetaMatcher(Matcher):
        def __init__(self):
            entry, name = FEATURES[key]
            self.model = torch.hub.load(CODE, entry, source="local", weights=link(name)).to(device).eval()
            self.device = device
            self.patch = 32 if "convnext" in entry else 16

        @torch.inference_mode()
        def features(self, image: Image.Image):
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
            out = self.model.forward_features(((pixels - MEAN) / STD)[None].to(device))
            normalise = torch.nn.functional.normalize
            return (normalise(out["x_norm_clstoken"][0].cpu(), dim=0),
                    normalise(out["x_norm_patchtokens"][0].cpu(), dim=1))

    return MetaMatcher()


def load_depther():
    import numpy as np
    import torch
    from depth import Depther
    from matcher import MEAN, STD
    from PIL import Image

    class MetaDepther(Depther):
        patch = 16
        metres = True  # larger values are farther away

        def __init__(self):
            self.model = torch.hub.load(CODE, "dinov3_vit7b16_dd", source="local", weights=link(DEPTH_HEAD),
                                        backbone_weights=link(DEPTH_BACKBONE)).to("cuda").eval()

        @torch.inference_mode()
        def features(self, image: Image.Image) -> np.ndarray:
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
            with torch.autocast("cuda", dtype=torch.bfloat16):  # as in Meta's example
                out = self.model(((pixels - MEAN) / STD)[None].to("cuda"))
            out = torch.nn.functional.interpolate(out.float(), size=image.size[::-1], mode="bilinear", align_corners=False)
            return out[0, 0].cpu().numpy()

    return MetaDepther()
