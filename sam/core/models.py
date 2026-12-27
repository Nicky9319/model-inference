"""The SAM-family models on the page. `cpu=True` means the local service can run it; all run on the GPU.

`source` is a Hugging Face repository, or a direct URL to one weights file.
`params` is in millions, counted on the image model we load (SAM 3: published), `file_mb` is the download size.
"""

MOBILE_SAM = "f706ad9c4eb7f219c00d9050e46328518ffb65d2"  # ChaoningZhang/MobileSAM commit
EDGE_SAM = "d24d99671f41a9c0003061248bded64a481e9059"  # chongzhou96/EdgeSAM commit
FASTSAM = "https://github.com/ultralytics/assets/releases/download/v8.4.0/FastSAM-{}.pt"


def model(key, label, group, family, source, params, file_mb, licence, cpu=False, gated=False, text=False):
    return dict(key=key, label=label, group=group, family=family, source=source, params=params,
                file_mb=file_mb, licence=licence, cpu=cpu, gated=gated, text=text)


MODELS = [
    model("edgesam", "EdgeSAM 3x", "Small", "edgesam",
          "https://huggingface.co/spaces/chongzhou/EdgeSAM/resolve/main/weights/edge_sam_3x.pth",
          9.6, 39, "S-Lab 1.0, non-commercial", cpu=True),
    model("mobilesam", "MobileSAM", "Small", "mobilesam",
          f"https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/{MOBILE_SAM}/weights/mobile_sam.pt",
          10.1, 41, "Apache-2.0"),
    model("edgetam", "EdgeTAM", "Small", "edgetam", "yonigozlan/EdgeTAM-hf", 9.1, 56, "Apache-2.0"),
    model("fastsam-s", "FastSAM-s", "Small", "fastsam", FASTSAM.format("s"), 11.8, 24, "AGPL-3.0", cpu=True, text=True),
    model("fastsam-x", "FastSAM-x", "Small", "fastsam", FASTSAM.format("x"), 72.2, 145, "AGPL-3.0", text=True),
    model("sam2-t", "SAM 2.1 tiny", "SAM 2.1", "sam2", "facebook/sam2.1-hiera-tiny", 31.4, 156, "Apache-2.0"),
    model("sam2-s", "SAM 2.1 small", "SAM 2.1", "sam2", "facebook/sam2.1-hiera-small", 38.5, 184, "Apache-2.0"),
    model("sam2-b", "SAM 2.1 base+", "SAM 2.1", "sam2", "facebook/sam2.1-hiera-base-plus", 73.3, 324, "Apache-2.0"),
    model("sam2-l", "SAM 2.1 large", "SAM 2.1", "sam2", "facebook/sam2.1-hiera-large", 216.9, 898, "Apache-2.0"),
    model("sam-b", "SAM ViT-B", "SAM (2023)", "sam", "facebook/sam-vit-base", 93.7, 375, "Apache-2.0"),
    model("sam-l", "SAM ViT-L", "SAM (2023)", "sam", "facebook/sam-vit-large", 312.3, 1249, "Apache-2.0"),
    model("sam-h", "SAM ViT-H", "SAM (2023)", "sam", "facebook/sam-vit-huge", 641.1, 2564, "Apache-2.0"),
    model("sam3", "SAM 3", "SAM 3", "sam3", "facebook/sam3", 848, 3440, "SAM Licence", gated=True, text=True),
]
BY_KEY = {m["key"]: m for m in MODELS}
