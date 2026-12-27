"""The models on the page. kind says how a model is loaded and what its numbers mean.

relative  Depth Anything V1/V2: larger is nearer, no units
metric    Depth Anything V2 metric and the DINOv2 NYU heads: metres
da3       Depth Anything 3: larger is farther, no units (GPU only here)
dinov3    DINOv3 7B and its depth head: larger is farther (GPU only)
"""

DA = "depth-anything/Depth-Anything-{}-hf"
NC = "non-commercial"


def model(key, group, label, repo, kind="relative", licence="Apache-2.0", gpu_only=False):
    return {"key": key, "group": group, "label": label, "repo": repo, "kind": kind,
            "licence": licence, "gpu_only": gpu_only}


MODELS = [
    model("da2-s", "Depth Anything V2", "V2 Small (25M)", DA.format("V2-Small")),
    model("da2-b", "Depth Anything V2", "V2 Base (97M)", DA.format("V2-Base"), licence=NC),
    model("da2-l", "Depth Anything V2", "V2 Large (335M)", DA.format("V2-Large"), licence=NC),
    *[model(f"da2-{short}-{size[0].lower()}", f"V2 metric, {place.lower()} (metres)", f"Metric {place} {size}",
            DA.format(f"V2-Metric-{place}-{size}"), "metric", "check before commercial use")
      for short, place in (("in", "Indoor"), ("out", "Outdoor")) for size in ("Small", "Base", "Large")],
    model("da1-s", "Depth Anything V1", "V1 Small (25M)", "LiheYoung/depth-anything-small-hf"),
    model("da1-b", "Depth Anything V1", "V1 Base (97M)", "LiheYoung/depth-anything-base-hf"),
    model("da1-l", "Depth Anything V1", "V1 Large (335M)", "LiheYoung/depth-anything-large-hf"),
    model("da3-s", "Depth Anything 3", "DA3 Small (34M)", "depth-anything/DA3-SMALL", "da3", gpu_only=True),
    model("da3-mono", "Depth Anything 3", "DA3 Mono Large (334M)", "depth-anything/DA3MONO-LARGE", "da3", gpu_only=True),
    model("da3-g", "Depth Anything 3", "DA3 Giant 1.1 (1.36B)", "depth-anything/DA3-GIANT-1.1", "da3", NC, True),
    model("dino-s", "DINO depth", "DINOv2 S + DPT (indoor NYU)", "facebook/dpt-dinov2-small-nyu", "metric"),
    model("dino-b", "DINO depth", "DINOv2 B + DPT (indoor NYU)", "facebook/dpt-dinov2-base-nyu", "metric"),
    model("dinov3-7b", "DINO depth", "DINOv3 7B + depth head", "meta/vit7b16-depth", "dinov3", "DINOv3 License", True),
]
for m in MODELS:  # about 335M parameters: they run on the CPU, but slowly and with a few GB of memory
    m["heavy"] = not m["gpu_only"] and "Large" in m["label"]
BY_KEY = {m["key"]: m for m in MODELS}
