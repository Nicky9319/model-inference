"""The models offered by the test page: key, label, Hugging Face repository, gated.

Keys starting with "d-" are depth models (Depth tab); the others give patch features.
"""

V3 = "facebook/dinov3-{}-pretrain-lvd1689m"
MODELS = [
    ("v2-s", "DINOv2 ViT-S (22M)", "facebook/dinov2-small", False),
    ("v2-b", "DINOv2 ViT-B (86M)", "facebook/dinov2-base", False),
    ("v2-l", "DINOv2 ViT-L (304M)", "facebook/dinov2-large", False),
    ("v3-s", "DINOv3 ViT-S (21M)", V3.format("vits16"), True),
    ("v3-b", "DINOv3 ViT-B (86M)", V3.format("vitb16"), True),
    ("v3-l", "DINOv3 ViT-L (303M)", V3.format("vitl16"), True),
    ("v3-h", "DINOv3 ViT-H+ (840M)", V3.format("vith16plus"), True),
    ("v3-7b", "DINOv3 ViT-7B (6.7B)", "meta/vit7b16", True),
    ("v3-cb", "DINOv3 ConvNeXt-B (89M)", V3.format("convnext-base"), True),
    ("v3-cl", "DINOv3 ConvNeXt-L (198M)", V3.format("convnext-large"), True),
    # Depth Anything V2 Small is Apache-2.0; its Base and Large weights are CC-BY-NC-4.0 (non-commercial).
    ("d-da-s", "Depth Anything V2 S (25M)", "depth-anything/Depth-Anything-V2-Small-hf", False),
    ("d-da-b", "Depth Anything V2 B (97M, non-commercial)", "depth-anything/Depth-Anything-V2-Base-hf", False),
    ("d-da-l", "Depth Anything V2 L (335M, non-commercial)", "depth-anything/Depth-Anything-V2-Large-hf", False),
    ("d-nyu-s", "DINOv2 S + DPT, indoor NYU", "facebook/dpt-dinov2-small-nyu", False),
    ("d-nyu-b", "DINOv2 B + DPT, indoor NYU", "facebook/dpt-dinov2-base-nyu", False),
    ("d-v3-7b", "DINOv3 7B + depth head", "meta/vit7b16-depth", True),
]
GPU_ONLY = {"v3-7b", "d-v3-7b"}  # 27 GB of weights
