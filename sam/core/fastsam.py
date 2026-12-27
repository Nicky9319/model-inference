"""FastSAM prompting, shared by the CPU and GPU sides. CLIP matches text to the masks."""


def predict(model, picture, prompts: dict, device: str):
    """(masks, scores); text replaces clicks and boxes, as with SAM 3."""
    options = {"device": device, "imgsz": 1024, "conf": 0.25, "retina_masks": True, "verbose": False}
    if prompts["text"]:
        options["texts"] = prompts["text"]
    else:
        if prompts["points"]:
            options |= {"points": [p[:2] for p in prompts["points"]], "labels": [p[2] for p in prompts["points"]]}
        if prompts["box"]:
            options["bboxes"] = [prompts["box"]]
    result = model(picture, **options)[0]
    if result.masks is None or not len(result.masks):
        return [], []
    union = result.masks.data.bool().any(0).cpu().numpy()
    return [union], [float(result.boxes.conf.max())]
