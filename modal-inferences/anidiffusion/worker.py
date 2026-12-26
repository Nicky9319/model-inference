"""Long-lived process in their 3.10 venv: loads one fine-tuned character, then draws a pose per request.

stdin: one JSON line {"joints": {"1": [x, y], ...}} in source-frame pixels. stdout: "@@" + JSON.
Model building and the pipeline call mirror main() and log_validation() in their training script.
"""

import base64
import glob
import io
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())  # their repository

import torch
from diffusers import AutoencoderKL, DDIMScheduler
from omegaconf import OmegaConf
from torchvision.transforms.functional import to_pil_image
from transformers import CLIPVisionModelWithProjection

from src.models.mutual_self_attention import ReferenceAttentionControl
from src.models.pose_guider import PoseGuider
from src.models.unet_2d_condition import UNet2DConditionModel
from src.models.unet_3d import UNet3DConditionModel
from src.pipelines.pipeline_pose2img import Pose2ImagePipeline
from train_stage_1_diverseTopo import Net, instantiate_from_config

SIZE = 512


def png(picture) -> str:
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def load(character: str):
    cfg = OmegaConf.load(f"configs/sample_finetune/stage1_diverseTopo_rndLayerOrder_json_{character}.yaml")
    sched = OmegaConf.to_container(cfg.noise_scheduler_kwargs)
    if cfg.enable_zero_snr:
        sched.update(rescale_betas_zero_snr=True, timestep_spacing="trailing", prediction_type="v_prediction")
    reference_unet = UNet2DConditionModel.from_pretrained(cfg.base_model_path, subfolder="unet").to("cuda")
    denoising_unet = UNet3DConditionModel.from_pretrained_2d(
        cfg.base_model_path, "", subfolder="unet",
        unet_additional_kwargs={"use_motion_module": False, "unet_use_temporal_attention": False},
    ).to("cuda")
    pose_guider = PoseGuider(conditioning_embedding_channels=320, block_out_channels=(16, 32, 96, 256)).to("cuda")
    writer = ReferenceAttentionControl(reference_unet, do_classifier_free_guidance=False, mode="write", fusion_blocks="full")
    reader = ReferenceAttentionControl(denoising_unet, do_classifier_free_guidance=False, mode="read", fusion_blocks="full")
    net = Net(reference_unet, denoising_unet, pose_guider, writer, reader)

    checkpoints = glob.glob(f"results/rndLayerOrder_512/finetune_{character}/checkpoint-*")
    if not checkpoints:
        raise RuntimeError(f"{character} has not been fine-tuned: run `modal run app.py::finetune` first")
    newest = max(checkpoints, key=lambda p: int(p.rsplit("-", 1)[1]))
    net.load_state_dict(torch.load(f"{newest}/pytorch_model.bin", map_location="cpu"))
    reference_unet.enable_xformers_memory_efficient_attention()
    denoising_unet.enable_xformers_memory_efficient_attention()

    pipe = Pose2ImagePipeline(
        vae=AutoencoderKL.from_pretrained(cfg.vae_model_path),
        image_encoder=CLIPVisionModelWithProjection.from_pretrained(cfg.image_encoder_path),
        reference_unet=reference_unet, denoising_unet=denoising_unet, pose_guider=pose_guider,
        scheduler=DDIMScheduler(**sched),
    ).to("cuda")
    return cfg, pipe, newest.rsplit("-", 1)[1]


def draw(cfg, pipe, character: str, joints: dict) -> dict:
    """Their dataset class turns joints into the skeleton picture; we hand it a two-entry dataset."""
    started = time.time()
    with open(f"dataset/{character}/test.json") as handle:
        data = json.load(handle)
    frames = list(data["anno"].items())
    reference_path, reference_joints = frames[0]  # the frame their code treats as the reference
    spare_path = frames[1][0]  # its picture is unused; only the joints matter
    with open("/tmp/pose.json", "w") as handle:
        json.dump({"connection": data["connection"], "anno": {reference_path: reference_joints, spare_path: joints}}, handle)

    params = OmegaConf.to_container(cfg.validation_data.params)
    params.update(json_path="/tmp/pose.json", sample_size=SIZE, rotate_translate_prob=0.0)
    item = instantiate_from_config({"target": cfg.validation_data.target, "params": params})[1]

    skeleton = to_pil_image(item["tgt_pose"])
    image = pipe(to_pil_image(item["ref_img"]), skeleton, SIZE, SIZE, 20, 3.5,
                 generator=torch.Generator("cuda").manual_seed(42)).images
    image = image[0, :, 0].permute(1, 2, 0).cpu().numpy()
    return {"image": png(to_pil_image((image * 255).astype("uint8"))), "skeleton": png(skeleton),
            "seconds": round(time.time() - started, 1)}


def reply(message: dict) -> None:
    print("\n@@" + json.dumps(message), flush=True)


if __name__ == "__main__":
    character = sys.argv[1]
    start = time.time()
    cfg, pipe, step = load(character)
    reply({"load_seconds": round(time.time() - start, 1), "step": step})
    for line in sys.stdin:
        try:
            reply(draw(cfg, pipe, character, json.loads(line)["joints"]))
        except Exception as error:
            reply({"error": f"{type(error).__name__}: {error}"})
