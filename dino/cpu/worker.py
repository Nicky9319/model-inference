"""One process per model, so that memory and CPU figures belong to that model alone."""

import base64
import io
import os
import time
import traceback
from pathlib import Path


def memory_mb(field: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return round(int(line.split()[1]) / 1024)
    return 0


def data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def serve(key: str, model_id: str, pipe):
    """Load the model, then answer (job, images, options) messages until the pipe closes."""
    try:
        import torch

        import meta
        from depth import Depther
        from matcher import Matcher

        threads = int(os.environ.get("THREADS", "6"))  # the 185H has 6 performance cores
        torch.set_num_threads(threads)
        started = time.perf_counter()
        depth = "depth" in model_id.lower() or "/dpt-" in model_id
        matcher = meta.load_matcher(key) if key in meta.BACKBONES else (Depther if depth else Matcher)(model_id)
        info = {
            "load_seconds": round(time.perf_counter() - started, 2),
            "parameters_millions": round(sum(p.numel() for p in matcher.model.parameters()) / 1e6, 1),
            "weights_mb": round(sum(p.numel() * p.element_size() for p in matcher.model.parameters()) / 1e6),
            "threads": threads,
        }
        matcher.features(matcher.prepare(blank(), 224))  # warm-up, so the first timing is not inflated
        info["loaded_memory_mb"] = memory_mb("VmRSS")
        pipe.send(("ok", info))
    except Exception as error:
        traceback.print_exc()
        pipe.send(("error", f"{type(error).__name__}: {error}"))
        return

    while True:
        try:
            job, images, options = pipe.recv()
        except EOFError:
            return
        try:
            try:
                Path("/proc/self/clear_refs").write_text("5")  # restart the peak-memory counter
            except OSError:
                pass
            wall, cpu = time.perf_counter(), time.process_time()
            if job in ("match", "hybrid"):
                result = matcher.match(*images, **options)
            elif job == "depth":
                result = matcher.depth(images, **options)
            else:
                result = matcher.segment(images, **options)
            wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
            for name in ("images", "inputs", "regions"):
                if name in result:
                    result[name] = [data_url(image) for image in result[name]]
            result["stats"] = info | {
                "inference_seconds": result.pop("inference_seconds"),
                "total_seconds": round(wall, 3),
                "cpu_seconds": round(cpu, 2),
                "cores_busy": round(cpu / wall, 1),
                "peak_memory_mb": memory_mb("VmHWM"),
            }
            pipe.send(("ok", result))
        except Exception as error:
            traceback.print_exc()
            pipe.send(("error", f"{type(error).__name__}: {error}"))


def blank() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buffer, "PNG")
    return buffer.getvalue()
