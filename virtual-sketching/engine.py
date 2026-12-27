"""virtual_sketching inference with the models kept loaded. Runs under Python 3.6 + TensorFlow 1.15.

The sampling loops are the authors' own (test_*.py in their repo, found through REPO_DIR).
"""

import io
import os
import sys
import tempfile
import time

import matplotlib

matplotlib.use("Agg")

import numpy as np
import tensorflow as tf
from PIL import Image

REPO = os.environ.get("REPO_DIR", "/opt/virtual_sketching")
WEIGHTS = os.environ.get("WEIGHTS_DIR", "/opt/weights")
sys.path[:0] = [REPO, os.path.join(REPO, "tools")]

import hyper_parameters as hparams
import test_photograph_to_line as faces
import test_rough_sketch_simplification as rough
import test_vectorization as clean
from dataset_utils import load_dataset_testing
from model_common_test import DiffPastingV3, VirtualSketchingModel
from svg_conversion import convert_strokes_to_svg
from utils import load_checkpoint, update_hyperparams

TASKS = {
    "clean": ("clean_line_drawings", "pretrain_clean_line_drawings", hparams.get_default_hparams_clean),
    "rough": ("rough_sketches", "pretrain_rough_sketches", hparams.get_default_hparams_rough),
    "face": ("faces", "pretrain_faces", hparams.get_default_hparams_normal),
}
ROUNDS = 10  # as upstream: up to 10 pen starting points
STROKES_PER_ROUND = {"clean": 500, "rough": 128}
FACE_STROKES = 100
ROUND_STOP = 12  # a round ends after this many pen-up steps in a row
LOADED = {}  # task -> (graph, session, eval hps, model, pasting op)


class Cancelled(Exception):
    pass


class Counting:
    """Session wrapper: reports each stroke the model predicts, without editing the upstream loops."""

    def __init__(self, session, model, on_stroke):
        self.session, self.model, self.on_stroke, self.count = session, model, on_stroke, 0

    def run(self, fetches, *args, **kwargs):
        if isinstance(fetches, list) and fetches and fetches[0] is self.model.other_params:
            self.count += 1
            feed = kwargs.get("feed_dict") or args[0]
            self.on_stroke(self.count, feed[self.model.curr_canvas_hard][0])  # may raise Cancelled
        return self.session.run(fetches, *args, **kwargs)


def load(task):
    if task not in LOADED:
        dataset, name, defaults = TASKS[task]
        graph = tf.Graph()
        with graph.as_default():
            params = update_hyperparams(defaults(), WEIGHTS, name, infer_dataset=dataset)
            _, eval_hps, sample_hps = load_dataset_testing("", dataset, "unused.png", params)
            model = VirtualSketchingModel(sample_hps)
            paste = DiffPastingV3(sample_hps.raster_size)
            config = tf.ConfigProto(intra_op_parallelism_threads=int(os.environ.get("THREADS", 0)))
            config.gpu_options.allow_growth = True
            session = tf.Session(graph=graph, config=config)
            session.run(tf.global_variables_initializer())
            with session.as_default():
                load_checkpoint(session, os.path.join(WEIGHTS, name), gen_model_pretrain=True)
        LOADED[task] = (graph, session, eval_hps, model, paste)
    return LOADED[task]


def prepare(data, task, max_side, white_point):
    """Upload -> the picture the model reads: on white, no larger than max_side."""
    if b"<svg" in data[:4096].lower():
        import cairosvg

        # the default safe mode refuses external files and XML entities
        data = cairosvg.svg2png(bytestring=data, output_width=max_side, parent_width=max_side,
                                parent_height=max_side)
    try:
        image = Image.open(io.BytesIO(data)).convert("RGBA")
    except OSError:
        raise ValueError("could not read that file as a picture")
    image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")
    image.thumbnail((max_side, max_side), Image.LANCZOS)
    if min(image.size) < 32:
        raise ValueError("the picture is too small (under 32 px on one side)")
    if task == "clean":
        # The model counts every non-white pixel as ink, so faint paper or JPEG noise is snapped to white.
        grey = image.convert("L").point(lambda v: 255 if v >= white_point else v)
        image = grey.convert("RGB")
    if all(low > 250 for low, _ in image.getextrema()):
        raise ValueError("the picture is blank on a white background")
    return image


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def to_picture(canvas):
    """Model canvas (1.0 = ink) -> black on white image."""
    return Image.fromarray(np.round((1.0 - np.clip(canvas, 0, 1)) * 255).astype(np.uint8), "L")


def run(data, task, max_side=1024, white_point=240, seed=None, starts_max=None,
        per_start=None, pen_up_limit=None, on_stroke=lambda count, canvas, difference: None):
    """Draw one picture. Returns input/output PNG bytes, two SVG texts, the npz and timings."""
    if task not in TASKS:
        raise ValueError("unknown task")
    started = time.time()
    rounds = starts_max or ROUNDS
    per_start = per_start or (FACE_STROKES if task == "face" else STROKES_PER_ROUND[task])
    pen_up_limit = pen_up_limit or ROUND_STOP
    seed = int(seed) if seed is not None else int.from_bytes(os.urandom(3), "big")
    np.random.seed(seed)
    clean.random.seed(seed)
    picture = prepare(data, task, max_side, white_point)
    graph, session, eval_hps, model, paste = load(task)
    loaded = time.time()

    dataset = TASKS[task][0]
    with tempfile.TemporaryDirectory() as folder, graph.as_default():
        os.mkdir(os.path.join(folder, dataset))
        picture.save(os.path.join(folder, dataset, "in.png"))
        test_set = load_dataset_testing(folder, dataset, "in.png", eval_hps)[0]
        photos, cursors, size = test_set.get_test_image()
        cursors = cursors[None] if cursors.ndim == 3 else cursors
        photos = photos[0:1]
        # The model works on a square; this is the part that is the picture, without the padding.
        scale = size / max(picture.size)
        width, height = round(picture.width * scale), round(picture.height * scale)
        # How far the drawing is from the picture (0 = identical). Not a training loss: nothing is optimised here.
        # A face photo is not something the strokes try to reproduce, so it gets no figure.
        target = None
        if task != "face":
            target = 1.0 - np.asarray(picture.convert("L").resize((width, height)), np.float32) / 255.0
            # Stretch so paper is 0 and the darkest lines are 1; faint pencil would otherwise lose to black strokes.
            paper = float(np.median(target))
            dark = float(np.percentile(target, 99))
            target = np.clip((target - paper) / max(dark - paper, 0.05), 0, 1)

        def difference(canvas):
            if target is None:
                return None
            return round(float(np.abs(np.clip(canvas[:height, :width], 0, 1) - target).mean()), 5)

        counting = Counting(session, model, lambda n, canvas: on_stroke(
            n, canvas[:height, :width], lambda: difference(canvas)))
        common = (counting, model, photos, cursors, size, eval_hps.max_seq_len)
        if task == "clean":
            out = clean.sample(*common, [per_start] * rounds, False, paste, pen_up_limit, 0.95)
        elif task == "rough":
            out = rough.sample(*common, [per_start] * rounds, False, paste, pen_up_limit, 0.3, 0.9)
        else:
            out = faces.sample(*common, per_start, False, paste)

        strokes = np.stack(out[0][0], axis=0)
        canvas = out[3][0]  # (size, size), 1.0 = ink
        starts = [cursors[0, 0, 0]]
        if task == "face":
            lengths = [per_start]
        else:
            starts += [c[0, 0] for c in out[5]]
            lengths = out[6]

        drawing = to_picture(canvas[:height, :width])

        svgs = {}
        for kind in ("single", "cluster"):
            path = os.path.join(folder, kind + ".svg")
            convert_strokes_to_svg(strokes, np.array(starts), size, lengths, eval_hps.min_width,
                                   save_path=path, svg_type=kind)
            with open(path) as f:
                text = f.read()
            svgs[kind] = text.replace('height="%d" width="%d"' % (size, size),
                                      'viewBox="0 0 %d %d" width="%d" height="%d"'
                                      % (width, height, width, height), 1)
        npz = io.BytesIO()
        np.savez(npz, strokes_data=strokes, init_cursors=starts, image_size=size, round_length=lengths,
                 init_width=eval_hps.min_width)

    return {
        "input_png": png(picture if task != "face" else picture.resize((width, height), Image.BILINEAR)),
        "output_png": png(drawing),
        "svg": svgs["single"],
        "svg_cluster": svgs["cluster"],
        "npz": npz.getvalue(),
        "difference": difference(canvas),
        "info": {
            "task": task, "seed": seed, "width": width, "height": height,
            "steps": counting.count, "strokes_drawn": int((strokes[:, 0] == 0).sum()),
            "rounds": len(lengths), "load_seconds": round(loaded - started, 2),
            "draw_seconds": round(time.time() - loaded, 2),
            "device": "GPU" if tf.test.is_gpu_available() else "CPU",
        },
    }
