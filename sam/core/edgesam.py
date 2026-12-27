"""EdgeSAM with ONNX Runtime on the CPU: encode the image once, then decode the prompts."""

import numpy as np
import onnxruntime
from PIL import Image

SIZE = 1024
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


class EdgeSam:
    def __init__(self, encoder: str, decoder: str, threads: int):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.encoder, self.decoder = (
            onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
            for path in (encoder, decoder))

    def encode(self, image: Image.Image):
        """The embedding, and the image size after resizing its longest side to 1024."""
        scale = SIZE / max(image.size)
        resized = (int(image.width * scale + 0.5), int(image.height * scale + 0.5))
        pixels = (np.asarray(image.resize(resized, Image.BILINEAR), np.float32) - MEAN) / STD
        square = np.zeros((SIZE, SIZE, 3), np.float32)
        square[:resized[1], :resized[0]] = pixels
        embedding = self.encoder.run(None, {"image": square.transpose(2, 0, 1)[None]})[0]
        return embedding, resized

    def decode(self, embedding, resized, original, points, box):
        """Best mask (bool, original size) and its score. points are [x, y, 1 include | 0 exclude]."""
        coords = [[x, y] for x, y, _ in points]
        labels = [label for _, _, label in points]
        if box:  # a box is two corner points, labelled 2 and 3
            coords += [box[:2], box[2:]]
            labels += [2, 3]
        else:  # without a box the decoder expects one padding point
            coords.append([0, 0])
            labels.append(-1)
        scale = np.array([resized[0] / original[0], resized[1] / original[1]], np.float32)
        coords = np.array(coords, np.float32) * scale
        if not box:
            coords[-1] = 0
        scores, masks = self.decoder.run(None, {
            "image_embeddings": embedding,
            "point_coords": coords[None],
            "point_labels": np.array(labels, np.float32)[None]})
        best = int(np.argmax(scores[0]))
        mask = Image.fromarray(masks[0, best]).resize((SIZE, SIZE), Image.BILINEAR)
        mask = mask.crop((0, 0, *resized)).resize(original, Image.BILINEAR)
        return np.asarray(mask) > 0, float(scores[0, best])
