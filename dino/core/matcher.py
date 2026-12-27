"""DINO patch features on the CPU: matching between two images, and grouping patches into regions."""

import colorsys
import io
import os
import time

import cairosvg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from transformers import AutoModel

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
SVG_WIDTH = 1344  # twice the largest input size, so thin strokes survive the downscale
SVG_MAX_SIDE = 4000  # bounds the memory used to re-render a small drawing on a large canvas
MARGIN = 0.04  # blank border left around a cropped drawing, as a share of its longer side


def is_svg(data: bytes) -> bool:
    head = data[:4096].lstrip(b"\xef\xbb\xbf \t\r\n")
    return head.startswith(b"<") and b"<svg" in data[:65536]


def decode(data: bytes) -> Image.Image:
    """Open an image and put it on white."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")


def drawing_box(image: Image.Image):
    """Bounding box of everything that differs from the top-left (backdrop) colour."""
    pixels = np.asarray(image, dtype=np.int16)
    ys, xs = np.nonzero(np.abs(pixels - pixels[0, 0]).max(axis=2) > 18)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None


def render(data: bytes, crop: bool) -> Image.Image:
    """Decode a raster or SVG upload; with crop, cut away the blank canvas around the drawing."""
    if is_svg(data):
        # cairosvg's default safe mode refuses external files and XML entities.
        image = decode(cairosvg.svg2png(bytestring=data, output_width=SVG_WIDTH))
        box = drawing_box(image) if crop else None
        if box:  # draw it again, large enough that the cropped part is still SVG_WIDTH across
            scale = SVG_WIDTH / max(box[2] - box[0], box[3] - box[1])
            scale = min(scale, SVG_MAX_SIDE / max(image.size))
            if scale > 1:
                image = decode(cairosvg.svg2png(bytestring=data, output_width=round(image.width * scale)))
    else:
        image = decode(data)
    box = drawing_box(image) if crop else None
    if box:
        border = max(1, round(MARGIN * max(box[2] - box[0], box[3] - box[1])))
        image = ImageOps.expand(image.crop(box), border=border, fill=image.getpixel((0, 0)))
    return image


def silhouette(image: Image.Image) -> np.ndarray:
    """True for pixels on the drawing, including blank areas enclosed by its outline.

    Small breaks in the outline are bridged first, so the background cannot leak in through them.
    """
    pixels = np.asarray(image, dtype=np.int16)
    differs = np.abs(pixels - pixels[0, 0]).max(axis=2) > 18
    gap = max(image.width // 60, 1)  # breaks up to twice this wide are closed
    grow = ImageFilter.MaxFilter(2 * gap + 1)
    lines = Image.fromarray(np.where(differs, 255, 0).astype(np.uint8)).filter(grow)
    mask = ImageOps.expand(ImageOps.invert(lines), border=1, fill=255)
    ImageDraw.floodfill(mask, (0, 0), 128)  # background reachable from the border
    outside = Image.fromarray(np.where(np.asarray(mask)[1:-1, 1:-1] == 128, 255, 0).astype(np.uint8))
    closed = differs | ~(np.asarray(outside.filter(grow)) > 0)  # give the background back the width the lines gained

    # Closing gaps also paints thin slivers of background, say between an arm and the body. Take those
    # back: keep a newly filled area only if somewhere it is wider than the gaps being closed.
    plain = ImageOps.expand(Image.fromarray(np.where(differs, 0, 255).astype(np.uint8)), border=1, fill=255)
    ImageDraw.floodfill(plain, (0, 0), 128)
    added = closed & (np.asarray(plain)[1:-1, 1:-1] == 128)
    cells, count = components(added)
    core = Image.fromarray(np.where(added, 255, 0).astype(np.uint8)).filter(ImageFilter.MinFilter(2 * gap - 1))
    wide = np.zeros(count + 1, dtype=bool)
    wide[cells[np.asarray(core) > 0]] = True
    return closed & (~added | wide[cells])


def components(mask: np.ndarray):
    """Number the 4-connected areas of a mask from 1 (0 is outside the mask)."""
    parent = [0]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    runs, above = [], []  # work row by row on unbroken runs of pixels
    for y, row in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], row.view(np.int8), [0]))))
        current = []
        for start, end in zip(edges[::2].tolist(), edges[1::2].tolist()):
            number = len(parent)
            parent.append(number)
            for other_start, other_end, other in above:
                if other_start < end and start < other_end:
                    parent[root(other)] = root(number)
            current.append((start, end, number))
            runs.append((y, start, end, number))
        above = current
    labels = np.zeros(mask.shape, dtype=np.int32)
    names = {}
    for y, start, end, number in runs:
        labels[y, start:end] = names.setdefault(root(number), len(names) + 1)
    return labels, len(names)


def follow_lines(scores: np.ndarray, image: Image.Image, inside: np.ndarray) -> np.ndarray:
    """Let the drawing's lines bound the regions: each area enclosed by lines gets one region.

    The region is the one the area's pixels resemble most, taken together. An area where that region
    wins few pixels of its own is left alone: it is usually several body parts joined through a break
    in an outline.
    """
    parts, labels = len(scores), scores.argmax(0)
    grey = np.asarray(image.convert("L"), dtype=np.int16)
    walls = np.zeros(grey.shape, dtype=bool)
    for axis in (0, 1):
        step = np.abs(np.diff(grey, axis=axis)) > 25
        for side in ((0, 1), (1, 0)):
            walls |= np.pad(step, [side if a == axis else (0, 0) for a in (0, 1)])
    cells, count = components(inside & ~walls)
    votes = np.bincount((cells * parts + labels).ravel(), minlength=(count + 1) * parts).reshape(count + 1, parts)
    size = votes.sum(axis=1)
    totals = np.stack([np.bincount(cells.ravel(), weights=s.ravel(), minlength=count + 1) for s in scores], axis=1)
    winner = totals.argmax(axis=1)
    clear = (votes[np.arange(count + 1), winner] >= min(0.2, 2.4 / parts) * size) & (size >= 12)
    clear[0] = False
    out = np.where(clear[cells], winner[cells], labels)

    # Paint the lines, and the specks between crossing lines, from the areas beside them.
    known = inside & (cells > 0) & (size[cells] >= 12)
    for _ in range(8):
        for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
            take = inside & ~known & np.roll(known, shift, axis)
            out = np.where(take, np.roll(out, shift, axis), out)
            known = known | take
    return out


def despeckle(labels: np.ndarray, inside: np.ndarray, smallest: int) -> np.ndarray:
    """Give islands of fewer than `smallest` pixels the region most common around them."""
    small, mask = labels[::2, ::2], inside[::2, ::2]  # half size is precise enough and four times quicker
    out = small.copy()
    seen = ~mask
    height, width = small.shape
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        seen[start] = True
        island, around = [start], []
        for y, x in island:  # the list grows as the island is explored
            for v, u in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if not (0 <= v < height and 0 <= u < width and mask[v, u]):
                    continue
                if small[v, u] != small[start]:
                    around.append(out[v, u])
                elif not seen[v, u]:
                    seen[v, u] = True
                    island.append((v, u))
        if around and len(island) < smallest // 4:
            rows, columns = zip(*island)
            out[rows, columns] = np.bincount(around).argmax()
    doubled = out.repeat(2, axis=0).repeat(2, axis=1)[: labels.shape[0], : labels.shape[1]]
    return np.where(inside, doubled, labels)


def kmeans(points: torch.Tensor, k: int, rounds: int = 30) -> torch.Tensor:
    """Cosine k-means with farthest-point seeding, so the same input always gives the same groups."""
    seeds = [int((points @ points.mean(0)).argmax())]
    while len(seeds) < k:
        seeds.append(int((points @ points[seeds].T).max(1).values.argmin()))
    centres = points[seeds]
    for _ in range(rounds):
        labels = (points @ centres.T).argmax(1)
        means = [points[labels == i].mean(0) if (labels == i).any() else centres[i] for i in range(k)]
        updated = torch.nn.functional.normalize(torch.stack(means), dim=1)
        if torch.allclose(updated, centres):
            break
        centres = updated
    return centres


PALETTE = np.array(
    [[230, 25, 75], [60, 180, 75], [0, 130, 200], [245, 130, 48], [145, 30, 180], [70, 200, 220],
     [240, 50, 230], [170, 190, 30], [0, 128, 128], [170, 110, 40], [128, 0, 0], [0, 0, 128]],
    dtype=np.float32,
)
MAX_PARTS = 48
# Beyond the hand-picked colours, step round the hue wheel and alternate the brightness.
PALETTE = np.vstack([PALETTE, np.array(
    [colorsys.hsv_to_rgb(i * 0.618 % 1, (0.9, 0.55, 0.9)[i % 3], (0.95, 0.95, 0.55)[i % 3]) for i in range(MAX_PARTS - len(PALETTE))],
    dtype=np.float32,
) * 255])


class Matcher:
    def __init__(self, model_id: str, device: str = "cpu"):
        self.model = AutoModel.from_pretrained(model_id).to(device)
        self.model.eval()
        self.device = device
        self.model_id = model_id
        # ConvNeXt has no patch size: its last feature map has one cell per 32 x 32 pixels.
        self.patch = 32 if self.model.config.model_type == "dinov3_convnext" else self.model.config.patch_size
        self.skip = 1 + getattr(self.model.config, "num_register_tokens", 0)  # CLS + registers

    def prepare(self, data: bytes, size: int, crop: bool = True):
        """Decode, pad to a square and resize so the side is a whole number of patches."""
        image = render(data, crop)
        side = round(size / self.patch) * self.patch
        return ImageOps.pad(image, (side, side), Image.BICUBIC, color=image.getpixel((0, 0)))

    def foreground(self, image: Image.Image) -> torch.Tensor:
        """True for patches on the drawing."""
        inside = silhouette(image)
        grid = image.width // self.patch
        cells = inside.reshape(grid, self.patch, grid, self.patch).mean(axis=(1, 3))
        keep = torch.from_numpy(cells > 0.15).flatten()
        return keep if keep.any() else torch.ones_like(keep)

    def on_lines(self, image: Image.Image):
        """Patches holding a line or edge, and for each the edge pixel nearest its centre."""
        grey = np.asarray(image.convert("L"), dtype=np.int16)
        edge = np.zeros(grey.shape, dtype=bool)
        for axis in (0, 1):
            step = np.abs(np.diff(grey, axis=axis)) > 25
            edge |= np.pad(step, [(0, 1) if a == axis else (0, 0) for a in (0, 1)])
        grid, patch = image.width // self.patch, self.patch
        keep, points = torch.zeros(grid * grid, dtype=torch.bool), {}
        for index in range(grid * grid):
            row, column = divmod(index, grid)
            ys, xs = np.nonzero(edge[row * patch : (row + 1) * patch, column * patch : (column + 1) * patch])
            if len(xs) < 3:  # empty, or only a stray pixel or two
                continue
            nearest = ((xs - patch / 2) ** 2 + (ys - patch / 2) ** 2).argmin()
            keep[index] = True
            points[index] = [(column * patch + xs[nearest] + 0.5) / image.width, (row * patch + ys[nearest] + 0.5) / image.height]
        return keep, points

    @torch.inference_mode()
    def features(self, image: Image.Image):
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        tokens = self.model(pixel_values=((pixels - MEAN) / STD)[None].to(self.device)).last_hidden_state[0].cpu()
        normalise = torch.nn.functional.normalize
        return normalise(tokens[0], dim=0), normalise(tokens[self.skip :], dim=1)

    def match(self, data_a: bytes, data_b: bytes, size: int = 448, lines_only: bool = False, all_matches: bool = False, crop: bool = True, parts: int = 0) -> dict:
        """With parts, also group both images into shared regions and flag matches that stay inside one."""
        images = [self.prepare(data, size, crop) for data in (data_a, data_b)]
        started = time.perf_counter()
        (cls_a, patches_a), (cls_b, patches_b) = [self.features(image) for image in images]
        inference = time.perf_counter() - started

        grid = images[0].width // self.patch

        def centre(index: int):
            row, column = divmod(index, grid)
            return [(column + 0.5) / grid, (row + 0.5) / grid]

        if lines_only:
            (keep_a, points_a), (keep_b, points_b) = [self.on_lines(image) for image in images]
            if not (keep_a.any() and keep_b.any()):
                raise ValueError("no lines found in one of the images")
        else:
            keep_a, keep_b = [self.foreground(image) for image in images]
            points_a = points_b = {i: centre(i) for i in range(grid * grid)}
        index_a, index_b = keep_a.nonzero().flatten(), keep_b.nonzero().flatten()
        sim = patches_a[index_a] @ patches_b[index_b].T
        best_b, best_a = sim.argmax(1), sim.argmax(0)
        mutual = (best_a[best_b] == torch.arange(len(index_a))).nonzero().flatten()
        chosen = torch.arange(len(index_a)) if all_matches else mutual
        matches = [
            {"a": points_a[int(index_a[i])], "b": points_b[int(index_b[best_b[i]])], "score": round(float(sim[i, best_b[i]]), 3)}
            for i in chosen.tolist()
        ]
        matches.sort(key=lambda m: -m["score"])
        extra = {}
        if parts:
            labels, overlays, described = self.regions(images, [patches_a, patches_b], parts)
            side = images[0].width
            for match in matches:
                region_a, region_b = [labels[i][int(match[key][1] * side), int(match[key][0] * side)] for i, key in enumerate("ab")]
                match["same"] = bool(region_a == region_b)
            extra = {"regions": overlays, "parts": described}
        return extra | {
            "grid": grid,
            "image_similarity": round(float(cls_a @ cls_b), 3),
            "inference_seconds": round(inference, 3),
            "matches": matches,
            "mutual_matches": len(mutual),
            "images": images,
        }

    def regions(self, images: list, patches: list, parts: int, lines_only: bool = False):
        """Cluster the patches of all images together: per-pixel region numbers, pictures and sizes."""
        keep = [self.foreground(image) for image in images]
        points = torch.cat([p[k] for p, k in zip(patches, keep)])
        parts = min(parts, len(points))
        centres = kmeans(points, parts)

        grid = images[0].width // self.patch
        side = images[0].width
        # Number the groups from top to bottom, so colours roughly agree between models.
        rows = torch.cat([k.nonzero().flatten() // grid for k in keep]).float()
        labels = (points @ centres.T).argmax(1)
        height = [float(rows[labels == i].mean()) if (labels == i).any() else float(grid) for i in range(parts)]
        centres = centres[sorted(range(parts), key=height.__getitem__)]

        labels_per_image, overlays, counts = [], [], np.zeros(parts)
        for image, tokens in zip(images, patches):
            scores = (tokens @ centres.T).T.reshape(1, parts, grid, grid)
            scores = torch.nn.functional.interpolate(scores, size=(side, side), mode="bilinear", align_corners=False)
            inside = silhouette(image)
            # Islands under this many patches are noise; the limit shrinks when many regions are asked for.
            smallest = int(max(1.5, 36 / parts) * min(self.patch, 16) ** 2)
            pixel_labels = follow_lines(scores[0].numpy(), image, inside)
            pixel_labels = despeckle(pixel_labels, inside, smallest)
            labels_per_image.append(pixel_labels)
            pixels = np.asarray(image, dtype=np.float32)
            grey = pixels.mean(axis=2, keepdims=True)
            if lines_only:
                inside = inside & (grey[..., 0] < 200)
                painted = PALETTE[pixel_labels]
            else:  # tint the region and keep the drawing visible through it
                painted = PALETTE[pixel_labels] * (0.35 + 0.65 * grey / 255)
            out = np.where(inside[..., None], painted, pixels)
            overlays.append(Image.fromarray(out.clip(0, 255).astype(np.uint8)))
            counts += np.bincount(pixel_labels[inside], minlength=parts)
        total = max(counts.sum(), 1)
        described = [{"colour": "#%02x%02x%02x" % tuple(int(c) for c in PALETTE[i]), "share": round(float(counts[i] / total), 3)} for i in range(parts)]
        return labels_per_image, overlays, described

    def segment(self, datas: list, size: int = 448, parts: int = 6, lines_only: bool = False, crop: bool = True) -> dict:
        """Group the drawing's patches by feature similarity; groups are shared by all the images."""
        images = [self.prepare(data, size, crop) for data in datas]
        started = time.perf_counter()
        patches = [self.features(image)[1] for image in images]
        inference = time.perf_counter() - started

        _, overlays, described = self.regions(images, patches, parts, lines_only)
        return {
            "grid": images[0].width // self.patch,
            "inference_seconds": round(inference, 3),
            "parts": described,
            "images": overlays,
            "inputs": images,
        }
