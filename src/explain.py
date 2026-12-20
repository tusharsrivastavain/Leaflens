"""Local sensitivity experiment for one displayed prediction."""
import numpy as np
from PIL import ImageDraw, ImageFilter

from infer import IMG_SIZE

GRID = 4


def tile_box(index, size):
    row, col = divmod(index, GRID)
    w, h = size
    return (col * w // GRID, row * h // GRID,
            (col + 1) * w // GRID, (row + 1) * h // GRID)


def tile_scores(classifier, image, label):
    """Blur one tile at a time and track the original class, even if it loses."""
    model_input = image.convert("RGB").resize(IMG_SIZE)
    blurred = model_input.filter(ImageFilter.GaussianBlur(radius=9))
    scores = []
    for i in range(GRID ** 2):
        box = tile_box(i, IMG_SIZE)
        variant = model_input.copy()
        variant.paste(blurred.crop(box), box)
        scores.append(dict(classifier.predict(variant, top_k=len(classifier.labels)))[label])
    return scores


def sensitivity_map(image, baseline, scores):
    """Outline the largest drop. Avoid amplifying tiny changes to full brightness."""
    drops = np.maximum(0, baseline - np.asarray(scores))
    preview = image.convert("RGB")
    preview.thumbnail((840, 600))
    draw = ImageDraw.Draw(preview, "RGBA")
    best = int(drops.argmax())
    for i, drop in enumerate(drops):
        left, top, right, bottom = tile_box(i, preview.size)
        bounds = (left, top, right - 1, bottom - 1)
        alpha = round(155 * min(1, drop / 0.30))
        draw.rectangle(bounds, fill=(255, 112, 0, alpha))
        if i == best and drop >= 0.01:
            draw.rectangle(bounds, outline="black", width=4)
            draw.rectangle(bounds, outline="white", width=2)
    return preview
