"""Read the bundled parents and render diffusion output on a small RGBA grid."""

import csv
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "dataset" / "images.zip"
SIZE = 96


@lru_cache(maxsize=1)
def catalog() -> dict[str, str]:
    with (ROOT / "dataset" / "pokemon_full.csv").open(encoding="utf-8", newline="") as file:
        names = {row["filepath"]: row["english_name"] for row in csv.DictReader(file)}

    # Some forms only have a sprite, with no Pokédex entry in the CSV.
    with ZipFile(ARCHIVE) as archive:
        return {
            names.get(Path(path).name, Path(path).stem): path
            for path in sorted(archive.namelist())
            if path.endswith(".png")
        }


def load_sprite(name: str) -> Image.Image:
    with ZipFile(ARCHIVE) as archive:
        data = archive.read(catalog()[name])
    return Image.open(BytesIO(data)).convert("RGB")


def render_sprite(image: Image.Image) -> Image.Image:
    """Remove the flat outer background while keeping white eyes and markings."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    background = np.median(border, axis=0)
    distance = np.max(np.abs(rgb - background), axis=2)
    # Flood from outside the canvas. Enclosed highlights stay opaque.
    mask = ndimage.binary_fill_holes(distance > 52)
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, count = ndimage.label(mask)
    if not count:
        raise ValueError("No visible sprite found. Try a different seed.")
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    mask = areas[labels] >= areas.max() * 0.01

    sprite = image.convert("RGBA")
    sprite.putalpha(Image.fromarray(mask.astype("uint8") * 255))
    sprite = ImageOps.contain(sprite.crop(sprite.getbbox()), (80, 80), Image.Resampling.BOX)
    alpha = sprite.getchannel("A").point(lambda x: 255 if x >= 128 else 0)
    colors = sprite.convert("RGB").quantize(24, dither=Image.Dither.NONE).convert("RGB")
    canvas = Image.new("RGBA", (SIZE, SIZE))
    offset = ((SIZE - sprite.width) // 2, (SIZE - sprite.height) // 2)
    canvas.paste(colors, offset, alpha)
    return canvas
