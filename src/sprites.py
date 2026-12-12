"""Read the sprite catalog and decode the pixel grid of the 768 px LoRA."""

import csv
import os
from functools import lru_cache
from io import BytesIO, TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
FUSION_ARCHIVE = Path(os.environ.get("POKEFUSION_ARCHIVE", ROOT / "dataset" / "fusoes.zip"))
BALANCED_WEIGHTS = ROOT / "models" / "fusion-10k.safetensors"
FUSION_WEIGHTS = ROOT / "models" / "fusion-pilot.safetensors"
ARCHIVE = ROOT / "dataset" / "images.zip"
GEN5 = ROOT / "dataset" / "gen5"
DESIGNS = ("Blend", "A head", "B head", "Remix")
SIZE = 96
MODEL_SIZE = SIZE * 8


@lru_cache(maxsize=1)
def catalog() -> dict[str, str]:
    with (ROOT / "dataset" / "pokemon_full.csv").open(encoding="utf-8", newline="") as file:
        names = {row["filepath"]: row["english_name"] for row in csv.DictReader(file)}

    with ZipFile(ARCHIVE) as archive:
        return {
            names.get(Path(path).name, Path(path).stem): path
            for path in sorted(archive.namelist())
            if path.endswith(".png")
        }


@lru_cache(maxsize=16)
def reference_fusions(first: str, second: str) -> list[tuple[str, str, str, bytes]]:
    """Read both directions of a pair without unpacking the local archive."""
    pairs = {(first, second), (second, first)}
    with ZipFile(FUSION_ARCHIVE) as archive, archive.open("index.csv") as index:
        matches = [
            (row["head"], row["body"], row["artist"], archive.read(row["file"]))
            for row in csv.DictReader(TextIOWrapper(index, encoding="utf-8-sig"))
            if (row["head"], row["body"]) in pairs
        ]
    return sorted(matches, key=lambda match: match[0] != first)


def load_sprite(name: str) -> Image.Image:
    path = catalog()[name]
    reference = GEN5 / Path(path).name
    try:
        sprite = Image.open(reference).convert("RGBA")
    except OSError:  # Missing or damaged optional reference.
        with ZipFile(ARCHIVE) as archive:
            return Image.open(BytesIO(archive.read(path))).convert("RGB")

    # Normalize the occupied area so a small parent still shapes the fusion.
    sprite = ImageOps.contain(sprite.crop(sprite.getbbox()), (76, 76), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (SIZE, SIZE), "white")
    canvas.paste(sprite, ((SIZE - sprite.width) // 2, (SIZE - sprite.height) // 2), sprite)
    return canvas


def render_sprite(image: Image.Image) -> Image.Image:
    """Keep the original grid alignment, including the thin internal outlines."""
    if image.size != (MODEL_SIZE, MODEL_SIZE):
        raise ValueError(f"Expected a {MODEL_SIZE} × {MODEL_SIZE} model output.")
    blocks = np.asarray(image.convert("RGB")).reshape(SIZE, 8, SIZE, 8, 3)
    # The outer pixels of each 8 × 8 block often bleed into neighboring colors.
    rgb = np.median(blocks[:, 2:6, :, 2:6], axis=(1, 3)).astype(np.uint8)

    # Ignore tiny disconnected specks. Keep white eyes enclosed by an outline.
    labels, _ = ndimage.label(rgb.min(axis=2) < 224, np.ones((3, 3)))
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    mask = ndimage.binary_fill_holes(areas[labels] >= max(5, areas.max() * 0.008))
    if mask.sum() < 64 or mask.mean() > 0.85:
        raise ValueError("No distinct sprite found. Try another seed.")

    # Darken gaps in the one-pixel silhouette without thickening the contour.
    edge = mask & ~ndimage.binary_erosion(mask)
    light = edge & (rgb.max(axis=2) > 125)
    rgb[light] = rgb[light] * 0.36 + [10, 8, 18]
    rgb[~mask] = [26, 22, 32]
    sprite = Image.fromarray(rgb).quantize(24, dither=Image.Dither.NONE).convert("RGBA")
    sprite.putalpha(Image.fromarray(mask.astype("uint8") * 255))
    return sprite
