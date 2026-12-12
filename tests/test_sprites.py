import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image, ImageDraw

from src.sprites import ARCHIVE, ROOT, catalog, load_sprite, render_sprite


class SpriteTests(unittest.TestCase):
    def test_all_csv_names_and_archive_forms_are_selectable(self):
        names = catalog()
        with ZipFile(ARCHIVE) as archive:
            pngs = {path for path in archive.namelist() if path.endswith(".png")}
        self.assertEqual(set(names.values()), pngs)
        with (ROOT / "dataset/pokemon_full.csv").open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                self.assertEqual(names[row["english_name"]], "images/" + row["filepath"])
        self.assertEqual(names["mr. rime"], "images/mr-rime.png")

    def test_shiny_uses_a_different_image(self):
        self.assertNotEqual(load_sprite("umbreon").tobytes(), load_sprite("umbreon_shiny").tobytes())

    def test_transparent_border_and_white_eye(self):
        image = Image.new("RGB", (768, 768), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((64, 64, 703, 703), fill="purple", outline="black", width=8)
        draw.ellipse((320, 320, 447, 447), fill="white")
        draw.rectangle((0, 0, 8, 8), fill="black")  # stray pixels
        result = render_sprite(image)
        self.assertEqual(result.size, (96, 96))
        self.assertEqual(result.mode, "RGBA")
        self.assertEqual(result.getbbox(), (8, 8, 88, 88))
        self.assertEqual(result.getpixel((48, 48)), (255, 255, 255, 255))
        self.assertEqual(set(result.getchannel("A").getdata()), {0, 255})
        self.assertLessEqual(len(result.getcolors()), 25)

    def test_blank_image_is_rejected(self):
        with self.assertRaises(ValueError):
            render_sprite(Image.new("RGB", (768, 768), "white"))

    def test_bad_optional_reference_uses_the_archive(self):
        with TemporaryDirectory() as temp, patch("src.sprites.GEN5", Path(temp)):
            expected = load_sprite("pikachu")
            (Path(temp) / "pikachu.png").write_bytes(b"damaged")
            self.assertEqual(load_sprite("pikachu").tobytes(), expected.tobytes())

    def test_grid_is_not_rescaled_and_outline_is_one_pixel(self):
        image = Image.new("RGB", (768, 768), "white")
        ImageDraw.Draw(image).rectangle((160, 80, 399, 639), fill=(242, 165, 52))
        result = render_sprite(image)
        self.assertEqual(result.getbbox(), (20, 10, 50, 80))
        self.assertLess(result.getpixel((20, 30))[0], 125)
        self.assertEqual(result.getpixel((21, 30)), (242, 165, 52, 255))
