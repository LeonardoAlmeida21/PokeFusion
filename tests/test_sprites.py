import csv
import unittest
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
        image = Image.new("RGB", (512, 512), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((50, 80, 450, 480), fill="purple", outline="black", width=8)
        draw.ellipse((200, 230, 300, 330), fill="white")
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
            render_sprite(Image.new("RGB", (512, 512), "white"))
