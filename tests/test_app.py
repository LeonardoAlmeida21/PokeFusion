import unittest
from unittest.mock import Mock, patch

from PIL import Image

from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_parent_selection_without_models_or_api_key(self):
        app = AppTest.from_file("app.py", default_timeout=15).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.checkbox[0].value)
        app.selectbox[0].select("mr. rime").run()
        app.slider[0].set_value(75).run()
        self.assertEqual(app.selectbox[0].value, "mr. rime")
        self.assertEqual(app.slider[0].value, 75)
        self.assertFalse(app.exception)

    def test_compare_keeps_successful_designs_and_downloads(self):
        engine = Mock()
        sprite = Image.new("RGBA", (96, 96), "orange")
        engine.generate_fusion.side_effect = [sprite, ValueError("Image filtered."), sprite, sprite]
        module = Mock()
        module.PokemonGenerator.return_value = engine
        with patch.dict("sys.modules", {"src.image_gen": module}):
            app = AppTest.from_file("app.py", default_timeout=15).run()
            app.selectbox[2].select("Compare all")
            app.button[2].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(engine.generate_fusion.call_count, 4)
            self.assertEqual(list(app.session_state.result[0]), ["Blend", "B head", "Remix"])
            self.assertEqual(len(app.get("download_button")), 6)
