import os
import unittest
from io import BytesIO
from unittest.mock import Mock, patch

from PIL import Image

from streamlit import cache_resource
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def setUp(self):
        cache_resource.clear()
        weights = patch("src.sprites.BALANCED_WEIGHTS")
        self.balanced = weights.start()
        self.balanced.is_file.return_value = False
        self.addCleanup(weights.stop)
        local = patch.dict(os.environ, {"POKEFUSION_LOCAL_CATALOG": "0"})
        local.start()
        self.addCleanup(local.stop)

    @patch("src.sprites.FUSION_WEIGHTS")
    def test_parent_selection_without_models_or_api_key(self, weights):
        weights.is_file.return_value = False
        app = AppTest.from_file("app.py", default_timeout=15).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.checkbox[-1].value)
        self.assertEqual(len(app.radio), 0)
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

    def test_compare_models_changes_only_fusion_adapter(self):
        module = Mock()
        engine = module.PokemonGenerator.return_value
        engine.generate_fusion.return_value = Image.new("RGBA", (96, 96), "teal")
        with patch.dict("sys.modules", {"src.image_gen": module}), patch("src.sprites.FUSION_WEIGHTS") as weights:
            weights.is_file.return_value = True
            app = AppTest.from_file("app.py", default_timeout=15).run()
            app.radio[0].set_value("Compare A/B").run()
            app.button[2].click().run()
            self.assertFalse(app.exception)
            a, b = engine.generate_fusion.call_args_list
            self.assertEqual(a.args, b.args)
            self.assertEqual(a.kwargs, {"use_fusions": False})
            self.assertEqual(b.kwargs, {"use_fusions": True})
            self.assertEqual(len(app.get("download_button")), 4)

    def test_references_are_optional_and_keep_both_credits(self):
        with patch("src.sprites.FUSION_ARCHIVE") as archive, patch("src.sprites.reference_fusions") as read:
            archive.is_file.return_value = True
            app = AppTest.from_file("app.py", default_timeout=15).run()
            read.assert_not_called()
            image = BytesIO()
            Image.new("RGBA", (96, 96), "orange").save(image, format="PNG")
            read.return_value = [
                ("charmander", "piplup", "Alice", image.getvalue()),
                ("piplup", "charmander", "Bob", image.getvalue()),
            ]
            app.toggle[0].set_value(True).run()
            self.assertFalse(app.exception)
            read.assert_called_once_with("charmander", "piplup")
            self.assertEqual([x.value for x in app.text], ["Artist · Alice", "Artist · Bob"])
            self.assertEqual(len(app.get("download_button")), 2)

    def test_local_catalog_and_custom_description(self):
        module = Mock()
        engine = module.PokemonGenerator.return_value
        engine.generate_fusion.return_value = Image.new("RGBA", (96, 96), "teal")
        self.balanced.is_file.return_value = True
        os.environ["POKEFUSION_LOCAL_CATALOG"] = "1"
        with patch.dict("sys.modules", {"src.image_gen": module}):
            app = AppTest.from_file("app.py", default_timeout=15).run()
            app.radio[-1].set_value("Compare A/B").run()
            app.checkbox(key="visual").check().run()
            app.button[2].click().run()
            self.assertFalse(app.exception)
            a, b = engine.generate_fusion.call_args_list
            self.assertEqual(a.args, b.args)
            for call in (a, b):
                self.assertTrue(call.kwargs["local_catalog"])
                self.assertTrue(call.kwargs["balanced"])
                self.assertEqual(call.kwargs["visual_strength"], 0.45)
            app.text_input[0].set_value("blue tail").run()
            app.button[2].click().run()
            self.assertFalse(app.exception)
            self.assertNotIn("local_catalog", engine.generate_fusion.call_args.kwargs)

    def test_compare_four_keeps_prompt_and_seed(self):
        module = Mock()
        engine = module.PokemonGenerator.return_value
        engine.generate_fusion.return_value = Image.new("RGBA", (96, 96), "teal")
        self.balanced.is_file.return_value = True
        with patch.dict("sys.modules", {"src.image_gen": module}):
            app = AppTest.from_file("app.py", default_timeout=15).run()
            app.radio[-1].set_value("Compare A–D").run()
            app.button[2].click().run()
            self.assertFalse(app.exception)
            calls = engine.generate_fusion.call_args_list
            self.assertEqual(len({call.args for call in calls}), 1)
            self.assertTrue(all(call.kwargs["balanced"] for call in calls))
            self.assertEqual(
                [(c.kwargs["use_fusions"], c.kwargs["visual_strength"]) for c in calls],
                [(False, 0.0), (True, 0.0), (True, 0.45), (False, 0.45)],
            )
            self.assertEqual(len(app.get("download_button")), 8)
