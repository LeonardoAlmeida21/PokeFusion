import unittest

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
