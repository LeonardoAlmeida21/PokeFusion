import unittest
from types import SimpleNamespace

import torch

from src.image_gen import catalog_mode, fusion_prompt, head_bias


class GeneratorTests(unittest.TestCase):
    def test_checker_restored_after_error(self):
        checker = object()
        pipe = SimpleNamespace(safety_checker=checker)
        with self.assertRaises(RuntimeError):
            with catalog_mode(pipe, True, ""):
                self.assertIsNone(pipe.safety_checker)
                raise RuntimeError("interrupted")
        self.assertIs(pipe.safety_checker, checker)
        for enabled, text in [(False, ""), (True, "purple eyes")]:
            with catalog_mode(pipe, enabled, text):
                self.assertIs(pipe.safety_checker, checker)

    def test_swapping_head_changes_conditioning(self):
        prompt = fusion_prompt("pikachu", "charizard", "B head", True)
        self.assertTrue(prompt.startswith("charizard head, pikachu body,"))
        a = head_bias(96, "A head", "cpu")
        b = head_bias(96, "B head", "cpu")
        self.assertLess(a[0, 0].item(), 0)
        self.assertTrue(torch.equal(a, -b))
