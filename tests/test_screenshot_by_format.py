"""A beat can show its own image per format (owner, 2026-12-03: the opening cards have a tall layout for Shorts).

1. A beat naming an image for the format being rendered shows that image.
2. Any other format, or a beat naming none, shows its `screenshot`.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import assemble as asm  # noqa: E402

CARD = {"screenshot": "00a-flash.png", "screenshotByFormat": {"shorts": "00a-flash.shorts.png"}, "highlights": []}


class ScreenshotByFormat(unittest.TestCase):
    def test_a_format_with_its_own_image_shows_it(self):
        self.assertEqual(asm.resolve_beat_screenshot(CARD, "shorts"), "00a-flash.shorts.png")

    def test_other_formats_and_plain_beats_show_the_screenshot(self):
        self.assertEqual(asm.resolve_beat_screenshot(CARD, "youtube"), "00a-flash.png")
        self.assertEqual(asm.resolve_beat_screenshot({"screenshot": "01.png"}, "shorts"), "01.png")


if __name__ == "__main__":
    unittest.main()
