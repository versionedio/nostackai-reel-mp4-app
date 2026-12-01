"""A pan the screenshot cannot fit is held still instead of rendered frozen (no ffmpeg).

Ported from the old local renderer (nostackai-services, reels/assemble.py), where a Ken Burns pan on a wide, short
highlight came out frozen: when the pan's fixed axis already spans the whole screenshot, its zoom-out cannot fit, the
shrink-to-fit pulls the window back to the whole image and nothing moves. Below MIN_PAN_SHRINK_TO_ATTEMPT the beat
is a static hold.

1. _pan_source_geometry: the shrink the render would apply (1.0 when the sweep fits).
2. _pan_is_usable: false for a pan that would collapse, true for one with room.
3. _build_segment_for_group: a collapsing pan becomes a hold; a pan with room stays a pan.
"""
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import assemble as asm  # noqa: E402

# An x-pan whose window is the screenshot's full height: the 1.3x zoom-out cannot fit vertically.
FULL_HEIGHT_PAN = ("x", 400, 500, 0.0, 600.0, 0.0)
SHOT_SHORT = (1000, 500)
# The same pan on a screenshot with room around it in both directions.
ROOMY_PAN = ("x", 400, 500, 200.0, 600.0, 500.0)
SHOT_ROOMY = (2000, 1500)


class PanGate(unittest.TestCase):
    def test_shrink_for_a_full_height_pan_is_below_the_floor(self):
        axis, w, h, start, end, fixed = FULL_HEIGHT_PAN
        shrink = asm._pan_source_geometry(SHOT_SHORT, axis, w, h, start, end, fixed, asm.PAN_ZOOM_OUT_FACTOR)[4]
        self.assertLess(shrink, asm.MIN_PAN_SHRINK_TO_ATTEMPT)

    def test_a_pan_with_room_needs_no_shrink(self):
        axis, w, h, start, end, fixed = ROOMY_PAN
        shrink = asm._pan_source_geometry(SHOT_ROOMY, axis, w, h, start, end, fixed, asm.PAN_ZOOM_OUT_FACTOR)[4]
        self.assertEqual(shrink, 1.0)

    def test_usable(self):
        self.assertFalse(asm._pan_is_usable(SHOT_SHORT, FULL_HEIGHT_PAN))
        self.assertTrue(asm._pan_is_usable(SHOT_ROOMY, ROOMY_PAN))


class SegmentChoice(unittest.TestCase):
    """_build_segment_for_group holds still when the pan it computed would collapse."""

    def _segment(self, shot_size, pan):
        original = asm.compute_focus_pan
        asm.compute_focus_pan = lambda *args, **kwargs: pan
        try:
            highlight = {"x": 0, "y": 0, "width": shot_size[0], "height": 40}
            return asm._build_segment_for_group(Image.new("RGB", shot_size), 9 / 16, [highlight])
        finally:
            asm.compute_focus_pan = original

    def test_collapsing_pan_becomes_a_hold(self):
        self.assertEqual(self._segment(SHOT_SHORT, FULL_HEIGHT_PAN)["kind"], "hold")

    def test_pan_with_room_stays_a_pan(self):
        self.assertEqual(self._segment(SHOT_ROOMY, ROOMY_PAN)["kind"], "pan")


if __name__ == "__main__":
    unittest.main()
