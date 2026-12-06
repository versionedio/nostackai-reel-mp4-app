"""An area with its own frame and a highlight too wide for it (assemble.py _area_pan_for_wide_highlight, area_pan_window,
pan_window_progress): the camera holds on the area, pans across the wide highlight only while it is on screen, then comes
back. editor.html mirrors these (areaPanForWideHighlight, panWindowProgress)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import assemble  # noqa: E402

SHOT = (2000, 1200)
ASPECT = 16 / 9
FRAME = {"x": 300, "y": 200, "width": 640, "height": 360}   # the area's own frame (16:9)
# A pan keeps the frame's shape, so its sweep must fit the screenshot at that shape: a highlight a little wider than the
# frame can be panned; one many times wider is refused by _pan_is_usable (held instead), with or without an area.


class AreaPan(unittest.TestCase):
    def test_a_wide_highlight_in_an_area_makes_an_area_pan_starting_on_the_frame(self):
        fits = {"x": 350, "y": 250, "width": 300, "height": 60}
        wide = {"x": 320, "y": 400, "width": 900, "height": 60, "startTime": 2.0, "duration": 3.0}
        seg = assemble._area_pan_for_wide_highlight(SHOT, ASPECT, [fits, wide], FRAME)
        self.assertEqual(seg["kind"], "pan")
        self.assertIs(seg["highlight"], wide)
        self.assertEqual(seg["highlights"], [fits, wide])
        axis, crop_w, crop_h, start, end, fixed = seg["pan"]
        self.assertEqual((axis, crop_w, crop_h, start, fixed), ("x", 640, 360, 300, 200))
        self.assertGreater(end, start)

    def test_every_highlight_fitting_stays_a_hold(self):
        a = {"x": 350, "y": 250, "width": 300, "height": 60}
        b = {"x": 350, "y": 400, "width": 200, "height": 60}
        self.assertIsNone(assemble._area_pan_for_wide_highlight(SHOT, ASPECT, [a, b], FRAME))

    def test_the_pan_moves_only_while_the_wide_highlight_shows_then_comes_back(self):
        wide = {"startTime": 2.0, "duration": 3.0, "fadeIn": 0.5}
        window = assemble.area_pan_window(10.0, wide)
        self.assertEqual(window, (2.0, 5.5, assemble.PAN_RETURN_SECONDS))
        at = lambda t: assemble.pan_window_progress(t, window, 10.0)  # noqa: E731
        self.assertEqual(at(1.0), 0.0)
        self.assertAlmostEqual(at(3.75), 0.5)
        self.assertEqual(at(5.5), 1.0)
        self.assertEqual(at(9.0), 0.0)

    def test_an_untimed_wide_highlight_pans_across_the_whole_area(self):
        self.assertIsNone(assemble.area_pan_window(10.0, {"x": 0}))
        self.assertAlmostEqual(assemble.pan_window_progress(5.0, None, 10.0), 0.5)

    def test_the_ffmpeg_expression_follows_the_same_shape(self):
        expr = assemble._pan_progress_expr(299, (60, 165, 24))
        self.assertIn("(on-60)/105", expr)
        self.assertIn("(on-165)/24", expr)
        self.assertEqual(assemble._pan_progress_expr(299, None), "(on/299)")


if __name__ == "__main__":
    unittest.main()
