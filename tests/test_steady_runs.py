"""Consecutive areas with nearly the same crop are one steady shot (owner, 2026-12-03) (no ffmpeg).

1. Three areas whose crops differ by a pixel or two: all three take the first area's crop exactly, push in toward every
   ring of the three, and only the first starts zoomed out (the others start already pushed in).
2. Crops further apart than STEADY_CROP_TOLERANCE are left as they are (each cuts and pushes in on its own).
3. A run is broken by a pan, or by an area with the push-in turned off next to one with it on.
4. The steady push-in is a constant zoom from the first frame; the normal one starts at 1.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import assemble as asm  # noqa: E402

CROP = (100, 0, 662, 1000)


def hold(crop, name):
    return {"kind": "hold", "crop": crop, "highlights": [{"x": 200, "y": 100, "width": 50, "height": 20, "name": name}]}


def shifted(crop, dx):
    return (crop[0] + dx, crop[1], crop[2] + dx, crop[3])


class SteadyRuns(unittest.TestCase):
    def test_nearly_same_crops_become_one_steady_shot(self):
        segments = [hold(CROP, "a"), hold(shifted(CROP, 1), "b"), hold(shifted(CROP, -2), "c")]
        marked = asm.mark_steady_runs(segments, [True, True, True])
        self.assertEqual([m["crop"] for m in marked], [CROP, CROP, CROP])
        self.assertEqual([m["starts_pushed_in"] for m in marked], [False, True, True])
        every_ring = [h["name"] for h in marked[0]["steady_focus_highlights"]]
        self.assertEqual(every_ring, ["a", "b", "c"])
        self.assertEqual([h["name"] for h in marked[2]["highlights"]], ["c"], "each area keeps its own rings")

    def test_crops_further_apart_are_left_alone(self):
        far = round((CROP[2] - CROP[0]) * asm.STEADY_CROP_TOLERANCE) + 5
        segments = [hold(CROP, "a"), hold(shifted(CROP, far), "b")]
        marked = asm.mark_steady_runs(segments, [True, True])
        self.assertEqual(marked, segments)

    def test_a_pan_or_a_different_zoom_breaks_the_run(self):
        pan = {"kind": "pan", "pan": ("x", 500, 1000, 0, 100, 0), "highlight": {}}
        marked = asm.mark_steady_runs([hold(CROP, "a"), pan, hold(CROP, "b")], [True, True, True])
        self.assertNotIn("starts_pushed_in", marked[2])
        marked = asm.mark_steady_runs([hold(CROP, "a"), hold(CROP, "b")], [True, False])
        self.assertNotIn("starts_pushed_in", marked[1])

    def test_a_steady_continuation_is_already_pushed_in(self):
        steady = asm.zoompan_filter(1000, 90, 30, True, 2.0, (0.5, 0.5), starts_pushed_in=True)
        self.assertIn(f"z='{asm.PUSH_ZOOM_TARGET}'", steady)
        normal = asm.zoompan_filter(1000, 90, 30, True, 2.0, (0.5, 0.5))
        self.assertIn("if(lt(on,60),1,", normal)


if __name__ == "__main__":
    unittest.main()
