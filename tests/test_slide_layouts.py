"""A slide has its own layout per format (owner, 2026-12-03: "re-lay out the + Add slide templates per format") (no ffmpeg).

1. A slide's text box shows its own position and text-overlay image in each format; a highlight without them is unchanged.
2. Areas are grouped as Shorts lays the boxes out, in every format: two boxes far apart in YouTube but on top of each other
   in Shorts are one area in YouTube too, shown at their YouTube positions.
3. A beat with its own image per format is framed on its own in YouTube, not where its Shorts crop is (that crop is on the
   tall picture); a beat showing one image in both formats still follows its Shorts crop.
"""
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import assemble as asm  # noqa: E402

SHOT = Image.new("RGB", (1600, 1000))
SLIDE = {"screenshot": "slide-a.png", "screenshotByFormat": {"shorts": "slide-a.shorts.png"}, "slide": {}}


def box(x, y, shorts_xy, name):
    return {"x": x, "y": y, "width": 100, "height": 40, "narration": name,
            "layoutByFormat": {"shorts": {"x": shorts_xy[0], "y": shorts_xy[1], "width": 100, "height": 40}},
            "textOverlayFileByFormat": {"shorts": f"{name}.shorts.png"}, "textOverlayFile": f"{name}.png"}


class RenderingFormat:
    def __init__(self, fmt):
        self.fmt = fmt

    def __enter__(self):
        self.before, asm.CURRENT_FORMAT = asm.CURRENT_FORMAT, self.fmt

    def __exit__(self, *exc):
        asm.CURRENT_FORMAT = self.before


def plan(fmt, beat, highlights):
    with RenderingFormat(fmt):
        return asm.plan_beat_segments(SHOT, asm.BeatFraming.for_beat(beat, captions=False), highlights)


class SlideLayouts(unittest.TestCase):
    def test_a_text_box_shows_its_own_position_and_overlay_per_format(self):
        h = box(100, 200, (30, 900), "title")
        shorts = asm.resolve_highlight_for_format(h, "shorts")
        self.assertEqual((shorts["x"], shorts["y"], shorts["textOverlayFile"]), (30, 900, "title.shorts.png"))
        self.assertIs(asm.resolve_highlight_for_format(h, "youtube"), h)
        plain = {"x": 1, "y": 2, "width": 3, "height": 4}
        self.assertIs(asm.resolve_highlight_for_format(plain, "shorts"), plain)

    def test_areas_follow_the_shorts_layout_in_every_format(self):
        far_apart_in_youtube = [box(0, 100, (300, 500), "a"), box(1500, 900, (300, 500), "b")]
        segments = plan("youtube", SLIDE, far_apart_in_youtube)
        self.assertEqual(len(segments), 1)
        self.assertEqual(sorted(h["x"] for h in segments[0]["highlights"]), [0, 1500], "shown at their YouTube positions")

    def test_a_beat_with_its_own_image_per_format_is_framed_on_its_own(self):
        shorts_crop = {"x": 0, "y": 0, "width": 300, "height": 533}
        own_image = dict(SLIDE, crop={"shorts": shorts_crop})
        default = plan("youtube", {"screenshot": "slide-a.png"}, [])[0]["crop"]
        self.assertEqual(plan("youtube", own_image, [])[0]["crop"], default)
        same_image = {"screenshot": "slide-a.png", "crop": {"shorts": shorts_crop}}
        self.assertNotEqual(plan("youtube", same_image, [])[0]["crop"], default, "one image: follows its Shorts crop")


if __name__ == "__main__":
    unittest.main()
