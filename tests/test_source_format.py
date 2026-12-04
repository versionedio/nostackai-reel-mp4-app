"""Shorts is the source format; YouTube is derived from it (owner, 2026-12-03) (no ffmpeg).

1. The areas come from Shorts in every format: two highlights side by side that YouTube's wider frame could hold
   together stay two areas when rendering YouTube, as they are in Shorts, so both say the same lines.
2. A YouTube area with no crop of its own keeps YouTube's own size for its highlights and is centred where the Shorts
   crop is centred: moving the Shorts crop moves the YouTube frame.
3. It is moved only as far as needed to keep the highlights in view, and stays inside the screenshot.
4. An area with its own YouTube crop (shared by every member) keeps it.
5. A beat with no highlights: centred where its Shorts crop is, unless it has its own YouTube crop.
6. Rendering Shorts is unchanged by any of this.
"""
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import assemble as asm  # noqa: E402

SHOT = Image.new("RGB", (2000, 1000))
SIDE_BY_SIDE = [
    {"x": 500, "y": 400, "width": 200, "height": 60, "narration": "First line."},
    {"x": 1000, "y": 400, "width": 200, "height": 60, "narration": "Second line."},
]
YOUTUBE_ASPECT = 16 / 9


def contains(outer, inner):
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


class RenderingFormat:
    """Sets the format being rendered for one test, as main() does."""

    def __init__(self, fmt):
        self.fmt = fmt

    def __enter__(self):
        self.before = asm.CURRENT_FORMAT
        asm.CURRENT_FORMAT = self.fmt

    def __exit__(self, *exc):
        asm.CURRENT_FORMAT = self.before


def plan(fmt, highlights, beat=None):
    with RenderingFormat(fmt):
        return asm.plan_beat_segments(SHOT, asm.BeatFraming.for_beat({"screenshot": "shot.png", **(beat or {})}, captions=False), highlights)


class SourceFormat(unittest.TestCase):
    def test_youtube_uses_the_shorts_areas(self):
        youtube_alone = asm.group_highlights(SHOT.size, asm.content_aspect("youtube", False), SIDE_BY_SIDE)
        self.assertEqual(len(youtube_alone), 1, "the case only proves something if YouTube alone would merge them")
        self.assertEqual(len(plan("shorts", SIDE_BY_SIDE)), 2)
        self.assertEqual(len(plan("youtube", SIDE_BY_SIDE)), 2)

    def test_a_derived_crop_follows_the_shorts_crop_at_youtube_size(self):
        highlight = dict(SIDE_BY_SIDE[0])
        default_youtube = plan("youtube", [highlight])[0]["crop"]
        shorts_crop = {"x": 300, "y": 0, "width": 562, "height": 1000}  # placed by hand, left of the default
        moved = plan("youtube", [dict(highlight, crop={"shorts": shorts_crop})])[0]["crop"]
        size = lambda c: (c[2] - c[0], c[3] - c[1])
        self.assertEqual(size(moved), size(default_youtube))
        self.assertAlmostEqual(size(moved)[0] / size(moved)[1], YOUTUBE_ASPECT, places=2)
        self.assertLess(moved[0], default_youtube[0], "the YouTube frame moved left with the Shorts crop")
        self.assertTrue(contains(moved, (500, 400, 700, 460)), moved)

    def test_a_derived_crop_keeps_the_highlights_in_view(self):
        far_left = (0, 0, 300, 1000)  # centred far from the highlight
        crop = asm.derive_crop_from_source_crop(far_left, YOUTUBE_ASPECT, SHOT.size, SIDE_BY_SIDE[1])
        self.assertTrue(contains(crop, (1000, 400, 1200, 460)), crop)
        self.assertGreaterEqual(crop[0], 0)

    def test_an_area_with_its_own_youtube_crop_keeps_it(self):
        own = {"x": 10, "y": 20, "width": 1600, "height": 900}
        highlights = [dict(h, crop={"youtube": own}) for h in SIDE_BY_SIDE[:1]]
        segment = plan("youtube", highlights)[0]
        self.assertEqual(segment, {"kind": "hold", "crop": (10, 20, 1610, 920), "highlights": highlights})

    def test_a_beat_with_no_highlights_follows_its_shorts_crop(self):
        beat = {"crop": {"shorts": {"x": 1200, "y": 100, "width": 450, "height": 800}}}
        crop = plan("youtube", [], beat)[0]["crop"]
        self.assertAlmostEqual((crop[0] + crop[2]) / 2, min(1425, 2000 - (crop[2] - crop[0]) / 2), delta=1)
        own = {"crop": {"shorts": beat["crop"]["shorts"], "youtube": {"x": 0, "y": 0, "width": 1600, "height": 900}}}
        self.assertEqual(plan("youtube", [], own)[0]["crop"], (0, 0, 1600, 900))

    def test_shorts_is_framed_as_before(self):
        own = {"x": 600, "y": 100, "width": 450, "height": 800}
        highlights = [dict(SIDE_BY_SIDE[0], crop={"shorts": own, "youtube": {"x": 0, "y": 0, "width": 1600, "height": 900}})]
        self.assertEqual(plan("shorts", highlights)[0]["crop"], (600, 100, 1050, 900))


if __name__ == "__main__":
    unittest.main()
