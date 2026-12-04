"""An area's minimum length (`minimumSeconds`, set on the Reeldesk editor's timeline) (no ffmpeg).

The area stays on screen at least that long; a longer narration still wins. Without one, the area stays at least
DEFAULT_MINIMUM_SECONDS (3 s); a set value replaces that default, shorter or longer. It lives on the group's first
highlight, or on the beat for a beat with no highlights, like zoomAt (resolve_group_zoom_at).

1. Read from the group's first highlight; the other members' values are ignored.
2. A beat with no highlights reads it from the beat.
3. Absent, zero, negative, text or true gives the default (3 s).
4. A set value below the default replaces it.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import assemble as asm  # noqa: E402


class MinimumSeconds(unittest.TestCase):
    def test_from_the_groups_first_highlight(self):
        group = [{"minimumSeconds": 8}, {"minimumSeconds": 20}]
        self.assertEqual(asm.resolve_group_minimum_seconds(group, {"minimumSeconds": 30}), 8.0)

    def test_a_beat_with_no_highlights_uses_the_beat(self):
        self.assertEqual(asm.resolve_group_minimum_seconds([], {"minimumSeconds": 6.5}), 6.5)

    def test_anything_but_a_positive_number_gives_the_default(self):
        for value in (None, 0, -3, "9", True):
            with self.subTest(value=value):
                holder = {} if value is None else {"minimumSeconds": value}
                self.assertEqual(asm.resolve_group_minimum_seconds([holder], {}), asm.DEFAULT_MINIMUM_SECONDS)
        self.assertEqual(asm.DEFAULT_MINIMUM_SECONDS, 3.0)

    def test_a_set_value_below_the_default_replaces_it(self):
        self.assertEqual(asm.resolve_group_minimum_seconds([{"minimumSeconds": 1.5}], {}), 1.5)


if __name__ == "__main__":
    unittest.main()
