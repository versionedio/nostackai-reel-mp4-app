"""assemble.py with --engine saved, for real: a tiny project, real ffmpeg, no TTS and no network.
Skipped when ffmpeg is not installed."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import render_video as rv  # noqa: E402
from background_music import SAMPLE_RATE, read_audio  # noqa: E402

LINES = ["The first beat.", "The second beat, a little longer."]


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg is not installed")
class SavedAudioRender(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Path(self.tmp.name) / "v1"
        self.project.mkdir()
        transcript = []
        for i, line in enumerate(LINES, start=1):
            Image.new("RGB", (1600, 1000), (240, 240 - i * 40, 240)).save(self.project / f"beat-{i}.png")
            transcript.append({"screenshot": f"beat-{i}.png",
                               "highlights": [{"x": 200, "y": 200, "width": 600, "height": 300, "narration": line}]})
        (self.project / "transcript.json").write_text(json.dumps(transcript))

    def tearDown(self):
        self.tmp.cleanup()

    def tone(self, line, seconds=1.5):
        target = self.project / rv.upload_identity_name(line, ".wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                        str(target)], check=True)

    def test_renders_every_format_from_saved_audio_only(self):
        for line in LINES:
            self.tone(line)
        outputs = rv.render_formats(self.project, ["youtube", "shorts"])
        self.assertEqual([fmt for fmt, _ in outputs], ["youtube", "shorts"])
        for fmt, path in outputs:
            self.assertTrue(path.exists(), fmt)
            duration = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                             "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout)
            self.assertGreater(duration, 2.5, fmt)

    def test_a_line_without_saved_audio_stops_the_render(self):
        self.tone(LINES[0])
        with self.assertRaises(rv.RenderError) as err:
            rv.render_formats(self.project, ["youtube"])
        self.assertIn("No saved narration audio", str(err.exception))
        self.assertNotIn(LINES[1], str(err.exception))


    def test_a_beat_with_no_narration_renders_silent_for_its_minimum(self):
        # A silent beat (an opening card, a picture shown without words) needs no saved take: it lasts its minimum, 3 s.
        Image.new("RGB", (1600, 1000), (30, 30, 30)).save(self.project / "silent.png")
        transcript = json.loads((self.project / "transcript.json").read_text())
        transcript.insert(0, {"screenshot": "silent.png", "highlights": [{"x": 100, "y": 100, "width": 400, "height": 200, "narration": "  "}]})
        (self.project / "transcript.json").write_text(json.dumps(transcript))
        for line in LINES:
            self.tone(line)
        outputs = rv.render_formats(self.project, ["youtube"])
        duration = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "csv=p=0", str(outputs[0][1])], capture_output=True, text=True).stdout)
        self.assertGreater(duration, 2.5 + 3.0 - 0.5)
        # The music plays through the wordless opening too, quietly.
        opening = read_audio(outputs[0][1])[SAMPLE_RATE:2 * SAMPLE_RATE]
        self.assertGreater(abs(opening).max(), 0.0005)
        self.assertLess(abs(opening).max(), 0.1)

if __name__ == "__main__":
    unittest.main()
