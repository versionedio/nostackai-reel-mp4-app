"""The background music: how loud it is under the voice, and what it leaves alone."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import background_music as bm  # noqa: E402

RATE = bm.SAMPLE_RATE


def voice(seconds, loudness=0.2, pause_after=0.0):
    t = np.arange(int(seconds * RATE)) / RATE
    return np.concatenate([loudness * np.sin(2 * np.pi * 220 * t), np.zeros(int(pause_after * RATE))])


def db(a, b):
    return 20 * np.log10(np.sqrt(np.mean(a ** 2)) / b)


class MusicLevel(unittest.TestCase):
    def test_very_light_is_the_default_and_28_db_under_the_voice(self):
        self.assertEqual(bm.DEFAULT_MUSIC_LEVEL, "very-light")
        self.assertEqual(bm.MUSIC_DB_UNDER_VOICE["very-light"], 28)

    def test_the_music_follows_the_voice_so_every_video_sounds_the_same(self):
        for loudness in (0.05, 0.2, 0.6):
            spoken = voice(12, loudness)
            self.assertAlmostEqual(db(bm.music_under_voice(spoken, 28), bm.voice_level(spoken)), -28, places=1)

    def test_long_pauses_do_not_make_the_music_quieter(self):
        self.assertAlmostEqual(bm.voice_level(voice(5)), bm.voice_level(voice(5, pause_after=20)), places=3)

    def test_it_lasts_as_long_as_the_video_and_fades_at_both_ends(self):
        for seconds in (3, 13, 61):
            music = bm.make_music(seconds * RATE)
            self.assertEqual(len(music), seconds * RATE)
            edge = RATE // 20
            self.assertLess(np.abs(music[:edge]).max(), 0.3)
            self.assertLess(np.abs(music[-edge:]).max(), 0.3)

    def test_no_voice_no_music(self):
        self.assertIsNone(bm.music_under_voice(np.zeros(RATE), 28))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg is not installed")
class MusicInAVideo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.video = Path(self.tmp.name) / "v.mp4"
        # Four seconds of voice, then four seconds of pause: the pause is where the music can be measured.
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=gray:s=320x180:d=8:r=30",
                        "-f", "lavfi", "-i", "aevalsrc='0.3*sin(2*PI*220*t)*lt(t,4)':d=8:s=44100",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(self.video)], check=True)

    def frames(self):
        return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(self.video), "-map", "0:v", "-c", "copy", "-f", "md5", "-"],
                              capture_output=True, text=True, check=True).stdout

    def test_the_music_is_heard_in_the_pause_and_the_voice_and_picture_stay(self):
        before, picture = bm.read_audio(self.video), self.frames()
        self.assertTrue(bm.add_background_music(self.video, "very-light"))
        after = bm.read_audio(self.video)
        self.assertEqual(self.frames(), picture)
        self.assertAlmostEqual(len(after) / RATE, len(before) / RATE, delta=0.1)
        self.assertAlmostEqual(bm.voice_level(after[RATE:3 * RATE]), bm.voice_level(before[RATE:3 * RATE]), delta=0.01)
        pause = after[int(4.5 * RATE):6 * RATE]
        self.assertAlmostEqual(db(pause, bm.voice_level(before)), -28, delta=4)
        self.assertEqual([p.name for p in self.video.parent.iterdir()], ["v.mp4"])

    def test_off_leaves_the_file_alone(self):
        before = self.video.read_bytes()
        self.assertFalse(bm.add_background_music(self.video, "off"))
        self.assertEqual(self.video.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
