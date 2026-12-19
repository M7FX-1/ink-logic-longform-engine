#!/usr/bin/env python3
"""Unit tests for Phase 3 QA Gate 9 and Editorial Lint Gate."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

KIT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = KIT_ROOT / "scripts"
LEXICON_PATH = KIT_ROOT / "config" / "pronunciation_lexicon.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import editorial_lint  # noqa: E402
import qa_gate_9_lexicon_and_thumb as qa9  # noqa: E402


CLEAN_FULL_TRANSCRIPT = (
    "Aboard HMS Deptford, astronomer Nevil Maskelyne tested a timepiece built with "
    "lignum vitae bearings after sailing past Madeira. Years later, Lockheed engineers "
    "paired triethylborane, known as TEB, with Pratt and Whitney J58 engines."
)


def make_png(path: Path, size: tuple[int, int] = (1280, 720), color: tuple[int, int, int] = (20, 40, 80)) -> Path:
    img = Image.new("RGB", size, color=color)
    img.save(path, format="PNG")
    return path


def make_srt(path: Path, cues: list[tuple[int, str, str, str]]) -> Path:
    blocks = [f"{idx}\n{start} --> {end}\n{text}" for idx, start, end, text in cues]
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return path


def make_short_mp4(path: Path, duration_s: float) -> Path:
    """Create a tiny valid 9:16 MP4 with ffmpeg for ffprobe duration testing."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=black:s=180x320:d={duration_s}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


class TestLexiconConfig(unittest.TestCase):
    def test_preseeded_r4_005_and_r4_006_entries(self) -> None:
        raw = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
        entries = raw["entries"]
        expected = {
            "HMS Deptford": "H M S Det-furd",
            "Nevil Maskelyne": "Nev-ill Mass-kih-lin",
            "lignum vitae": "lig-num vye-tee",
            "Madeira": "Muh-deer-uh",
            "Lockheed": "Lock-heed",
            "triethylborane": "try-eth-ill-bore-ane",
            "TEB": "T-E-B",
            "Pratt and Whitney": "Pratt and Wit-nee",
        }
        for term, phonetic in expected.items():
            self.assertIn(term, entries, f"Missing lexicon term: {term}")
            self.assertEqual(entries[term]["phonetic"], phonetic)


class TestQAGate9(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self.tmp.name)
        self.valid_thumb = make_png(self.tmpdir / "thumb_valid.png", (1280, 720))
        self.clean_srt = make_srt(
            self.tmpdir / "clean.srt",
            [
                (7, "00:00:14,000", "00:00:16,000", "They hit the sound barrier."),
                (8, "00:00:16,000", "00:00:18,500", "Steel plates shook violently."),
            ],
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_pass_clean_episode(self) -> None:
        res = qa9.run_qa_gate_9(
            lexicon_path=LEXICON_PATH,
            title="Clockmakers Beating Naval Drift",
            thumb_path=self.valid_thumb,
            srt_path=self.clean_srt,
            thumb_text="1762 SEA TEST",
            mock_transcript=CLEAN_FULL_TRANSCRIPT,
        )
        self.assertTrue(res.passed, msg=f"Unexpected failures: {res}")
        self.assertEqual(res.lexicon_failures, [])
        self.assertEqual(res.stutter_failures, [])
        self.assertEqual(res.thumbnail_failures, [])

    def test_fail_missing_or_garbled_lexicon_term(self) -> None:
        garbled = CLEAN_FULL_TRANSCRIPT.replace("triethylborane", "banana soup")
        res = qa9.run_qa_gate_9(
            lexicon_path=LEXICON_PATH,
            title="Clockmakers Beating Naval Drift",
            thumb_path=self.valid_thumb,
            srt_path=self.clean_srt,
            thumb_text="1762 SEA TEST",
            mock_transcript=garbled,
        )
        self.assertFalse(res.passed)
        failed_terms = {f["term"] for f in res.lexicon_failures}
        self.assertIn("triethylborane", failed_terms)

    def test_fail_r4_005_srt_boundary_stutter(self) -> None:
        stutter_srt = make_srt(
            self.tmpdir / "r4_005_stutter.srt",
            [
                (7, "00:00:14,000", "00:00:16,000", "They smashed straight into the Wall. "),
                (8, "00:00:16,000", "00:00:18,000", "Wall. Every gauge dropped to zero."),
            ],
        )
        res = qa9.run_qa_gate_9(
            lexicon_path=LEXICON_PATH,
            title="Clockmakers Beating Naval Drift",
            thumb_path=self.valid_thumb,
            srt_path=stutter_srt,
            thumb_text="1762 SEA TEST",
            mock_transcript=CLEAN_FULL_TRANSCRIPT,
        )
        self.assertFalse(res.passed)
        self.assertEqual(len(res.stutter_failures), 1)
        self.assertEqual(res.stutter_failures[0]["word"], "wall")
        self.assertEqual(res.stutter_failures[0]["cue_from"], 7)
        self.assertEqual(res.stutter_failures[0]["cue_to"], 8)

    def test_fail_r4_006_title_thumb_overlap(self) -> None:
        res = qa9.run_qa_gate_9(
            lexicon_path=LEXICON_PATH,
            title="Blackbird Green Fuel Trick",
            thumb_path=self.valid_thumb,
            srt_path=self.clean_srt,
            thumb_text="GREEN FUEL IGNITION",
            mock_transcript=CLEAN_FULL_TRANSCRIPT,
        )
        self.assertFalse(res.passed)
        self.assertTrue(any("shared" in msg.lower() or "token" in msg.lower() for msg in res.thumbnail_failures))
        self.assertGreaterEqual(len(res.thumbnail_metrics["shared_content_tokens"]), 1)

    def test_fail_thumb_word_count_over_3(self) -> None:
        res = qa9.run_qa_gate_9(
            lexicon_path=LEXICON_PATH,
            title="Clockmakers Beating Naval Drift",
            thumb_path=self.valid_thumb,
            srt_path=self.clean_srt,
            thumb_text="ONE TWO THREE FOUR",
            mock_transcript=CLEAN_FULL_TRANSCRIPT,
        )
        self.assertFalse(res.passed)
        self.assertTrue(any("exceeds 3 words" in msg for msg in res.thumbnail_failures))

    def test_fail_thumb_wrong_dimensions(self) -> None:
        bad_thumb = make_png(self.tmpdir / "thumb_bad.png", (640, 360))
        res = qa9.run_qa_gate_9(
            lexicon_path=LEXICON_PATH,
            title="Clockmakers Beating Naval Drift",
            thumb_path=bad_thumb,
            srt_path=self.clean_srt,
            thumb_text="1762 SEA",
            mock_transcript=CLEAN_FULL_TRANSCRIPT,
        )
        self.assertFalse(res.passed)
        self.assertTrue(any("1280x720" in msg for msg in res.thumbnail_failures))

    def test_fail_thumb_missing(self) -> None:
        res = qa9.run_qa_gate_9(
            lexicon_path=LEXICON_PATH,
            title="Clockmakers Beating Naval Drift",
            thumb_path=self.tmpdir / "does_not_exist.png",
            srt_path=self.clean_srt,
            thumb_text="1762 SEA",
            mock_transcript=CLEAN_FULL_TRANSCRIPT,
        )
        self.assertFalse(res.passed)
        self.assertTrue(any("does not exist" in msg for msg in res.thumbnail_failures))


class TestEditorialLint(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_pass_editorial_lint_with_short(self) -> None:
        short_ok = make_short_mp4(self.tmpdir / "short_ok.mp4", duration_s=3.0)
        recent = [
            "Why Brass Clocks Drift",
            "Shipbuilders Hid This Bearing",
            "How Jet Engines Breathe",
            "Madeira Tested Naval Steel",
            "Two Fuel Tanks Exploded",
            "Engineers Built Green Flames",
            "Lockheed Solved High Mach",
        ]
        res = editorial_lint.run_editorial_lint(
            title="Pratt Tested Instant Ignition",
            recent_titles=recent,
            description_text="Historical engineering documentary on high-altitude propulsion.",
            short_paths=[short_ok],
        )
        self.assertTrue(res.passed, msg=f"Unexpected errors: {res.errors}")

    def test_fail_title_over_55_chars(self) -> None:
        long_title = "This Title Is Intentionally Way Longer Than Fifty Five Characters Long"
        res = editorial_lint.run_editorial_lint(title=long_title)
        self.assertFalse(res.passed)
        self.assertFalse(res.title_checks["passed"])

    def test_fail_rolling_opener_cap(self) -> None:
        recent = [
            "Why Ships Sink Fast",
            "Steel Plates Bend Often",
            "Why Clocks Lose Time",
            "Brass Gears Wear Down",
            "Jet Fuel Freezes High",
            "Mach Three Heats Titanium",
            "Airplanes Leak At Altitude",
        ]
        res = editorial_lint.run_editorial_lint(
            title="Why Engines Need Sparks",
            recent_titles=recent,
        )
        self.assertFalse(res.passed)
        self.assertEqual(res.opener_checks["capped_counts"]["why"], 3)

    def test_fail_consecutive_same_first_word(self) -> None:
        recent = [
            "Clocks Changed Global Trade",
            "Lockheed Built Fast Jets",
        ]
        res = editorial_lint.run_editorial_lint(
            title="Lockheed Tested Green Fuel",
            recent_titles=recent,
        )
        self.assertFalse(res.passed)
        self.assertEqual(len(res.opener_checks["consecutive_duplicates"]), 1)

    def test_fail_r1_ymyl_medical_blocklist(self) -> None:
        res = editorial_lint.run_editorial_lint(
            title="Ancient Sea Salt Secret",
            description_text="Try this home remedy miracle cure to lower cholesterol fast.",
        )
        self.assertFalse(res.passed)
        self.assertGreaterEqual(len(res.ymyl_matches), 2)

    def test_fail_short_over_55_seconds(self) -> None:
        short_long = make_short_mp4(self.tmpdir / "short_too_long.mp4", duration_s=56.0)
        res = editorial_lint.run_editorial_lint(
            title="Short Duration Check",
            short_paths=[short_long],
        )
        self.assertFalse(res.passed)
        self.assertFalse(res.shorts_checks[0]["passed"])
        self.assertGreater(res.shorts_checks[0]["duration_seconds"], 55.0)


if __name__ == "__main__":
    unittest.main()
