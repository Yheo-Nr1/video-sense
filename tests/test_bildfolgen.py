"""The A-or-B clip contact sheets support Unicode output paths."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ab import bildfolgen  # noqa: E402
from scripts.bilddatei import lese_bild  # noqa: E402


class BildfolgenTest(unittest.TestCase):
    def test_contact_sheet_is_written_in_a_unicode_folder(self):
        class Capture:
            def get(self, _property):
                return 6

            def set(self, *_args):
                pass

            def read(self):
                return True, np.full((24, 32, 3), (15, 90, 180), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Prüfung-日本語"
            root.mkdir()
            (root / "clips").mkdir()
            (root / "clips.json").write_text(json.dumps([{"id": "sample"}]), encoding="utf-8")
            with (
                patch.object(bildfolgen.cv2, "VideoCapture", return_value=Capture()),
                patch.object(cv2, "imwrite", side_effect=AssertionError("native path write")),
            ):
                self.assertEqual(bildfolgen.erstelle_bildfolgen(root), 1)

            result = lese_bild(root / "bildfolgen" / "sample.jpg")
            self.assertIsNotNone(result)
            self.assertEqual(result.shape, (150, 1200, 3))


if __name__ == "__main__":
    unittest.main()
