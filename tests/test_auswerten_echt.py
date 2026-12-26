"""The real-video diagnostic writes images through Unicode-safe paths."""
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import auswerten_echt  # noqa: E402


class AuswertenEchtTest(unittest.TestCase):
    def test_images_are_written_in_a_unicode_output_folder(self):
        class Capture:
            def set(self, *_args):
                pass

            def get(self, _property):
                return 30

            def read(self):
                return True, np.zeros((24, 32, 3), dtype=np.uint8)

            def release(self):
                pass

        result = {
            "maske": np.ones((24, 32), dtype=bool),
            "karte": np.zeros((24, 32), dtype=np.uint8),
            "zuverlaessigkeit": 0.9,
            "karte_bild": np.zeros((24, 32), dtype=np.uint8),
            "kontrast": 1.2,
            "kandidaten": [("test", np.zeros((24, 32), dtype=np.uint8), 0.9, 1.2)],
            "versteckt": True,
            "grund": "test",
            "sicht_z": 1,
            "sicht_kante": 1,
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Prüfung"
            argv = ["auswerten_echt.py", "clip.mp4", str(folder), "0.1", "1.5"]
            with (
                patch.object(auswerten_echt, "versteckt", return_value=result),
                patch.object(auswerten_echt.T, "als_bild", return_value=np.zeros((24, 32, 3), dtype=np.uint8)),
                patch.object(auswerten_echt.cv2, "VideoCapture", return_value=Capture()),
                patch.object(auswerten_echt.cv2, "imwrite", side_effect=AssertionError("native path write")),
                patch.object(sys, "argv", argv),
                redirect_stdout(StringIO()),
            ):
                auswerten_echt.main()

            self.assertTrue((folder / "karten.png").is_file())
            self.assertTrue((folder / "echt.png").is_file())


if __name__ == "__main__":
    unittest.main()
