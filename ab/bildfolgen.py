import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.bilddatei import schreibe_bild


def erstelle_bildfolgen(ordner: Path = Path(__file__).parent) -> int:
    clips = json.loads((ordner / "clips.json").read_text(encoding="utf-8"))
    ausgabe = ordner / "bildfolgen"
    ausgabe.mkdir(exist_ok=True)
    for clip in clips:
        cap = cv2.VideoCapture(str(ordner / "clips" / f"{clip['id']}.mp4"))
        anzahl = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        for index in range(6):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((index + 0.5) * anzahl / 6))
            ok, frame = cap.read()
            if not ok:
                frame = frames[-1] if frames else np.zeros((112, 200, 3), np.uint8)
            hoehe, breite = frame.shape[:2]
            frames.append(cv2.resize(frame, (200, max(1, int(hoehe * 200 / breite)))))
        hoehe = max(frame.shape[0] for frame in frames)
        frames = [
            cv2.copyMakeBorder(frame, 0, hoehe - frame.shape[0], 0, 0, cv2.BORDER_CONSTANT) for frame in frames
        ]
        schreibe_bild(ausgabe / f"{clip['id']}.jpg", np.hstack(frames))
    return len(clips)


if __name__ == "__main__":
    print(erstelle_bildfolgen())
