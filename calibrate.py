"""
Run this once. It learns thresholds from the photos in
images/calibration/ and saves them to thresholds.json.

Run it again only if you change the calibration photos.
Then run test.py to measure accuracy on images/test/.
"""

import json
from pathlib import Path

import cv2

from main import make_examples, calibrate_thresholds, FACTORS

CALIBRATION_DIR = "images/calibration"
THRESHOLDS_FILE = "thresholds.json"


def load_folder(folder):
    """
    load every photo in a folder as grayscale.
    """
    images = []

    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if image is not None and min(image.shape) >= 64:
            images.append((path.name, image))

    return images


def main():
    if not Path(CALIBRATION_DIR).is_dir():
        print(f"Make a folder called {CALIBRATION_DIR} and put photos in it.")
        return

    images = load_folder(CALIBRATION_DIR)

    if len(images) < 5:
        print(f"Add at least 5 photos to {CALIBRATION_DIR} (8 or more is better).")
        return

    print("Calibration photos:", [n for n, _ in images])

    thresholds = calibrate_thresholds(make_examples(images))

    print("\nCalibrated thresholds")
    for k in FACTORS:
        print(f"{k}x:", thresholds[k])

    #convert numpy numbers to plain floats so JSON can store them
    saved = {
        str(k): {
            name: (None if value is None else float(value))
            for name, value in limits.items()
        }
        for k, limits in thresholds.items()
    }

    with open(THRESHOLDS_FILE, "w") as f:
        json.dump(saved, f, indent=2)

    print(f"\nSaved to {THRESHOLDS_FILE}. Now run test.py.")


if __name__ == "__main__":
    main()
