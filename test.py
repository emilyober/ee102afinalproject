"""
Measure accuracy on the photos in images/test/ using the
thresholds saved by calibrate.py. No calibration happens here,
so you can change the test photos and rerun this as often as you like.

Don't put the same photo in both folders, or the accuracy
will look better than it really is.
"""

import json
from pathlib import Path

from main import (
    make_examples, test_detector, detect_resize,
    enlarge, visualize, TEST_FACTOR
)
from calibrate import load_folder, CALIBRATION_DIR, THRESHOLDS_FILE

TEST_DIR = "images/test"


def main():
    if not Path(THRESHOLDS_FILE).exists():
        print("No thresholds.json found. Run calibrate.py first.")
        return

    with open(THRESHOLDS_FILE) as f:
        data = json.load(f)

    #JSON keys are text, the code expects numbers
    thresholds = {int(k): limits for k, limits in data.items()}

    if not Path(TEST_DIR).is_dir():
        print(f"Make a folder called {TEST_DIR} and put photos in it.")
        return

    test_images = load_folder(TEST_DIR)

    if len(test_images) == 0:
        print(f"Put some photos in {TEST_DIR}, then run this again.")
        return

    #warn if a test photo was also used for calibration
    calibration_names = {n for n, _ in load_folder(CALIBRATION_DIR)}
    overlap = [n for n, _ in test_images if n in calibration_names]
    if overlap:
        print("Warning: these photos are in both folders:", overlap)

    print("Test photos:", [n for n, _ in test_images])

    test_detector(make_examples(test_images), thresholds)

    #show an example from the test set
    name, original = test_images[0]
    image = enlarge(original, TEST_FACTOR)
    results = detect_resize(image, thresholds)

    print("\nExample image:", name)
    print("Actual enlargement:", TEST_FACTOR)
    print("Prediction:", results[0])

    visualize(image, results, thresholds)


if __name__ == "__main__":
    main()
