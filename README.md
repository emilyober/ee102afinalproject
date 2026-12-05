# ee102afinalproject

Detects whether an image was enlarged 2x, 3x or 4x (bilinear).

## Setup (once)
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## Run
1. `python calibrate.py` learns thresholds from `images/calibration/` and saves them to `thresholds.json`. Rerun only if you change the calibration photos.
2. `python test.py` measures accuracy on `images/test/` using the saved thresholds. Change the test photos and rerun as often as you like.

Keep different photos in the two folders.

`main.py` still works on its own: it pools the photos from both folders and splits them 70/30 itself, like before.

Sample photos are from scikit-image (`skimage.data`).
