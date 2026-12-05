
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

#put original photos in this folder
IMAGE_DIR = "images"

FACTORS = [2, 3, 4]
CLASSES = [1, 2, 3, 4]  #1 means original
TEST_FACTOR = 3

#fraction of photos reserved for testing
TEST_SIZE = 0.30


def enlarge(image, factor):
    return cv2.resize(
        image,
        None,
        fx=factor,
        fy=factor,
        interpolation=cv2.INTER_LINEAR
    )


def second_difference(image, axis):
    """
    discrete approximation of the second derivative.
    """
    return np.diff(
        image.astype(np.float64),
        n=2,
        axis=axis
    )


def frequency_analysis(image):
    """
    find periodic patterns in second-difference energy using FFT.
    """
    frequency_axes = []
    spectra = []

    for axis in [0, 1]:
        d2 = second_difference(image, axis)
        energy = np.mean(d2 ** 2, axis=1-axis)

        signal = energy - energy.mean()
        signal *= np.hanning(len(signal))

        F = np.fft.rfft(signal)
        spectrum = np.abs(F)
        frequencies = np.fft.rfftfreq(len(signal))

        frequency_axes.append(frequencies)
        spectra.append(spectrum)

    return frequency_axes, spectra


def fft_scores(frequency_axes, spectra):
    """
    look for FFT peaks at frequencies expected
    from different enlargement factors.
    """
    scores = {}

    for k in FACTORS:
        target = 1.0 / k
        axis_scores = []

        for frequencies, spectrum in zip(
            frequency_axes, spectra
        ):
            index = np.argmin(
                np.abs(frequencies - target)
            )

            low = max(1, index - 2)
            high = min(len(spectrum), index + 3)

            peak = np.max(spectrum[low:high])

            #estimate the nearby spectral background
            start = max(1, index - 20)
            end = min(len(spectrum), index + 21)

            nearby = np.arange(start, end)
            nearby = nearby[
                (nearby < low) | (nearby >= high)
            ]

            if len(nearby) == 0:
                axis_scores.append(0.0)
                continue

            background = np.median(
                spectrum[nearby]
            ) + 1e-10

            axis_scores.append(peak / background)

        scores[k] = max(axis_scores)

    return scores


def consistency_error(image, factor):
    """
    check whether second differences match
    the expected bilinear interpolation pattern.
    lower error means a better match.
    """
    error = 0.0
    total = 0.0
    k = factor

    for axis in [0, 1]:
        d2 = second_difference(image, axis)
        d2 = np.moveaxis(d2, axis, 0)

        positions = np.arange(
            1, image.shape[axis] - 1
        )

        valid = (
            (positions >= 2 * k) &
            (positions < image.shape[axis] - 2 * k)
        )

        positions = positions[valid]
        d2 = d2[valid]

        if len(positions) < 2:
            continue

        total += np.sum(d2 ** 2)

        if k % 2 == 1:
            knot = (k - 1) // 2
            mask = positions % k != knot
            error += np.sum(d2[mask] ** 2)

        else:
            left = k // 2 - 1
            right = k // 2
            residues = positions % k

            near_knot = (
                (residues == left) |
                (residues == right)
            )

            error += np.sum(d2[~near_knot] ** 2)

            indices = np.where(
                residues == left
            )[0]

            for i in indices:
                if i + 1 >= len(positions):
                    continue

                if positions[i + 1] != positions[i] + 1:
                    continue

                a = d2[i]
                b = d2[i + 1]

                error += np.sum((a - b) ** 2) / 2

    return error / max(total, 1e-12)


def analyze_image(image):
    """
    calculate FFT and interpolation scores
    for each possible enlargement factor.
    """
    freqs, spectra = frequency_analysis(image)
    spectral = fft_scores(freqs, spectra)

    consistency = {
        k: consistency_error(image, k)
        for k in FACTORS
    }

    return spectral, consistency, freqs, spectra


def load_images():
    """
    load original images for calibration and testing.
    """
    images = []

    #rglob also looks inside images/calibration and images/test
    for path in sorted(Path(IMAGE_DIR).rglob("*")):
        if path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png"
        ]:
            continue

        image = cv2.imread(
            str(path), cv2.IMREAD_GRAYSCALE
        )

        if image is not None and min(image.shape) >= 64:
            images.append((path.name, image))

    return images


def make_examples(images):
    """
    create original, 2x, 3x, and 4x examples.
    """
    examples = []

    for name, image in images:
        examples.append((name, 1, image))

        for k in FACTORS:
            examples.append(
                (name, k, enlarge(image, k))
            )

    return examples


def calibrate_thresholds(examples):
    """
    use known examples to choose thresholds.

    for consistency error, lower is better.
    for FFT peak strength, higher is better.
    """
    measurements = []

    for name, actual, image in examples:
        spectral, consistency, _, _ = analyze_image(image)

        measurements.append(
            (actual, spectral, consistency)
        )

    thresholds = {}

    for k in FACTORS:
        positive = [
            (s, c)
            for actual, s, c in measurements
            if actual == k
        ]

        negative = [
            (s, c)
            for actual, s, c in measurements
            if actual != k
        ]

        pos_error = np.median([
            c[k] for s, c in positive
        ])

        neg_error = np.median([
            c[k] for s, c in negative
        ])

        #only use an error threshold if it separates the median positive and negative
        if pos_error < neg_error:
            error_limit = (pos_error + neg_error) / 2
        else:
            error_limit = None

        fft_limit = None

        if k != 2:
            pos_fft = np.median([
                s[k] for s, c in positive
            ])

            neg_fft = np.median([
                s[k] for s, c in negative
            ])

            if pos_fft > neg_fft:
                fft_limit = (pos_fft + neg_fft) / 2

        thresholds[k] = {
            "error": error_limit,
            "fft": fft_limit
        }

    return thresholds


def detect_resize(image, thresholds):
    """
    use calibrated FFT and consistency thresholds.
    if the evidence is unclear, return inconclusive.
    """
    spectral, consistency, freqs, spectra = (
        analyze_image(image)
    )

    candidates = []

    for k in FACTORS:
        error_limit = thresholds[k]["error"]
        fft_limit = thresholds[k]["fft"]

        if error_limit is None:
            continue

        #check bilinear interpolation
        error_match = consistency[k] < error_limit

        #FFT is used for 3x and 4x
        if k == 2:
            fft_match = True
        else:
            fft_match = (
                fft_limit is not None and
                spectral[k] > fft_limit
            )

        if error_match and fft_match:
            #higher score means a stronger match
            strength = error_limit / max(
                consistency[k], 1e-10
            )

            if k != 2:
                strength *= spectral[k] / fft_limit

            candidates.append((k, strength))

    if len(candidates) == 0:
        #check if interpolation evidence is close
        #to passing, even if FFT evidence is weak
        close = False

        for k in FACTORS:
            limit = thresholds[k]["error"]

            if limit is not None:
                if consistency[k] < 1.5 * limit:
                    close = True

        if close:
            prediction = "Inconclusive"
        else:
            prediction = "No clear enlargement detected"

    elif len(candidates) == 1:
        prediction = f"Likely {candidates[0][0]}x enlargement"

    else:
        candidates.sort(
            key=lambda item: item[1],
            reverse=True
        )

        best = candidates[0]
        second = candidates[1]

        #require a clear margin between candidates
        if best[1] > 1.3 * second[1]:
            prediction = f"Likely {best[0]}x enlargement"
        else:
            prediction = "Inconclusive"

    return prediction, spectral, consistency, freqs, spectra


def visualize(image, results, thresholds):
    """
    visualize image, FFT spectrum, and consistency.
    """
    prediction, spectral, consistency, freqs, spectra = results

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title(prediction)
    axes[0].axis("off")

    #FFT spectrum
    frequencies = freqs[1]
    spectrum = spectra[1]

    axes[1].plot(
        frequencies, spectrum, color="navy"
    )

    for k in FACTORS:
        axes[1].axvline(
            1 / k,
            linestyle="--",
            label=f"{k}x"
        )

    axes[1].set_xlim(0.1, 0.5)
    axes[1].set_title("Second-Difference FFT")
    axes[1].set_xlabel("Spatial frequency (cycles/pixel)")
    axes[1].set_ylabel("FFT magnitude")
    axes[1].legend()

    #consistency errors
    axes[2].bar(
        [f"{k}x" for k in FACTORS],
        [consistency[k] for k in FACTORS]
    )

    for i, k in enumerate(FACTORS):
        limit = thresholds[k]["error"]

        if limit is not None:
            axes[2].plot(
                [i - 0.35, i + 0.35],
                [limit, limit],
                color="red",
                linewidth=2
            )

    axes[2].set_title("Interpolation Consistency")
    axes[2].set_ylabel("Error (lower is better)")

    plt.tight_layout()
    plt.savefig("analysis.png", dpi=200)
    plt.show()


def prediction_label(prediction):
    if prediction.startswith("Likely"):
        return int(prediction.split()[1].replace("x", ""))

    if prediction == "No clear enlargement detected":
        return 1

    return None


def test_detector(examples, thresholds):
    """
    evaluate on images not used for calibration.
    """
    correct = 0
    inconclusive = 0

    print("\nTest results")
    print("-" * 55)

    for name, actual, image in examples:
        results = detect_resize(image, thresholds)
        predicted = prediction_label(results[0])

        if predicted is None:
            inconclusive += 1

        if predicted == actual:
            correct += 1

        print(
            f"{name:20s} actual={actual}x "
            f"prediction={results[0]}"
        )

    total = len(examples)

    print("\nTotal images tested:", total)
    print("Correct:", correct)
    print("Inconclusive:", inconclusive)
    print(
        "Overall accuracy:",
        f"{100 * correct / total:.1f}%"
    )

    answered = total - inconclusive

    if answered > 0:
        print(
            "Accuracy when a decision was made:",
            f"{100 * correct / answered:.1f}%"
        )


def main():
    images = load_images()

    if len(images) < 8:
        print("Add at least 8 original photos.")
        return

    #split by original image so edited versions
    #of the same photo stay in the same group
    rng = np.random.default_rng(42)
    order = rng.permutation(len(images))

    n_test = max(2, int(round(len(images) * TEST_SIZE)))

    calibration_images = [
        images[i] for i in order[n_test:]
    ]

    test_images = [
        images[i] for i in order[:n_test]
    ]

    calibration_examples = make_examples(calibration_images)
    test_examples = make_examples(test_images)

    print("Calibration photos:", len(calibration_images))
    print("Test photos:", len(test_images))

    #learn thresholds from known examples
    thresholds = calibrate_thresholds(
        calibration_examples
    )

    print("\nCalibrated thresholds")

    for k in FACTORS:
        print(f"{k}x:", thresholds[k])

    #evaluate on separate photos
    test_detector(test_examples, thresholds)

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
