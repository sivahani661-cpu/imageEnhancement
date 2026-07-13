"""
Underwater Color Correction
----------------------------
Restores red/green channels lost due to water absorption.
Techniques: Gray World, Histogram Stretching, Red Channel Boost.
"""

import cv2
import numpy as np


def gray_world_white_balance(image: np.ndarray) -> np.ndarray:
    """
    Gray World Assumption: the average color of a scene should be gray.
    Scales each channel so their means are equal.
    """
    result = image.astype(np.float32)
    mean_b = np.mean(result[:, :, 0])
    mean_g = np.mean(result[:, :, 1])
    mean_r = np.mean(result[:, :, 2])
    mean_gray = (mean_b + mean_g + mean_r) / 3.0

    result[:, :, 0] = np.clip(result[:, :, 0] * (mean_gray / mean_b), 0, 255)
    result[:, :, 1] = np.clip(result[:, :, 1] * (mean_gray / mean_g), 0, 255)
    result[:, :, 2] = np.clip(result[:, :, 2] * (mean_gray / mean_r), 0, 255)

    return result.astype(np.uint8)


def red_channel_boost(image: np.ndarray, depth_factor: float = 1.5) -> np.ndarray:
    """
    Boosts the red channel which is most attenuated underwater.
    depth_factor: 1.0 - 2.5 depending on how deep/dark the image is.
    """
    result = image.astype(np.float32)
    result[:, :, 2] = np.clip(result[:, :, 2] * depth_factor, 0, 255)  # Red channel
    return result.astype(np.uint8)


def histogram_stretch(image: np.ndarray) -> np.ndarray:
    """
    Per-channel histogram stretching to fill the full [0, 255] range.
    Corrects faded/low-contrast underwater images.
    """
    result = np.zeros_like(image)
    for i in range(3):
        channel = image[:, :, i]
        min_val = np.min(channel)
        max_val = np.max(channel)
        if max_val - min_val > 0:
            result[:, :, i] = ((channel - min_val) / (max_val - min_val) * 255).astype(np.uint8)
        else:
            result[:, :, i] = channel
    return result


def color_correct(image: np.ndarray, depth_factor: float = 1.4) -> np.ndarray:
    """
    Full color correction pipeline:
    1. Red channel boost (compensate water absorption)
    2. Gray world white balance
    3. Histogram stretch per channel
    """
    img = red_channel_boost(image, depth_factor)
    img = gray_world_white_balance(img)
    img = histogram_stretch(img)
    return img


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    img = cv2.imread(path)
    if img is None:
        print(f"Could not read {path}")
        sys.exit(1)

    corrected = color_correct(img)
    out_path = path.replace(".", "_color_corrected.")
    cv2.imwrite(out_path, corrected)
    print(f"Saved: {out_path}")
