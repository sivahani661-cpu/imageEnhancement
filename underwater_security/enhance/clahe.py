"""
Contrast Enhancement for Underwater Images
--------------------------------------------
Uses CLAHE (Contrast Limited Adaptive Histogram Equalization)
applied in LAB color space to boost local contrast without oversaturating.
Also includes unsharp masking for edge sharpening.
"""

import cv2
import numpy as np


def apply_clahe(image: np.ndarray, clip_limit: float = 3.0, tile_grid: tuple = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE to the L (lightness) channel of the LAB color space.
    This enhances local contrast without touching hue or saturation.

    Args:
        image: BGR input image
        clip_limit: Threshold for contrast limiting (2.0–4.0 recommended)
        tile_grid: Size of the local histogram regions
    Returns:
        Contrast-enhanced BGR image
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_enhanced = clahe.apply(l)

    merged = cv2.merge([l_enhanced, a, b])
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced


def unsharp_mask(image: np.ndarray, kernel_size: int = 5, strength: float = 1.5) -> np.ndarray:
    """
    Unsharp masking to sharpen fine details (edges of objects, textures).
    Works by subtracting a blurred version from the original.

    Args:
        image: BGR input image
        kernel_size: Gaussian blur kernel size (must be odd)
        strength: Sharpening strength (1.0 = no change, 2.0 = strong)
    Returns:
        Sharpened BGR image
    """
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    sharpened = cv2.addWeighted(image, strength, blurred, -(strength - 1), 0)
    return sharpened


def gamma_correction(image: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    """
    Gamma correction to brighten dark underwater frames.
    gamma < 1.0 darkens, gamma > 1.0 brightens.
    """
    inv_gamma = 1.0 / gamma
    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255
        for i in range(256)
    ], dtype=np.uint8)
    return cv2.LUT(image, table)


def enhance_contrast(image: np.ndarray,
                     clahe_clip: float = 3.0,
                     sharpen_strength: float = 1.4,
                     gamma: float = 1.2) -> np.ndarray:
    """
    Full contrast enhancement pipeline:
    1. Gamma correction (brighten)
    2. CLAHE (local contrast)
    3. Unsharp masking (edge sharpness)
    """
    img = gamma_correction(image, gamma)
    img = apply_clahe(img, clip_limit=clahe_clip)
    img = unsharp_mask(img, strength=sharpen_strength)
    return img


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    img = cv2.imread(path)
    if img is None:
        print(f"Could not read {path}")
        sys.exit(1)

    result = enhance_contrast(img)
    out = path.replace(".", "_clahe.")
    cv2.imwrite(out, result)
    print(f"Saved: {out}")
