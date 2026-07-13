"""
Underwater Dehazing & Noise Reduction
---------------------------------------
Implements Dark Channel Prior dehazing for turbid/murky water,
plus bilateral and median filtering for noise removal.
"""

import cv2
import numpy as np


# ── Noise Reduction ────────────────────────────────────────────────────────────

def bilateral_denoise(image: np.ndarray,
                      diameter: int = 9,
                      sigma_color: float = 75,
                      sigma_space: float = 75) -> np.ndarray:
    """
    Bilateral filter: removes noise while PRESERVING edges.
    Ideal for underwater images where edges of objects are critical for detection.

    Args:
        diameter: Pixel neighborhood diameter (higher = stronger, slower)
        sigma_color: Color similarity threshold (higher = blends more colors)
        sigma_space: Spatial distance weight (higher = farther pixels influence)
    """
    return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)


def median_denoise(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Median filter: excellent for 'salt-and-pepper' noise common in sonar imagery.
    kernel_size must be odd (3, 5, 7).
    """
    return cv2.medianBlur(image, kernel_size)


def nlm_denoise(image: np.ndarray,
                h: float = 10,
                search_window: int = 21,
                block_size: int = 7) -> np.ndarray:
    """
    Non-Local Means denoising: best quality but slower.
    Good for static surveillance frames where processing time allows.

    Args:
        h: Filter strength (higher = more smoothing, less detail)
        search_window: Search area size
        block_size: Patch size for comparison
    """
    return cv2.fastNlMeansDenoisingColored(image, None, h, h, block_size, search_window)


# ── Dark Channel Prior Dehazing ────────────────────────────────────────────────

def _dark_channel(image: np.ndarray, patch_size: int = 15) -> np.ndarray:
    """Compute the dark channel of an image (min over local patch and channels)."""
    min_channel = np.min(image, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(min_channel, kernel)
    return dark


def _estimate_atmospheric_light(image: np.ndarray, dark: np.ndarray, top_percent: float = 0.001) -> np.ndarray:
    """Pick the brightest pixels in dark channel as atmospheric light estimate."""
    flat_dark = dark.flatten()
    n_pixels = max(1, int(len(flat_dark) * top_percent))
    indices = np.argpartition(flat_dark, -n_pixels)[-n_pixels:]
    h, w = image.shape[:2]
    atm_pixels = image.reshape(-1, 3)[indices]
    return np.max(atm_pixels, axis=0).astype(np.float32)


def dark_channel_dehaze(image: np.ndarray,
                        omega: float = 0.95,
                        patch_size: int = 15,
                        t_min: float = 0.1) -> np.ndarray:
    """
    Dark Channel Prior (He et al.) adapted for underwater haze.
    Estimates and removes the scattering veil in murky water.

    Args:
        omega: Haze removal aggressiveness (0.8–1.0)
        patch_size: Local patch size for dark channel
        t_min: Minimum transmission to avoid division-by-zero artifacts
    Returns:
        Dehazed BGR image
    """
    img_float = image.astype(np.float32) / 255.0
    dark = _dark_channel(img_float, patch_size)
    A = _estimate_atmospheric_light(img_float, dark)

    # Normalized image for transmission estimation
    img_norm = img_float / (A + 1e-6)
    dark_norm = _dark_channel(img_norm, patch_size)
    transmission = 1.0 - omega * dark_norm

    # Refine transmission with guided filter (using image as guide)
    transmission = np.clip(transmission, t_min, 1.0)
    t_map = (transmission * 255).astype(np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    t_refined = cv2.ximgproc.guidedFilter(gray, t_map, radius=40, eps=1e-3) if hasattr(cv2, 'ximgproc') else t_map
    t_refined = np.clip(t_refined.astype(np.float32) / 255.0, t_min, 1.0)

    # Recover scene radiance
    result = np.zeros_like(img_float)
    for c in range(3):
        result[:, :, c] = (img_float[:, :, c] - A[c]) / t_refined + A[c]

    result = np.clip(result, 0, 1)
    return (result * 255).astype(np.uint8)


def simple_dehaze(image: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """
    Lightweight dehazing using channel subtraction.
    Fast alternative when real-time processing is needed.
    Subtracts the blue/green haze cast dominant underwater.
    """
    result = image.astype(np.float32)
    # Estimate haze from blue channel (dominant in underwater)
    haze = np.mean(result[:, :, 0]) * strength
    result[:, :, 0] = np.clip(result[:, :, 0] - haze, 0, 255)
    result[:, :, 1] = np.clip(result[:, :, 1] - haze * 0.5, 0, 255)
    return result.astype(np.uint8)


def denoise_and_dehaze(image: np.ndarray,
                       use_nlm: bool = False,
                       use_dcp: bool = False) -> np.ndarray:
    """
    Combined noise reduction + dehazing pipeline.

    Args:
        use_nlm: Use Non-Local Means (slower, higher quality)
        use_dcp: Use Dark Channel Prior (heavier, better for thick haze)
    """
    # Step 1: Noise reduction
    if use_nlm:
        img = nlm_denoise(image)
    else:
        img = bilateral_denoise(image)

    # Step 2: Dehazing
    if use_dcp:
        img = dark_channel_dehaze(img)
    else:
        img = simple_dehaze(img)

    return img


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    img = cv2.imread(path)
    if img is None:
        print(f"Could not read {path}")
        sys.exit(1)

    result = denoise_and_dehaze(img)
    out = path.replace(".", "_dehazed.")
    cv2.imwrite(out, result)
    print(f"Saved: {out}")
