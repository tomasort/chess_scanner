"""Image utility functions for preprocessing and manipulation."""

import cv2
import numpy as np
from PIL import Image


def pil_to_cv2(image: Image.Image) -> np.ndarray:
    """Convert PIL Image to OpenCV BGR format."""
    rgb = np.array(image)
    if len(rgb.shape) == 2:
        # Grayscale
        return rgb
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def cv2_to_pil(image: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR image to PIL Image."""
    if len(image.shape) == 2:
        # Grayscale
        return Image.fromarray(image)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert image to grayscale if not already."""
    if len(image.shape) == 2:
        return image
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalize_brightness(image: np.ndarray) -> np.ndarray:
    """
    Normalize image brightness and contrast using CLAHE.
    Works on grayscale images.
    """
    if len(image.shape) == 3:
        image = to_grayscale(image)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def resize_image(
    image: np.ndarray,
    size: tuple[int, int],
    keep_aspect: bool = True,
) -> np.ndarray:
    """
    Resize image to target size.

    Args:
        image: Input image.
        size: Target (width, height).
        keep_aspect: If True, pad to maintain aspect ratio.

    Returns:
        Resized image.
    """
    if not keep_aspect:
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    h, w = image.shape[:2]
    target_w, target_h = size

    # Calculate scale to fit within target
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Create canvas and center the image
    if len(image.shape) == 3:
        canvas = np.zeros((target_h, target_w, image.shape[2]), dtype=image.dtype)
    else:
        canvas = np.zeros((target_h, target_w), dtype=image.dtype)

    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    return canvas


def crop_with_padding(
    image: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    padding: int = 0,
) -> np.ndarray:
    """
    Crop a region from an image with optional padding.
    Handles edge cases where crop would go outside image bounds.

    Args:
        image: Source image.
        x, y: Top-left corner of crop region.
        w, h: Width and height of crop region.
        padding: Extra pixels to include around the region.

    Returns:
        Cropped image region.
    """
    img_h, img_w = image.shape[:2]

    # Apply padding
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(img_w, x + w + padding)
    y2 = min(img_h, y + h + padding)

    return image[y1:y2, x1:x2].copy()
