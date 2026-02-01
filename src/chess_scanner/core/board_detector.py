"""
Chessboard detection using classical computer vision techniques.

This module provides functions to detect chessboards in images using
contour detection and geometric filtering. No deep learning required.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image
from scipy.signal import find_peaks
from chess_scanner.utils.image_utils import pil_to_cv2, to_grayscale


@dataclass
class DetectedBoard:
    """Represents a detected chessboard region."""

    bbox: tuple[int, int, int, int]  # (x, y, width, height)
    contour: np.ndarray  # Original contour points
    confidence: float  # Detection confidence (0-1)

    @property
    def x(self) -> int:
        return self.bbox[0]

    @property
    def y(self) -> int:
        return self.bbox[1]

    @property
    def width(self) -> int:
        return self.bbox[2]

    @property
    def height(self) -> int:
        return self.bbox[3]

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height > 0 else 0


def detect_boards(
    image: Image.Image | np.ndarray,
    min_board_ratio: float = 0.05,
    max_board_ratio: float = 0.95,
    aspect_tolerance: float = 0.2,
) -> list[DetectedBoard]:
    """
    Detect chessboards in an image using contour detection.

    Args:
        image: Input image (PIL Image or numpy array).
        min_board_ratio: Minimum board area as ratio of image area.
        max_board_ratio: Maximum board area as ratio of image area.
        aspect_tolerance: How much aspect ratio can deviate from 1:1.
                         0.2 means 0.8 to 1.2 is acceptable.

    Returns:
        List of DetectedBoard objects, sorted by area (largest first).
    """
    # Convert to OpenCV format if needed
    if isinstance(image, Image.Image):
        image = pil_to_cv2(image)

    img_h, img_w = image.shape[:2]
    img_area = img_h * img_w

    # Convert to grayscale
    gray = to_grayscale(image)

    # Try multiple detection methods and combine results
    boards = []

    # Method 1: Adaptive threshold + contours
    boards.extend(
        _detect_via_adaptive_threshold(
            gray, img_area, min_board_ratio, max_board_ratio, aspect_tolerance
        )
    )

    # Method 2: Canny edges + contours
    boards.extend(
        _detect_via_canny(
            gray, img_area, min_board_ratio, max_board_ratio, aspect_tolerance
        )
    )

    # Remove duplicates (boards with significant overlap)
    boards = _remove_duplicate_detections(boards)

    # Sort by area (largest first)
    boards.sort(key=lambda b: b.area, reverse=True)

    return boards


def _detect_via_adaptive_threshold(
    gray: np.ndarray,
    img_area: int,
    min_ratio: float,
    max_ratio: float,
    aspect_tolerance: float,
) -> list[DetectedBoard]:
    """Detect boards using adaptive thresholding."""
    # Apply adaptive threshold
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    return _filter_contours(
        contours, img_area, min_ratio, max_ratio, aspect_tolerance, confidence=0.8
    )


def _detect_via_canny(
    gray: np.ndarray,
    img_area: int,
    min_ratio: float,
    max_ratio: float,
    aspect_tolerance: float,
) -> list[DetectedBoard]:
    """Detect boards using Canny edge detection."""
    # Blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny edge detection
    edges = cv2.Canny(blurred, 50, 150)

    # Dilate to connect nearby edges
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    return _filter_contours(
        contours, img_area, min_ratio, max_ratio, aspect_tolerance, confidence=0.7
    )


def _filter_contours(
    contours: list[np.ndarray],
    img_area: int,
    min_ratio: float,
    max_ratio: float,
    aspect_tolerance: float,
    confidence: float,
) -> list[DetectedBoard]:
    """Filter contours to find likely chessboards."""
    boards = []

    for contour in contours:
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h

        # Filter by area
        area_ratio = area / img_area
        if area_ratio < min_ratio or area_ratio > max_ratio:
            continue

        # Filter by aspect ratio (should be close to square)
        aspect = w / h if h > 0 else 0
        if abs(aspect - 1.0) > aspect_tolerance:
            continue

        # Approximate contour to polygon
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Chessboards should approximate to a quadrilateral
        # But we're lenient here since the board might have borders/labels
        if len(approx) < 4:
            continue

        # Calculate contour area vs bounding box area (solidity)
        contour_area = cv2.contourArea(contour)
        solidity = contour_area / area if area > 0 else 0

        # Chessboards should have high solidity (fill most of their bounding box)
        if solidity < 0.7:
            continue

        # Adjust confidence based on how square it is
        aspect_confidence = 1.0 - abs(aspect - 1.0)
        adjusted_confidence = confidence * aspect_confidence * solidity

        boards.append(
            DetectedBoard(
                bbox=(x, y, w, h),
                contour=contour,
                confidence=adjusted_confidence,
            )
        )

    return boards


def _remove_duplicate_detections(
    boards: list[DetectedBoard],
    iou_threshold: float = 0.5,
) -> list[DetectedBoard]:
    """Remove duplicate detections based on IoU (Intersection over Union)."""
    if len(boards) <= 1:
        return boards

    # Sort by confidence
    boards = sorted(boards, key=lambda b: b.confidence, reverse=True)

    keep = []
    for board in boards:
        is_duplicate = False
        for kept in keep:
            if _compute_iou(board.bbox, kept.bbox) > iou_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            keep.append(board)

    return keep


def _compute_iou(
    bbox1: tuple[int, int, int, int],
    bbox2: tuple[int, int, int, int],
) -> float:
    """Compute Intersection over Union of two bounding boxes."""
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2

    # Compute intersection
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)

    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0

    intersection = (xi2 - xi1) * (yi2 - yi1)

    # Compute union
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def extract_board_image(
    image: Image.Image | np.ndarray,
    board: DetectedBoard,
    target_size: int = 512,
    use_contour: bool = True,
) -> np.ndarray:
    """
    Extract and resize a detected board region with improved alignment.

    Uses the actual board contour for more accurate extraction when possible,
    falling back to bounding box if needed. This helps avoid including nearby
    text or artifacts.

    Args:
        image: Source image.
        board: Detected board to extract.
        target_size: Output size (will be square).
        use_contour: If True, use the actual contour for perspective transform.
                    If False, use simple bounding box crop.

    Returns:
        Extracted board image, resized to target_size x target_size.
    """
    if isinstance(image, Image.Image):
        image = pil_to_cv2(image)

    img_h, img_w = image.shape[:2]

    # Try perspective correction using contour if it's reasonably quadrilateral-shaped
    if use_contour and _is_good_quadrilateral(board.contour):
        return _extract_with_perspective_correction(image, board, target_size)
    else:
        # Fall back to simple bounding box extraction with tighter cropping
        return _extract_with_bounding_box(image, board, target_size)


def _is_good_quadrilateral(contour: np.ndarray, min_corners: int = 4) -> bool:
    """Check if contour approximates well to a quadrilateral."""
    if len(contour) < 4:
        return False

    # Try to approximate
    epsilon = 0.02 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)

    # Should be close to 4 corners
    return 3 <= len(approx) <= 8


def _extract_with_perspective_correction(
    image: np.ndarray,
    board: DetectedBoard,
    target_size: int,
) -> np.ndarray:
    """
    Extract board using perspective transform on the actual contour.
    This handles slightly rotated or skewed boards better.
    """
    contour = board.contour.reshape(-1, 2).astype(np.float32)

    # Find the 4 corner points of the contour
    corners = _find_four_corners(contour)

    if corners is None:
        # Fall back to bounding box if we can't find 4 good corners
        return _extract_with_bounding_box(image, board, target_size)

    # Define destination points (perfect square)
    dst_points = np.array([
        [0, 0],
        [target_size - 1, 0],
        [target_size - 1, target_size - 1],
        [0, target_size - 1],
    ], dtype=np.float32)

    # Get perspective transform matrix
    matrix = cv2.getPerspectiveTransform(corners, dst_points)

    # Apply perspective transform
    warped = cv2.warpPerspective(image, matrix, (target_size, target_size))

    return warped


def _find_four_corners(points: np.ndarray) -> np.ndarray | None:
    """
    Find exactly 4 corner points from a set of contour points.
    Returns points ordered as: top-left, top-right, bottom-right, bottom-left.
    """
    if len(points) < 4:
        return None

    # Method: Find the 4 extreme points (top-left, top-right, bottom-right, bottom-left)
    # by looking for points that maximize/minimize combinations of x and y

    # Sum of coordinates: smallest = top-left, largest = bottom-right
    s = points.sum(axis=1)
    top_left_idx = np.argmin(s)
    bottom_right_idx = np.argmax(s)

    # Difference of coordinates: smallest = top-right, largest = bottom-left
    d = np.diff(points, axis=1).flatten()
    top_right_idx = np.argmin(d)
    bottom_left_idx = np.argmax(d)

    # Extract the 4 corners in order
    corners = np.array([
        points[top_left_idx],
        points[top_right_idx],
        points[bottom_right_idx],
        points[bottom_left_idx],
    ], dtype=np.float32)

    return corners


def _order_points(points: np.ndarray) -> np.ndarray:
    """
    Order points in clockwise order starting from top-left.
    Useful for perspective transforms. Expects exactly 4 points.
    """
    if len(points) != 4:
        # If not 4 points, try to find 4 corners
        corners = _find_four_corners(points)
        if corners is not None:
            return corners
        # Last resort: take first 4 points
        points = points[:4]

    # Sum of coordinates: smallest = top-left, largest = bottom-right
    s = points.sum(axis=1)
    top_left_idx = np.argmin(s)
    bottom_right_idx = np.argmax(s)

    # Difference of coordinates: smallest = top-right, largest = bottom-left
    d = np.diff(points, axis=1).flatten()
    top_right_idx = np.argmin(d)
    bottom_left_idx = np.argmax(d)

    ordered = np.array([
        points[top_left_idx],
        points[top_right_idx],
        points[bottom_right_idx],
        points[bottom_left_idx],
    ], dtype=np.float32)

    return ordered


def _extract_with_bounding_box(
    image: np.ndarray,
    board: DetectedBoard,
    target_size: int,
) -> np.ndarray:
    """
    Extract board using simple bounding box.
    Shrinks the box slightly to avoid including nearby text.
    """
    x, y, w, h = board.bbox
    img_h, img_w = image.shape[:2]

    # Shrink the bounding box slightly to exclude nearby text/artifacts
    # Use 2% shrinkage from each side
    shrink_x = int(w * 0.02)
    shrink_y = int(h * 0.02)

    x1 = max(0, x + shrink_x)
    y1 = max(0, y + shrink_y)
    x2 = min(img_w, x + w - shrink_x)
    y2 = min(img_h, y + h - shrink_y)

    # Ensure it's still a valid crop
    if x2 <= x1 or y2 <= y1:
        # If shrinking made it invalid, use original bbox
        x1, y1 = x, y
        x2, y2 = min(img_w, x + w), min(img_h, y + h)

    # Crop
    cropped = image[y1:y2, x1:x2]

    # Resize to square
    resized = cv2.resize(cropped, (target_size, target_size), interpolation=cv2.INTER_AREA)

    return resized


def segment_into_squares(
    board_image: np.ndarray,
    square_size: int = 64,
    align_grid: bool = True,
) -> list[np.ndarray]:
    """
    Segment a board image into 64 individual squares.

    Can optionally align the grid to the actual board grid using edge detection,
    which helps when pieces aren't perfectly centered in simple 8x8 division.

    Args:
        board_image: Board image (should be square).
        square_size: Output size for each square.
        align_grid: If True, detect grid lines and align accordingly.
                   If False, use simple 8x8 division.

    Returns:
        List of 64 square images in order:
        [a8, b8, ..., h8, a7, b7, ..., h7, ..., a1, b1, ..., h1]
        (top-left to bottom-right, row by row)
    """
    h, w = board_image.shape[:2]

    if align_grid:
        # Try to detect grid lines and use them for accurate segmentation
        grid_lines = _detect_grid_lines(board_image)
        if grid_lines is not None:
            return _segment_with_detected_grid(board_image, grid_lines, square_size)

    # Fall back to simple 8x8 division
    return _segment_simple_grid(board_image, square_size)


def _detect_grid_lines(board_image: np.ndarray) -> dict | None:
    """
    Detect horizontal and vertical grid lines in the board.

    Returns:
        Dict with 'horizontal' and 'vertical' lists of line positions,
        or None if detection fails.
    """
    gray = to_grayscale(board_image) if len(board_image.shape) == 3 else board_image
    h, w = gray.shape[:2]

    # Look for strong edges (grid lines are typically high contrast)
    edges = cv2.Canny(gray, 50, 150)

    # Detect horizontal lines (sum across columns)
    horizontal_sum = np.sum(edges, axis=1)
    horizontal_peaks = _find_peaks(horizontal_sum, num_peaks=9, min_distance=h // 12)

    # Detect vertical lines (sum across rows)
    vertical_sum = np.sum(edges, axis=0)
    vertical_peaks = _find_peaks(vertical_sum, num_peaks=9, min_distance=w // 12)

    # Need at least 9 lines (8 cells = 9 boundaries)
    if len(horizontal_peaks) >= 7 and len(vertical_peaks) >= 7:
        return {
            'horizontal': sorted(horizontal_peaks),
            'vertical': sorted(vertical_peaks),
        }

    return None


def _find_peaks(signal: np.ndarray, num_peaks: int = 9, min_distance: int = 10) -> list[int]:
    """Find peaks in a 1D signal."""
    try:
        from scipy.signal import find_peaks as scipy_find_peaks

        peaks, _ = scipy_find_peaks(signal, height=np.max(signal) * 0.3, distance=min_distance)
        # Return the strongest peaks
        if len(peaks) > 0:
            strengths = signal[peaks]
            top_indices = np.argsort(strengths)[-num_peaks:]
            return sorted(peaks[top_indices].tolist())
        return []
    except ImportError:
        # If scipy not available, use simple local maxima
        return _find_local_maxima(signal, num_peaks, min_distance)


def _find_local_maxima(signal: np.ndarray, num_peaks: int, min_distance: int) -> list[int]:
    """Simple local maxima detection without scipy."""
    maxima = []
    for i in range(min_distance, len(signal) - min_distance):
        if signal[i] > signal[i - 1] and signal[i] > signal[i + 1]:
            maxima.append((i, signal[i]))

    # Keep the strongest peaks
    maxima.sort(key=lambda x: x[1], reverse=True)
    peaks = sorted([m[0] for m in maxima[:num_peaks]])
    return peaks


def _segment_with_detected_grid(
    board_image: np.ndarray,
    grid_lines: dict,
    square_size: int,
) -> list[np.ndarray]:
    """Segment using detected grid lines for more accurate boundaries."""
    h_lines = grid_lines['horizontal']
    v_lines = grid_lines['vertical']

    # Ensure we have exactly 9 lines (for 8x8 board)
    if len(h_lines) < 9 or len(v_lines) < 9:
        return _segment_simple_grid(board_image, square_size)

    # Use only the first 9 lines
    h_lines = h_lines[:9]
    v_lines = v_lines[:9]

    squares = []
    for row in range(8):
        for col in range(8):
            y1 = h_lines[row]
            y2 = h_lines[row + 1]
            x1 = v_lines[col]
            x2 = v_lines[col + 1]

            # Ensure valid region
            y1, y2 = max(0, y1), min(board_image.shape[0], y2)
            x1, x2 = max(0, x1), min(board_image.shape[1], x2)

            if x2 <= x1 or y2 <= y1:
                # Invalid region, use simple fallback for this square
                squares.append(np.zeros((square_size, square_size, 3), dtype=np.uint8))
                continue

            cell = board_image[y1:y2, x1:x2]

            # Resize to standard size
            cell_resized = cv2.resize(cell, (square_size, square_size), interpolation=cv2.INTER_AREA)
            squares.append(cell_resized)

    return squares


def _segment_simple_grid(board_image: np.ndarray, square_size: int) -> list[np.ndarray]:
    """
    Simple 8x8 grid segmentation.
    Used as fallback or when grid line detection fails.
    """
    h, w = board_image.shape[:2]
    cell_h = h // 8
    cell_w = w // 8

    squares = []
    for row in range(8):
        for col in range(8):
            y1 = row * cell_h
            y2 = (row + 1) * cell_h
            x1 = col * cell_w
            x2 = (col + 1) * cell_w

            cell = board_image[y1:y2, x1:x2]

            # Resize to standard size
            cell_resized = cv2.resize(cell, (square_size, square_size), interpolation=cv2.INTER_AREA)
            squares.append(cell_resized)

    return squares


def get_square_name(index: int, white_perspective: bool = True) -> str:
    """
    Get algebraic notation for a square index.

    Args:
        index: Square index (0-63, top-left to bottom-right).
        white_perspective: If True, a1 is bottom-left. If False, a1 is top-right.

    Returns:
        Square name like "e4", "a1", etc.
    """
    row = index // 8
    col = index % 8

    if white_perspective:
        # Top-left is a8, bottom-left is a1
        file = chr(ord("a") + col)
        rank = str(8 - row)
    else:
        # Top-left is h1, bottom-right is a8
        file = chr(ord("h") - col)
        rank = str(row + 1)

    return file + rank


def get_square_index(square_name: str, white_perspective: bool = True) -> int:
    """
    Get index for a square name.

    Args:
        square_name: Square name like "e4".
        white_perspective: Board perspective.

    Returns:
        Square index (0-63).
    """
    file = square_name[0].lower()
    rank = int(square_name[1])

    if white_perspective:
        col = ord(file) - ord("a")
        row = 8 - rank
    else:
        col = ord("h") - ord(file)
        row = rank - 1

    return row * 8 + col
