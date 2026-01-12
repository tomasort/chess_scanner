# Board Detection Algorithm Explained

## Overview

The board detection uses **classical computer vision** (no deep learning) with a two-method approach that tries both adaptive thresholding and edge detection. This works well for clean, printed chess diagrams.

## High-Level Flow

```
Input Image
    ↓
Convert to Grayscale
    ↓
├─→ Method 1: Adaptive Threshold    ├─→ Method 2: Canny Edge Detection
│   ↓                               │   ↓
│   Binary Image                    │   Gaussian Blur
│   ↓                               │   ↓
│   Find Contours                   │   Canny Edges
│                                   │   ↓
│                                   │   Dilate (connect edges)
│                                   │   ↓
│                                   │   Find Contours
│   ↓                               │   ↓
└───→ Filter Contours ←─────────────┘
    ↓
Remove Duplicate Detections (IoU)
    ↓
Sort by Area (largest first)
    ↓
Return List of DetectedBoards
```

---

## Method 1: Adaptive Thresholding

### Purpose
Convert a grayscale image to binary (black/white only) where chessboards should be white regions.

### Process

```python
binary = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
)
```

**What this does:**
- For each pixel, compare it to the mean of a 11x11 neighborhood
- If pixel is brighter than (mean - 2), mark it as WHITE (255)
- Otherwise, mark it as BLACK (0)

**Why adaptive instead of global threshold?**
- Global threshold: same threshold for entire image (breaks with varying lighting)
- Adaptive: adjusts threshold locally based on surroundings (handles shadows/gradients)

**Visual:**
```
Original Grayscale:    Adaptive Binary:
[180 150 100]          [255 255   0]
[160 120  80]    →     [255   0   0]
[140 100  60]          [  0   0   0]

Darker areas → 0 (black)
Lighter areas → 255 (white)
```

### Key Parameters
- **Window size (11)**: Neighborhood to compare against. Larger = more global, smaller = more local
- **Constant (2)**: Offset from mean. Higher = more aggressive thresholding

---

## Method 2: Canny Edge Detection

### Purpose
Find the EDGES of objects (especially useful for board borders/grid lines).

### Process

```python
# Step 1: Blur to reduce noise
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# Step 2: Find edges
edges = cv2.Canny(blurred, 50, 150)

# Step 3: Connect nearby edges
kernel = np.ones((3, 3), np.uint8)
dilated = cv2.dilate(edges, kernel, iterations=2)
```

**Canny Edge Detection steps:**
1. Compute image gradients (how much intensity changes)
2. Non-maximum suppression (thin the edges)
3. Hysteresis thresholding:
   - If gradient > 150: definitely an edge
   - If gradient < 50: definitely NOT an edge
   - If 50-150: edge if connected to a strong edge

**Dilation:**
```
Edge Image (thin):    After Dilation (thicker):
. . . .               . . . .
. X . .       →       . X X .
. . . .               . X X .
. . . .               . . . .
```

Dilation fills small gaps, connecting broken edges into continuous contours.

---

## Step 3: Find Contours

Both methods find **contours** - the boundaries of regions in the binary image.

```python
contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
```

A contour is a list of connected points along an edge:
```
Contour Example (for a square):
[(10, 20),  ← top-left
 (10, 30),  ← bottom-left
 (20, 30),  ← bottom-right
 (20, 20)]  ← top-right
```

---

## Step 4: Filter Contours (The Smart Part)

Now we have hundreds of contours from dust, text, borders, etc. We need to find the ones that are likely chessboards.

### Filter 1: Area Ratio

```python
area_ratio = area / img_area
if area_ratio < 0.05 or area_ratio > 0.95:
    continue  # Too small or too large
```

**Why?**
- Chessboards are typically 5-95% of the page
- Dust specs: < 0.1% → filtered out
- Page background: > 95% → filtered out
- Your board: ~30% → KEEP IT

### Filter 2: Aspect Ratio (Should be Square-ish)

```python
aspect = width / height
if abs(aspect - 1.0) > 0.2:  # 0.2 tolerance
    continue  # Not square enough
```

**Why?**
- Chessboards are squares (aspect = 1.0)
- A 0.2 tolerance allows 0.8 to 1.2 ratio
- Allows for slight perspective distortion or borders

**Example:**
```
✓ 400×400 = 1.0 (perfect square)
✓ 480×400 = 1.2 (rectangular, but close)
✗ 600×400 = 1.5 (way too rectangular)
```

### Filter 3: Approximate to Polygon

```python
epsilon = 0.02 * cv2.arcLength(contour, True)
approx = cv2.approxPolyDP(contour, epsilon, True)

if len(approx) < 4:
    continue  # Not at least a quadrilateral
```

**What this does:**
- Simplify contour by removing unnecessary points
- If the simplified shape has fewer than 4 corners → not board-shaped
- Ignores jagged, irregular contours (like text)

**Visual:**
```
Original Contour (jagged):
╱╲╱╲
     ╲

Approximated Polygon:
╱────╲
│    │
╲────╱

len(approx) = 4 ✓
```

### Filter 4: Solidity (How Filled Is It?)

```python
contour_area = cv2.contourArea(contour)
solidity = contour_area / bounding_box_area

if solidity < 0.7:
    continue  # Too many holes or gaps
```

**Why?**
- A board should fill most of its bounding box
- A grid pattern or text would have many gaps → low solidity
- We want solid, filled regions

**Visual:**
```
High Solidity (0.95):   Low Solidity (0.3):
█████████              ███░░░░░░
█████████              ███░░░░░░
█████████              ░░░░░░░░░

"Filled" looks board-like
"Sparse" looks like text/grid
```

### Filter 5: Confidence Scoring

```python
aspect_confidence = 1.0 - abs(aspect - 1.0)
confidence = base_confidence * aspect_confidence * solidity
```

**Examples:**
- Perfect square (1.0), solid (1.0): confidence = 0.8 × 1.0 × 1.0 = **0.80**
- Rectangle (1.2 aspect), solid (0.9): confidence = 0.8 × 0.8 × 0.9 = **0.58**
- Shape barely passes (0.8-1.2), less solid (0.7): confidence = 0.8 × 0.8 × 0.7 = **0.45**

Confidence helps when we need to pick between multiple detections.

---

## Step 5: Remove Duplicates

Both methods might detect the same board. We use **Intersection over Union (IoU)** to find and remove duplicates.

```python
IoU = Intersection Area / Union Area
```

**Visual:**
```
Detection 1:    Detection 2:    Intersection:    Union:
┌────┐         ┌─────┐         ┌──┐             ┌──────┐
│    │         │ ┌───┼─┐       │  │             │      │
│    │      +  │ │   │ │  =    │  │       +  =  │      │
└────┘         │ └───┼─┘       └──┘             └──────┘

If IoU > 0.5: Same board detected twice → remove one
If IoU < 0.5: Different boards → keep both
```

---

## Step 6: Return Results

Sorted by area (largest boards first), ready to extract and segment.

---

## Example: Detecting A Board in a Page

### Input
```
A PDF page with:
- Text and page header
- A chess diagram (the actual board)
- Some margin
```

### Grayscale Conversion
```
Black text/borders → 50-100
White background → 200-255
Board pieces/squares → varies
```

### Adaptive Threshold
```
White regions (200+) → 255 (white)
Gray regions (100-200) → depends on neighborhood
Dark regions (<100) → 0 (black)

Result: Board becomes mostly white, text mostly black
```

### Contour Finding
```
Finds boundaries around:
- Each letter in text → small contours
- Page border → huge contour
- Board outline → medium contour ← GOOD!
- Individual pieces → small contours
```

### Filtering

| Contour | Area % | Aspect | Solidity | Result |
|---------|--------|--------|----------|--------|
| "A" (letter) | 0.0001 | 0.6 | 0.8 | ✗ Too small |
| "The" (word) | 0.005 | 2.5 | 0.5 | ✗ Bad aspect & solidity |
| Page border | 0.99 | 1.0 | 0.95 | ✗ Too large |
| **Chess board** | **0.25** | **1.0** | **0.85** | **✓ KEEP** |
| Piece detail | 0.0003 | 1.1 | 0.7 | ✗ Too small |

### Output
```python
DetectedBoard(
    bbox=(100, 150, 400, 400),  # x, y, width, height
    confidence=0.77,             # 0.8 × 1.0 × 0.96
    ...
)
```

---

## Adjusting Parameters

If detection isn't working well:

```python
detect_boards(
    image,
    min_board_ratio=0.05,      # Boards smaller than this? Skip
    max_board_ratio=0.95,      # Boards larger than this? Skip
    aspect_tolerance=0.2,      # 0.1 = stricter (only squares)
                               # 0.3 = looser (allow rectangles)
)
```

### Tuning Examples

**If detecting text as boards:**
- Increase `aspect_tolerance` (require more square-like)
- Increase `min_board_ratio` (require larger objects)

**If missing boards:**
- Decrease `min_board_ratio` (accept smaller boards)
- Increase `aspect_tolerance` (allow more distorted boards)
- Tune Canny thresholds in `_detect_via_canny` (50, 150)

---

## Why Two Methods?

- **Adaptive Threshold**: Great for clear, high-contrast diagrams
- **Canny Edges**: Great for diagrams with subtle color variations or borders

By using both, we catch boards that work better with one method or the other, then deduplicate.

---

## What Could Go Wrong?

**Scanned PDF (low quality):**
- Noise makes contours fuzzy
- Solution: Increase Gaussian blur size from (5,5) to (7,7) or (9,9)

**Handwritten annotations on board:**
- Creates extra contours
- Solution: Increase solidity requirement (0.7 → 0.8)

**Board with many labels/notation:**
- Labels might be detected as separate contours
- Solution: Increase area tolerance or aspect tolerance

**Multiple boards on same page:**
- All get detected ✓
- Duplicates removed ✓
- Returned sorted by size ✓

---

## Performance

For a typical 150 DPI PDF page:
- Grayscale: instant
- Adaptive threshold: < 100ms
- Canny detection: < 100ms
- Filtering: < 10ms
- **Total: ~200ms per page**

Much faster than deep learning!
