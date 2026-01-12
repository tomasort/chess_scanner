# Chess Scanner Development Plan

This document outlines the step-by-step development plan for the Chess Diagram Scanner project, including technical decisions, potential challenges, and recommendations.

---

## Table of Contents

1. [Sprint 1: Foundation (COMPLETED)](#sprint-1-foundation-completed)
2. [Project Analysis and Feedback](#project-analysis-and-feedback)
3. [Phase 1: Project Setup](#phase-1-project-setup)
4. [Phase 2: Data Collection and Annotation](#phase-2-data-collection-and-annotation)
5. [Phase 3: PDF Processing Pipeline](#phase-3-pdf-processing-pipeline)
6. [Phase 4: Chessboard Detection](#phase-4-chessboard-detection)
7. [Phase 5: Board Extraction and Grid Segmentation](#phase-5-board-extraction-and-grid-segmentation)
8. [Phase 6: Piece Classification](#phase-6-piece-classification)
9. [Phase 7: FEN Generation and Validation](#phase-7-fen-generation-and-validation)
10. [Phase 8: API and Interface](#phase-8-api-and-interface)
11. [Phase 9: Testing and Refinement](#phase-9-testing-and-refinement)
12. [Estimated Timeline](#estimated-timeline)
13. [Appendix: Technical Notes](#appendix-technical-notes)

---

## Sprint 1: Foundation (COMPLETED)

### Revised Approach: Annotation AFTER Detection

The original plan had data annotation in Phase 2, before building the detection pipeline.
We revised this to build the detection and segmentation first, which enables a much
better annotation workflow:

**Why this is better:**
1. The annotation UI shows exactly what the model will see (64x64 square crops)
2. No manual cropping required - just click squares and label them
3. Faster annotation with keyboard shortcuts
4. Automatic export in the correct format for training

### What Was Built

1. **Project Setup**
   - uv-managed Python project with pyproject.toml
   - All dependencies installed (torch, opencv, fastapi, etc.)
   - Directory structure created

2. **PDF Processing** (`src/chess_scanner/core/pdf_processor.py`)
   - Load PDF files and convert to PIL Images
   - Memory-efficient page-by-page processing
   - Configurable DPI

3. **Board Detection** (`src/chess_scanner/core/board_detector.py`)
   - Classical CV approach using adaptive thresholding and Canny edges
   - Contour filtering by area, aspect ratio, and solidity
   - Multiple board detection per page
   - Duplicate removal via IoU

4. **Square Segmentation** (in `board_detector.py`)
   - Extract detected boards as images
   - Segment into 64 individual squares
   - Square naming utilities (algebraic notation)

5. **Annotation UI** (`src/chess_scanner/api/main.py` + templates)
   - Upload PDF or image files
   - Visual grid of all 64 squares
   - Click-to-select + piece buttons to label
   - Keyboard shortcuts for fast annotation:
     - K/Q/R/B/N/P for white pieces
     - Shift+key for black pieces
     - Space or . for empty
     - Tab to move to next square
   - Export to labeled PNG files with manifest

6. **CLI** (`src/chess_scanner/cli.py`)
   - `chess-scanner serve` - Start annotation server
   - `chess-scanner scan <pdf>` - Quick board detection

### How to Use

```bash
# Activate the environment
source .venv/bin/activate

# Start the annotation server
chess-scanner serve

# Or with uv
uv run chess-scanner serve
```

Then open http://127.0.0.1:8000 and upload a PDF.

### Next Steps (Sprint 2)

1. **Test board detection** on your actual PDFs
   - If detection fails, we may need to tune parameters or add YOLO

2. **Annotate training data** using the UI
   - Target: 200+ examples per piece type
   - Export creates `data/annotated/<session_id>/` with labeled PNGs

3. **Train piece classifier**
   - Simple CNN architecture
   - Use exported annotated squares as training data

---

## Project Analysis and Feedback

### Your Approach - What Works Well

1. **PDF to image conversion** - Correct approach. Using pdf2image (backed by Poppler) is the standard way to render PDF pages as images in Python.

2. **Deep learning for piece recognition** - Good choice. Chess pieces have distinct shapes but can vary significantly between fonts/styles. A CNN classifier will generalize better than template matching.

3. **Grid-based coordinate extraction** - Excellent insight. Once you have a properly aligned chessboard, you can simply divide it into an 8x8 grid. This is much simpler than trying to detect each piece's position individually.

4. **Two-stage approach (detect board, then classify pieces)** - This is the correct architecture. Separating these concerns makes each model simpler and more accurate.

### Suggested Improvements

1. **Board Detection Method**

   Your idea of using YOLO for "simple shapes" is on the right track, but I would suggest a hybrid approach:
   
   - **Option A (Recommended for your case)**: Start with classical CV (contour detection, Hough lines) since chessboards have very regular geometry. This may be sufficient given that chess diagrams in books are typically clean and high-contrast.
   
   - **Option B**: Use YOLOv8 if classical methods fail. This requires annotated training data but handles more varied layouts.
   
   - **Hybrid**: Use classical CV first, fall back to YOLO for difficult cases.

   Since your PDFs have "similar looking pieces," the diagrams are likely from the same source/font, making classical CV a strong candidate.

2. **Simplifying Shapes is Unnecessary**

   You mentioned "using computer vision to simplify the shapes." This is not necessary. Modern CNNs handle raw pixel data very well. Pre-processing like edge detection or shape simplification can actually remove useful information (like color/shading differences between black and white pieces).

   What you SHOULD do:
   - Normalize image size (resize all squares to 64x64 or similar)
   - Normalize brightness/contrast
   - Convert to grayscale OR keep RGB (test both)

3. **Missing Step: Board Orientation Detection**

   Chess diagrams can be shown from either White's or Black's perspective. You need to detect which side is "down." Options:
   - Look for rank/file labels (a-h, 1-8) on the board edges
   - Use the starting position assumption (pawns on 2nd and 7th ranks)
   - Ask the user to specify or verify

4. **Missing Step: Perspective Correction**

   If the board is photographed at an angle (less common in PDFs, but possible), you need perspective correction. For clean PDF diagrams, this is likely unnecessary, but worth considering.

5. **Missing Step: Square Color Detection**

   Knowing which squares are light vs. dark helps with:
   - Verifying correct board alignment
   - Distinguishing piece colors in low-contrast images
   - Detecting board orientation

6. **Data Annotation Strategy**

   For piece classification, you have two options:
   
   - **Manual annotation**: Crop individual squares and label them. Time-consuming but accurate.
   
   - **Semi-automated**: If you have ANY PDF where you know the position (e.g., it shows a famous game), you can auto-generate labels from the known FEN. This dramatically speeds up annotation.

7. **Consider Existing Datasets**

   Before annotating from scratch, check if existing chess piece datasets work for your use case:
   - chesscog dataset (academic)
   - Various Kaggle chess datasets
   
   You may be able to fine-tune rather than train from scratch.

---

## Phase 1: Project Setup

### Tasks

1. **Initialize the project with uv**
   ```bash
   mkdir chess_scanner
   cd chess_scanner
   uv init
   ```

2. **Set up project structure**
   Create the directory structure outlined in README.md.

3. **Configure pyproject.toml**
   ```toml
   [project]
   name = "chess-scanner"
   version = "0.1.0"
   description = "Extract chess positions from PDF diagrams"
   requires-python = ">=3.11"
   dependencies = [
       "torch>=2.0.0",
       "torchvision>=0.15.0",
       "ultralytics>=8.0.0",
       "opencv-python>=4.8.0",
       "pdf2image>=1.16.0",
       "pillow>=10.0.0",
       "numpy>=1.24.0",
       "fastapi>=0.100.0",
       "uvicorn>=0.23.0",
       "python-multipart>=0.0.6",
       "jinja2>=3.1.0",
       "python-chess>=1.999",
       "typer>=0.9.0",
   ]

   [project.optional-dependencies]
   dev = [
       "pytest>=7.0.0",
       "pytest-cov>=4.0.0",
       "ruff>=0.1.0",
       "ipykernel>=6.0.0",
       "jupyter>=1.0.0",
       "matplotlib>=3.7.0",
   ]

   [project.scripts]
   chess-scanner = "chess_scanner.cli:main"
   ```

4. **Install dependencies**
   ```bash
   uv pip install -e ".[dev]"
   ```

5. **Set up version control**
   ```bash
   git init
   echo ".venv/\n__pycache__/\n*.pyc\ndata/raw/\ndata/models/*.pt\n.DS_Store" > .gitignore
   ```

### Deliverables
- Working Python environment
- Project structure created
- All dependencies installed

---

## Phase 2: Data Collection and Annotation

### Tasks

1. **Organize raw PDF files**
   - Place your chess PDFs in `data/raw/`
   - Create a spreadsheet tracking which PDFs you have and their characteristics

2. **Convert PDFs to images for exploration**
   ```python
   from pdf2image import convert_from_path
   
   images = convert_from_path("data/raw/chess_book.pdf", dpi=200)
   for i, img in enumerate(images):
       img.save(f"data/processed/page_{i:04d}.png")
   ```

3. **Explore the data in a Jupyter notebook**
   - Examine image quality, diagram styles, piece designs
   - Note any challenging cases (rotated boards, annotations, arrows)
   - Document findings in `notebooks/01_data_exploration.ipynb`

4. **Annotate chessboards for detection (if using YOLO)**
   
   Use a tool like:
   - **LabelImg** - Simple, desktop-based
   - **CVAT** - Web-based, more features
   - **Roboflow** - Cloud-based, handles format conversion
   
   Annotation format: YOLO format (class x_center y_center width height)
   
   Target: 100-200 annotated pages should be sufficient for board detection.

5. **Annotate pieces for classification**
   
   This is the more time-consuming part. Strategy:
   
   a. Manually crop 50-100 examples of each piece type from your PDFs
   b. If you have PDFs with known positions, use semi-automated labeling
   c. Apply data augmentation to expand the dataset
   
   Classes (13 total):
   - White: King (K), Queen (Q), Rook (R), Bishop (B), Knight (N), Pawn (P)
   - Black: King (k), Queen (q), Rook (r), Bishop (b), Knight (n), Pawn (p)
   - Empty square (both light and dark)

   Target: 200+ examples per class minimum, 500+ preferred.

6. **Split data into train/validation/test sets**
   - Train: 70%
   - Validation: 15%
   - Test: 15%
   
   Important: Split by SOURCE PDF, not by individual images. This prevents data leakage.

### Deliverables
- Organized dataset structure
- Annotated board detection data (if using YOLO)
- Annotated piece classification data
- Data exploration notebook with findings

### Potential Challenges
- Annotation is time-consuming. Consider starting with a small dataset and iterating.
- Different chess fonts may require separate fine-tuning.

---

## Phase 3: PDF Processing Pipeline

### Tasks

1. **Create PDF processor module**
   
   File: `src/chess_scanner/core/pdf_processor.py`
   
   Functions needed:
   - `load_pdf(path: str) -> list[Image]` - Convert PDF to PIL images
   - `preprocess_page(image: Image) -> np.ndarray` - Prepare for detection
   
   Implementation notes:
   - Use DPI of 150-200 for good balance of quality and speed
   - Consider memory management for large PDFs (process page by page)

2. **Handle various PDF types**
   - Scanned vs. digital PDFs
   - Color vs. grayscale
   - Different page sizes

3. **Add image preprocessing utilities**
   
   File: `src/chess_scanner/utils/image_utils.py`
   
   Functions:
   - `normalize_image(img)` - Consistent brightness/contrast
   - `to_grayscale(img)` - Convert to grayscale
   - `resize_image(img, size)` - Resize maintaining aspect ratio

### Deliverables
- Working PDF to image conversion
- Image preprocessing utilities
- Test notebook demonstrating functionality

---

## Phase 4: Chessboard Detection

### Approach A: Classical Computer Vision (Recommended First)

This approach works well for clean, printed chess diagrams.

1. **Implement contour-based detection**
   
   File: `src/chess_scanner/core/board_detector.py`
   
   Algorithm:
   ```
   1. Convert to grayscale
   2. Apply adaptive thresholding
   3. Find contours
   4. Filter contours by:
      - Approximate shape (should be quadrilateral)
      - Aspect ratio (close to 1:1 for square board)
      - Area (reasonable size relative to page)
   5. Return bounding boxes of detected boards
   ```

2. **Implement Hough line detection (alternative)**
   
   Algorithm:
   ```
   1. Edge detection (Canny)
   2. Hough line transform
   3. Find grid pattern (9 horizontal + 9 vertical lines)
   4. Compute intersection points
   5. Extract board region
   ```

3. **Test on your PDFs**
   - Document success rate
   - Identify failure cases

### Approach B: YOLOv8 Detection (If Classical Fails)

1. **Prepare YOLO training data**
   - Convert annotations to YOLO format
   - Create data.yaml configuration

2. **Train YOLOv8 model**
   ```python
   from ultralytics import YOLO
   
   model = YOLO("yolov8n.pt")  # Start with nano model
   model.train(data="data/board_detection/data.yaml", epochs=100)
   ```

3. **Integrate into pipeline**
   
   File: `src/chess_scanner/models/yolo_detector.py`

### Deliverables
- Board detection module (at least one approach working)
- Evaluation metrics on test set
- Notebook demonstrating detection results

### Success Criteria
- 95%+ detection rate on clean diagrams
- Handles multiple boards per page
- Returns accurate bounding boxes

---

## Phase 5: Board Extraction and Grid Segmentation

### Tasks

1. **Extract and align detected boards**
   
   Once you have a bounding box:
   ```python
   def extract_board(image, bbox):
       x, y, w, h = bbox
       board_img = image[y:y+h, x:x+w]
       # Resize to standard size (e.g., 512x512)
       board_img = cv2.resize(board_img, (512, 512))
       return board_img
   ```

2. **Implement perspective correction (if needed)**
   
   If boards are at an angle:
   ```python
   def correct_perspective(image, corners):
       # corners: 4 corner points of the board
       dst_corners = np.array([[0, 0], [512, 0], [512, 512], [0, 512]])
       matrix = cv2.getPerspectiveTransform(corners, dst_corners)
       return cv2.warpPerspective(image, matrix, (512, 512))
   ```

3. **Segment into 64 squares**
   
   ```python
   def segment_squares(board_img):
       """Returns list of 64 square images, a1 to h8."""
       squares = []
       square_size = board_img.shape[0] // 8
       
       for row in range(8):
           for col in range(8):
               x = col * square_size
               y = row * square_size
               square = board_img[y:y+square_size, x:x+square_size]
               squares.append(square)
       
       return squares
   ```

4. **Handle board orientation**
   
   Implement detection of board orientation:
   - Check for coordinate labels on edges
   - Use piece distribution heuristics
   - Add option for manual override

5. **Square preprocessing for classification**
   
   ```python
   def preprocess_square(square_img):
       # Resize to model input size
       square = cv2.resize(square_img, (64, 64))
       # Normalize pixel values
       square = square.astype(np.float32) / 255.0
       return square
   ```

### Deliverables
- Board extraction and alignment module
- Grid segmentation producing 64 individual squares
- Orientation detection (at least basic)
- Notebook showing segmented squares

---

## Phase 6: Piece Classification

### Tasks

1. **Design CNN architecture**
   
   File: `src/chess_scanner/models/piece_cnn.py`
   
   Recommended architecture (simple but effective):
   ```python
   import torch.nn as nn
   
   class PieceClassifier(nn.Module):
       def __init__(self, num_classes=13):
           super().__init__()
           self.features = nn.Sequential(
               nn.Conv2d(3, 32, 3, padding=1),
               nn.ReLU(),
               nn.MaxPool2d(2),
               nn.Conv2d(32, 64, 3, padding=1),
               nn.ReLU(),
               nn.MaxPool2d(2),
               nn.Conv2d(64, 128, 3, padding=1),
               nn.ReLU(),
               nn.MaxPool2d(2),
               nn.Conv2d(128, 256, 3, padding=1),
               nn.ReLU(),
               nn.AdaptiveAvgPool2d(1),
           )
           self.classifier = nn.Sequential(
               nn.Flatten(),
               nn.Dropout(0.5),
               nn.Linear(256, num_classes),
           )
       
       def forward(self, x):
           x = self.features(x)
           x = self.classifier(x)
           return x
   ```
   
   Alternative: Use a pretrained model (ResNet18) and fine-tune:
   ```python
   from torchvision import models
   
   model = models.resnet18(pretrained=True)
   model.fc = nn.Linear(512, 13)
   ```

2. **Implement data loading**
   
   ```python
   from torch.utils.data import Dataset, DataLoader
   from torchvision import transforms
   
   class ChessPieceDataset(Dataset):
       def __init__(self, image_paths, labels, transform=None):
           self.image_paths = image_paths
           self.labels = labels
           self.transform = transform
       
       def __getitem__(self, idx):
           image = Image.open(self.image_paths[idx])
           if self.transform:
               image = self.transform(image)
           return image, self.labels[idx]
   ```

3. **Implement data augmentation**
   
   ```python
   train_transform = transforms.Compose([
       transforms.Resize((64, 64)),
       transforms.RandomRotation(5),
       transforms.ColorJitter(brightness=0.2, contrast=0.2),
       transforms.ToTensor(),
       transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
   ])
   ```

4. **Create training script**
   
   File: `scripts/train_classifier.py`
   
   Include:
   - Training loop with validation
   - Learning rate scheduling
   - Early stopping
   - Model checkpointing
   - Logging (accuracy, loss curves)

5. **Train the model**
   
   ```bash
   python scripts/train_classifier.py \
       --data-dir data/pieces \
       --epochs 50 \
       --batch-size 32 \
       --lr 0.001
   ```

6. **Evaluate and iterate**
   - Confusion matrix analysis
   - Identify commonly confused pieces (e.g., bishop vs. pawn)
   - Add more training data for difficult cases

### Deliverables
- Piece classifier model
- Training script
- Trained model weights saved to `data/models/`
- Evaluation notebook with metrics and confusion matrix

### Success Criteria
- 98%+ accuracy on test set
- Good generalization to unseen diagram styles

---

## Phase 7: FEN Generation and Validation

### Tasks

1. **Implement FEN generator**
   
   File: `src/chess_scanner/core/fen_generator.py`
   
   ```python
   PIECE_MAP = {
       0: 'K', 1: 'Q', 2: 'R', 3: 'B', 4: 'N', 5: 'P',
       6: 'k', 7: 'q', 8: 'r', 9: 'b', 10: 'n', 11: 'p',
       12: None  # Empty
   }
   
   def predictions_to_fen(predictions):
       """
       predictions: list of 64 class indices (a8, b8, ..., h8, a7, ..., h1)
       Returns: FEN string for the position
       """
       fen_rows = []
       for row in range(8):
           fen_row = ""
           empty_count = 0
           for col in range(8):
               idx = row * 8 + col
               piece = PIECE_MAP[predictions[idx]]
               if piece is None:
                   empty_count += 1
               else:
                   if empty_count > 0:
                       fen_row += str(empty_count)
                       empty_count = 0
                   fen_row += piece
           if empty_count > 0:
               fen_row += str(empty_count)
           fen_rows.append(fen_row)
       
       return "/".join(fen_rows)
   ```

2. **Validate FEN using python-chess**
   
   ```python
   import chess
   
   def validate_fen(fen):
       try:
           board = chess.Board(fen)
           return board.is_valid()
       except:
           return False
   ```

3. **Add confidence thresholds**
   
   Flag positions where the model is uncertain:
   ```python
   def get_predictions_with_confidence(model, squares):
       with torch.no_grad():
           outputs = model(squares)
           probs = torch.softmax(outputs, dim=1)
           confidences, predictions = probs.max(dim=1)
       
       low_confidence = confidences < 0.8
       return predictions, confidences, low_confidence
   ```

4. **Handle edge cases**
   - Diagrams with annotations (arrows, highlights)
   - Partial boards (diagram showing only part of position)
   - Non-standard piece designs

### Deliverables
- FEN generation module
- Validation utilities
- Confidence scoring

---

## Phase 8: API and Interface

### Tasks

1. **Create FastAPI application**
   
   File: `src/chess_scanner/api/main.py`
   
   ```python
   from fastapi import FastAPI, UploadFile, File
   from fastapi.staticfiles import StaticFiles
   from fastapi.templating import Jinja2Templates
   
   app = FastAPI(title="Chess Scanner API")
   
   app.mount("/static", StaticFiles(directory="static"), name="static")
   templates = Jinja2Templates(directory="templates")
   ```

2. **Implement API endpoints**
   
   File: `src/chess_scanner/api/routes.py`
   
   Endpoints:
   - `POST /api/scan` - Upload PDF, return detected positions
   - `GET /api/status/{job_id}` - Check processing status (for large files)
   - `GET /api/result/{job_id}` - Get results

3. **Create web interface**
   
   Simple HTML pages using HTMX:
   - Upload page with drag-and-drop
   - Results page showing detected boards and FEN
   - Option to edit/correct detected positions

4. **Implement CLI**
   
   File: `src/chess_scanner/cli.py`
   
   ```python
   import typer
   
   app = typer.Typer()
   
   @app.command()
   def scan(
       pdf_path: str,
       output: str = "output/",
       format: str = "json"
   ):
       """Scan a PDF for chess diagrams."""
       # Implementation
   
   @app.command()
   def serve(port: int = 8000):
       """Start the web server."""
       import uvicorn
       uvicorn.run("chess_scanner.api.main:app", port=port, reload=True)
   ```

### Deliverables
- Working FastAPI backend
- Simple web interface
- CLI tool
- API documentation (auto-generated by FastAPI)

---

## Phase 9: Testing and Refinement

### Tasks

1. **Write unit tests**
   
   ```python
   # tests/test_fen_generator.py
   def test_starting_position():
       predictions = [...] # Known starting position
       fen = predictions_to_fen(predictions)
       assert fen == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
   ```

2. **Write integration tests**
   - Test full pipeline on sample PDFs
   - Verify API endpoints

3. **Performance optimization**
   - Batch processing for multiple squares
   - GPU acceleration for inference
   - Caching for repeated processing

4. **Error handling and logging**
   - Graceful handling of corrupt PDFs
   - Informative error messages
   - Processing logs for debugging

5. **Documentation**
   - API documentation
   - Usage examples
   - Troubleshooting guide

### Deliverables
- Test suite with good coverage
- Optimized pipeline
- Complete documentation

---

## Estimated Timeline

| Phase | Description | Estimated Duration |
|-------|-------------|-------------------|
| 1 | Project Setup | 1 day |
| 2 | Data Collection and Annotation | 3-7 days |
| 3 | PDF Processing Pipeline | 1-2 days |
| 4 | Chessboard Detection | 2-4 days |
| 5 | Board Extraction and Segmentation | 1-2 days |
| 6 | Piece Classification | 3-5 days |
| 7 | FEN Generation | 1 day |
| 8 | API and Interface | 2-3 days |
| 9 | Testing and Refinement | 2-3 days |

**Total: 2-4 weeks** depending on annotation time and iteration cycles.

---

## Appendix: Technical Notes

### A. Why Not End-to-End Deep Learning?

You might wonder why we do not train a single model to go from image directly to FEN. Reasons:

1. **Data efficiency**: The two-stage approach requires less training data
2. **Interpretability**: Easier to debug when you can see intermediate results
3. **Modularity**: Can improve each component independently
4. **Transfer learning**: Piece classifier can leverage existing chess datasets

### B. Handling Different Chess Piece Styles

Chess diagrams use different piece designs:
- Figurine (pictorial pieces)
- Text-based (K, Q, R, B, N, P)
- Various fonts (Merida, Leipzig, etc.)

If your PDFs use different styles:
1. Train separate classifiers for each style
2. Add a style detection step
3. Or train a single robust classifier with examples from all styles

### C. Alternative Approaches Worth Considering

1. **Template Matching**: If all your PDFs use identical piece graphics, template matching might work without any machine learning.

2. **OCR for Text-Based Diagrams**: If diagrams use text notation, Tesseract OCR might be simpler.

3. **Existing Tools**: Check if existing tools like chessvision.ai or similar services meet your needs before building from scratch.

### D. GPU Requirements

- Board detection (YOLO): Benefits from GPU, but CPU is acceptable for inference
- Piece classification: Small model, runs fine on CPU
- Training: GPU strongly recommended (10-100x faster)

If you do not have a GPU, consider:
- Google Colab (free GPU access)
- Lambda Labs, Vast.ai (cloud GPU rental)
- Training on smaller datasets first

### E. Useful Resources

- Ultralytics YOLOv8 documentation: https://docs.ultralytics.com/
- PyTorch tutorials: https://pytorch.org/tutorials/
- OpenCV documentation: https://docs.opencv.org/
- python-chess library: https://python-chess.readthedocs.io/
- FastAPI documentation: https://fastapi.tiangolo.com/

---

## Next Steps

1. Set up the project structure (Phase 1)
2. Gather your PDFs and begin data exploration (Phase 2)
3. Start with classical CV for board detection - it may be sufficient
4. Iterate based on results

Good luck with the project!
