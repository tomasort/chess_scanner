# Chess Diagram Scanner

A computer vision application that extracts chess positions from PDF documents containing chess diagrams and converts them to standard chess notation formats (FEN/PGN).

### Overview

This tool processes PDF files containing chess diagrams (commonly found in chess books, puzzles, and educational materials), detects the chessboards within each page, identifies the pieces on each board, and outputs the position in machine-readable formats.

## Features

- PDF processing with multi-page support
- Multiple chessboard detection per page
- Chess piece recognition using deep learning
- Position extraction with board coordinate mapping
- Output in FEN (Forsyth-Edwards Notation) format
- Batch processing capabilities
- Simple REST API for integration
- Web interface for manual uploads and verification

## Architecture

The pipeline consists of the following stages:

```
PDF Input
    |
    v
Page Rendering (pdf2image)
    |
    v
Chessboard Detection (YOLOv8 or contour detection)
    |
    v
Board Extraction and Perspective Correction
    |
    v
Square Segmentation (grid-based splitting)
    |
    v
Piece Classification (CNN classifier)
    |
    v
FEN Generation
    |
    v
Output (JSON/FEN/PGN)
```

## Technical Stack

- **Python 3.11+** - Core language
- **uv** - Package and project management
- **PyTorch** - Deep learning framework
- **Ultralytics YOLOv8** - Object detection for chessboard localization
- **OpenCV** - Image processing and classical CV techniques
- **pdf2image** - PDF to image conversion
- **Pillow** - Image manipulation
- **FastAPI** - REST API backend
- **HTMX + Jinja2** - Simple frontend (minimal JavaScript)

## Installation

### Prerequisites

- Python 3.11 or higher
- uv package manager
- Poppler (for pdf2image)

On macOS:
```bash
brew install poppler
```

On Ubuntu/Debian:
```bash
sudo apt-get install poppler-utils
```

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/chess_scanner.git
cd chess_scanner

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate
uv pip install -e .
```

## Usage

### Command Line Interface

```bash
# Process a single PDF
chess-scanner scan document.pdf --output results/

# Process multiple PDFs
chess-scanner scan *.pdf --output results/

# Process with specific output format
chess-scanner scan document.pdf --format fen --output positions.txt
```

### Python API

```python
from chess_scanner import ChessScanner

scanner = ChessScanner()

# Process a PDF file
results = scanner.process_pdf("chess_puzzles.pdf")

for page_num, boards in results.items():
    for board_idx, position in enumerate(boards):
        print(f"Page {page_num}, Board {board_idx + 1}: {position.fen}")
```

### REST API

Start the server:
```bash
chess-scanner serve --port 8000
```

Upload a PDF:
```bash
curl -X POST -F "file=@document.pdf" http://localhost:8000/api/scan
```

### Web Interface

Navigate to `http://localhost:8000` after starting the server to access the web interface for uploading PDFs and viewing results.

## Project Structure

```
chess_scanner/
├── src/
│   └── chess_scanner/
│       ├── __init__.py
│       ├── cli.py              # Command line interface
│       ├── api/
│       │   ├── __init__.py
│       │   ├── main.py         # FastAPI application
│       │   └── routes.py       # API endpoints
│       ├── core/
│       │   ├── __init__.py
│       │   ├── scanner.py      # Main scanner orchestration
│       │   ├── pdf_processor.py    # PDF to image conversion
│       │   ├── board_detector.py   # Chessboard detection
│       │   ├── piece_classifier.py # Piece recognition
│       │   └── fen_generator.py    # FEN string generation
│       ├── models/
│       │   ├── __init__.py
│       │   ├── yolo_detector.py    # YOLO-based detection
│       │   └── piece_cnn.py        # CNN for piece classification
│       └── utils/
│           ├── __init__.py
│           ├── image_utils.py
│           └── chess_utils.py
├── data/
│   ├── raw/                    # Original PDFs for training
│   ├── annotated/              # Annotated training data
│   ├── processed/              # Processed images
│   └── models/                 # Trained model weights
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_board_detection.ipynb
│   ├── 03_piece_classification.ipynb
│   └── 04_pipeline_testing.ipynb
├── templates/                  # Jinja2 HTML templates
├── static/                     # Static assets (CSS, JS)
├── tests/
│   ├── __init__.py
│   ├── test_board_detector.py
│   ├── test_piece_classifier.py
│   └── test_fen_generator.py
├── scripts/
│   ├── annotate_boards.py      # Helper for data annotation
│   ├── train_detector.py       # Train board detection model
│   └── train_classifier.py     # Train piece classifier
├── pyproject.toml
├── README.md
└── DEVELOPMENT_PLAN.md
```

## Model Training

### Board Detection

The board detection model is trained on annotated PDF pages with bounding boxes around chessboards. We use YOLOv8 for this task.

```bash
# Prepare training data
python scripts/prepare_board_data.py

# Train the detector
python scripts/train_detector.py --epochs 100 --batch-size 16
```

### Piece Classification

The piece classifier is a CNN trained on cropped square images containing individual pieces or empty squares. There are 13 classes: 6 white pieces, 6 black pieces, and empty square.

```bash
# Prepare training data
python scripts/prepare_piece_data.py

# Train the classifier
python scripts/train_classifier.py --epochs 50 --batch-size 32
```

## Output Formats

### FEN (Forsyth-Edwards Notation)

Standard chess position notation:
```
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
```

### JSON

```json
{
  "page": 1,
  "board_index": 0,
  "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
  "confidence": 0.95,
  "bounding_box": [100, 150, 400, 450]
}
```

## Limitations

- Works best with printed chess diagrams (not handwritten)
- Assumes standard piece iconography (figurine algebraic notation)
- Board orientation detection may require manual verification
- Very low resolution or heavily compressed PDFs may reduce accuracy

## Contributing

Contributions are welcome. Please read the development plan in DEVELOPMENT_PLAN.md before starting.

## License

MIT License
