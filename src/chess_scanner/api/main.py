"""FastAPI application for chess diagram annotation."""

import json
import base64
import json
import uuid
from io import BytesIO
from pathlib import Path
from typing import Annotated

import cv2
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
import sys

from chess_scanner.core.board_detector import (
    DetectedBoard,
    detect_boards,
    detect_occupied_squares,
    extract_board_image,
    get_square_name,
    segment_into_squares,
)
from chess_scanner.core.pdf_processor import load_pdf
from chess_scanner.utils.image_utils import cv2_to_pil

# Initialize FastAPI app
app = FastAPI(title="Chess Scanner - Annotation Tool")

# Add CORS middleware to allow all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Allow all hosts (important for LAN access)
app.add_middleware(
    TrustedHostMiddleware, 
    allowed_hosts=["*"]
)

# Set up paths
BASE_DIR = Path(__file__).parent.parent.parent.parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
ANNOTATIONS_DIR = DATA_DIR / "annotated"

# Create directories if they don't exist
TEMPLATES_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)
ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

# Templates
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# In-memory storage for current session
# In production, you'd use a proper database
session_data: dict = {}

# Piece labels
PIECE_LABELS = [
    ("K", "White King"),
    ("Q", "White Queen"),
    ("R", "White Rook"),
    ("B", "White Bishop"),
    ("N", "White Knight"),
    ("P", "White Pawn"),
    ("k", "Black King"),
    ("q", "Black Queen"),
    ("r", "Black Rook"),
    ("b", "Black Bishop"),
    ("n", "Black Knight"),
    ("p", "Black Pawn"),
    (".", "Empty"),
]


def image_to_base64(image: Image.Image | cv2.Mat) -> str:
    """Convert image to base64 string for embedding in HTML."""
    if isinstance(image, cv2.Mat) or isinstance(image, type(cv2.Mat)):
        image = cv2_to_pil(image)
    elif not isinstance(image, Image.Image):
        # Assume it's a numpy array
        image = cv2_to_pil(image)

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Main page - upload PDF or images."""
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "title": "Chess Scanner - Annotation Tool"},
    )


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a PDF or image file for processing."""
    session_id = str(uuid.uuid4())

    content = await file.read()

    # Determine file type and process
    filename = file.filename.lower()

    if filename.endswith(".pdf"):
        # Save temporarily and process
        temp_path = DATA_DIR / "raw" / f"{session_id}.pdf"
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_bytes(content)

        # Convert PDF to images
        images = load_pdf(temp_path, dpi=150)
        pages = [(i + 1, img) for i, img in enumerate(images)]

        # Clean up temp file
        temp_path.unlink()

    elif filename.endswith((".png", ".jpg", ".jpeg", ".webp")):
        # Single image
        img = Image.open(BytesIO(content))
        pages = [(1, img)]

    else:
        return JSONResponse(
            {"error": f"Unsupported file type: {filename}"},
            status_code=400,
        )

    # Detect boards on all pages
    all_boards = []
    for page_num, page_img in pages:
        boards = detect_boards(page_img)
        for board_idx, board in enumerate(boards):
            board_img = extract_board_image(page_img, board, target_size=512)
            squares = segment_into_squares(board_img, square_size=64)
            
            # Detect which squares are occupied
            occupied = detect_occupied_squares(board_img, square_size=64)

            all_boards.append({
                "page": page_num,
                "board_idx": board_idx,
                "board_image": image_to_base64(board_img),
                "squares": [image_to_base64(sq) for sq in squares],
                "labels": ["." for _ in range(64)],  # Initialize as empty
                "occupied": occupied,  # Track which squares have pieces
                "bbox": board.bbox,
            })

    # Store in session
    session_data[session_id] = {
        "filename": file.filename,
        "boards": all_boards,
        "current_board": 0,
    }

    # Calculate size of session data
    session_size_bytes = len(json.dumps(session_data[session_id], default=str).encode('utf-8'))
    
    print(f"Session {session_id} created with {len(all_boards)} boards")
    print(f"  Memory usage: {session_size_bytes / (1024*1024):.2f} MB")
    print(f"  Boards: {len(all_boards)}")

    return RedirectResponse(
        url=f"/annotate/{session_id}",
        status_code=303,
    )


@app.get("/annotate/{session_id}", response_class=HTMLResponse)
async def annotate(request: Request, session_id: str):
    """Annotation interface for a session."""
    if session_id not in session_data:
        return RedirectResponse(url="/")

    data = session_data[session_id]
    boards = data["boards"]
    current = data["current_board"]

    if not boards:
        return templates.TemplateResponse(
            "no_boards.html",
            {"request": request, "filename": data["filename"]},
        )

    board = boards[current]

    return templates.TemplateResponse(
        "annotate.html",
        {
            "request": request,
            "session_id": session_id,
            "filename": data["filename"],
            "board": board,
            "current_board": current,
            "total_boards": len(boards),
            "piece_labels": PIECE_LABELS,
            "square_names": [get_square_name(i) for i in range(64)],
        },
    )


@app.post("/annotate/{session_id}/save")
async def save_annotation(
    session_id: str,
    labels: Annotated[str, Form()],
):
    """Save annotations for current board."""
    if session_id not in session_data:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    data = session_data[session_id]
    current = data["current_board"]
    board = data["boards"][current]

    # Parse and save labels for current board
    parsed_labels = json.loads(labels)
    board["labels"] = parsed_labels

    return JSONResponse({"status": "saved"})


@app.get("/annotate/{session_id}/next")
async def next_board(session_id: str):
    """Move to next board."""
    if session_id not in session_data:
        return RedirectResponse(url="/")

    data = session_data[session_id]
    if data["current_board"] < len(data["boards"]) - 1:
        data["current_board"] += 1

    return RedirectResponse(
        url=f"/annotate/{session_id}",
        status_code=303,
    )


@app.get("/annotate/{session_id}/prev")
async def prev_board(session_id: str):
    """Move to previous board."""
    if session_id not in session_data:
        return RedirectResponse(url="/")

    data = session_data[session_id]
    if data["current_board"] > 0:
        data["current_board"] -= 1

    return RedirectResponse(
        url=f"/annotate/{session_id}",
        status_code=303,
    )


@app.post("/annotate/{session_id}/export")
async def export_annotations(session_id: str):
    """Export all annotations to files."""
    if session_id not in session_data:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    data = session_data[session_id]
    export_dir = ANNOTATIONS_DIR / session_id
    export_dir.mkdir(parents=True, exist_ok=True)

    # Save each annotated square as an image with its label
    manifest = []

    for board in data["boards"]:
        # Check if this board has been annotated (has at least one non-empty label)
        has_annotations = any(label != "." for label in board["labels"])
        if not has_annotations:
            # Skip boards that haven't been annotated
            continue

        for i, (square_b64, label) in enumerate(zip(board["squares"], board["labels"])):
            # Skip empty squares
            if label == ".":
                continue

            # Decode and save square image
            square_data = base64.b64decode(square_b64)
            square_img = Image.open(BytesIO(square_data))

            filename = f"page{board['page']}_board{board['board_idx']}_{get_square_name(i)}_{label}.png"
            filepath = export_dir / filename
            square_img.save(filepath)

            manifest.append({
                "filename": filename,
                "label": label,
                "page": board["page"],
                "board": board["board_idx"],
                "square": get_square_name(i),
            })

    # Save manifest
    manifest_path = export_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    return JSONResponse({
        "status": "exported",
        "path": str(export_dir),
        "count": len(manifest),
    })


# Mount static files
try:
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
except RuntimeError:
    pass  # Static directory might not exist yet
