"""Test script to visualize empty vs occupied square detection."""

import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from chess_scanner.core.board_detector import (
    detect_boards,
    extract_board_image,
    segment_into_squares,
    detect_occupied_squares,
    get_square_name,
)

# Test with sample images
test_dir = Path("tests/sample_boards")
test_images = list(test_dir.glob("*.png"))

if not test_images:
    print("No test images found in tests/sample_boards/")
    sys.exit(1)

print(f"Testing with {len(test_images)} images\n")

for img_path in test_images[:1]:  # Test first image
    print(f"Testing: {img_path.name}")
    
    # Load and detect boards
    img = Image.open(img_path)
    boards = detect_boards(img)
    
    print(f"  Found {len(boards)} boards")
    
    if boards:
        # Test first board
        board = boards[0]
        board_img = extract_board_image(img, board, target_size=512)
        
        # Detect occupied squares
        occupied = detect_occupied_squares(board_img, square_size=64)
        
        occupied_count = sum(occupied)
        empty_count = 64 - occupied_count
        
        print(f"  Occupied squares: {occupied_count}")
        print(f"  Empty squares: {empty_count}")
        
        # Show which squares are occupied
        occupied_names = [get_square_name(i) for i, occ in enumerate(occupied) if occ]
        print(f"  Occupied: {', '.join(occupied_names)}")
        
        print()
