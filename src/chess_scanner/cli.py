"""Command-line interface for chess scanner."""

import typer

app = typer.Typer(
    name="chess-scanner",
    help="Extract chess positions from PDF diagrams",
)


@app.command()
def serve(
    port: int = typer.Option(8000, "--port", "-p", help="Port to run the server on"),
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    reload: bool = typer.Option(True, "--reload", "-r", help="Enable auto-reload"),
):
    """Start the annotation web server."""
    import uvicorn

    typer.echo(f"Starting Chess Scanner annotation server at http://{host}:{port}")
    uvicorn.run(
        "chess_scanner.api.main:app",
        host=host,
        port=port,
        reload=reload,
        timeout_keep_alive=75,
        limit_concurrency=None,
        backlog=2048,
    )


@app.command()
def scan(
    pdf_path: str = typer.Argument(..., help="Path to PDF file"),
    output: str = typer.Option("output", "--output", "-o", help="Output directory"),
    dpi: int = typer.Option(150, "--dpi", help="DPI for PDF rendering"),
):
    """Scan a PDF and detect chessboards (saves board images)."""
    from pathlib import Path

    from PIL import Image

    from chess_scanner.core.board_detector import detect_boards, extract_board_image
    from chess_scanner.core.pdf_processor import load_pdf
    from chess_scanner.utils.image_utils import cv2_to_pil

    pdf_path = Path(pdf_path)
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not pdf_path.exists():
        typer.echo(f"Error: File not found: {pdf_path}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Loading {pdf_path}...")
    images = load_pdf(pdf_path, dpi=dpi)

    total_boards = 0
    for page_num, page_img in enumerate(images, 1):
        boards = detect_boards(page_img)
        typer.echo(f"Page {page_num}: Found {len(boards)} board(s)")

        for board_idx, board in enumerate(boards):
            board_img = extract_board_image(page_img, board, target_size=512)
            pil_img = cv2_to_pil(board_img)

            filename = f"{pdf_path.stem}_page{page_num}_board{board_idx + 1}.png"
            pil_img.save(output_dir / filename)
            total_boards += 1

    typer.echo(f"Done! Saved {total_boards} board(s) to {output_dir}")


@app.command()
def annotate():
    """Start the annotation server (alias for 'serve')."""
    serve()


def main():
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()
