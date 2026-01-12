"""PDF processing module for converting PDF pages to images."""

from pathlib import Path
from typing import Iterator

from pdf2image import convert_from_path
from PIL import Image


def load_pdf(
    path: str | Path,
    dpi: int = 200,
    first_page: int | None = None,
    last_page: int | None = None,
) -> list[Image.Image]:
    """
    Convert a PDF file to a list of PIL Images.

    Args:
        path: Path to the PDF file.
        dpi: Resolution for rendering. Higher = better quality but slower.
             200 DPI is a good balance for chess diagrams.
        first_page: First page to convert (1-indexed). None = start from beginning.
        last_page: Last page to convert (1-indexed). None = go to end.

    Returns:
        List of PIL Image objects, one per page.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    kwargs = {"dpi": dpi}
    if first_page is not None:
        kwargs["first_page"] = first_page
    if last_page is not None:
        kwargs["last_page"] = last_page

    return convert_from_path(str(path), **kwargs)


def load_pdf_pages(
    path: str | Path,
    dpi: int = 200,
) -> Iterator[tuple[int, Image.Image]]:
    """
    Generator that yields PDF pages one at a time to save memory.

    Args:
        path: Path to the PDF file.
        dpi: Resolution for rendering.

    Yields:
        Tuples of (page_number, PIL Image), where page_number is 1-indexed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    # Get total page count first
    from pdf2image.pdf2image import pdfinfo_from_path

    info = pdfinfo_from_path(str(path))
    total_pages = info["Pages"]

    for page_num in range(1, total_pages + 1):
        images = convert_from_path(
            str(path),
            dpi=dpi,
            first_page=page_num,
            last_page=page_num,
        )
        yield page_num, images[0]


def save_pages_as_images(
    path: str | Path,
    output_dir: str | Path,
    dpi: int = 200,
    format: str = "png",
) -> list[Path]:
    """
    Convert a PDF to images and save them to disk.

    Args:
        path: Path to the PDF file.
        output_dir: Directory to save images.
        dpi: Resolution for rendering.
        format: Image format (png, jpg, etc.).

    Returns:
        List of paths to saved images.
    """
    path = Path(path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for page_num, image in load_pdf_pages(path, dpi=dpi):
        output_path = output_dir / f"{path.stem}_page_{page_num:04d}.{format}"
        image.save(output_path)
        saved_paths.append(output_path)

    return saved_paths
