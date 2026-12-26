from __future__ import annotations

import os
import shutil
from io import BytesIO
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image, ImageOps
from pytesseract import TesseractError, TesseractNotFoundError

from .config import OCR_DATA_DIR, TESSERACT_CMD


def _tesseract_path() -> Path:
    candidates = [
        Path(TESSERACT_CMD) if TESSERACT_CMD else None,
        Path(shutil.which("tesseract")) if shutil.which("tesseract") else None,
    ]
    program_files = os.getenv("ProgramFiles", r"C:\Program Files")
    candidates.append(Path(program_files) / "Tesseract-OCR" / "tesseract.exe")
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate
    raise RuntimeError(
        "Tesseract OCR est introuvable. Installez Tesseract 5 ou définissez "
        "TESSERACT_CMD vers tesseract.exe."
    )


def _read_image(image_bytes: bytes) -> Image.Image:
    with Image.open(BytesIO(image_bytes)) as opened:
        if opened.width * opened.height > 20_000_000:
            raise ValueError("L'image dépasse la limite de 20 mégapixels.")
        return ImageOps.exif_transpose(opened).convert("RGB")


def extract_image_text(image_bytes: bytes) -> str:
    model_path = OCR_DATA_DIR / "fra.traineddata"
    if not model_path.is_file():
        raise RuntimeError(
            "Le modèle OCR français manque. Téléchargez-le avec "
            "`python -m backend.setup_ocr`."
        )
    pytesseract.pytesseract.tesseract_cmd = str(_tesseract_path())
    os.environ["TESSDATA_PREFIX"] = str(OCR_DATA_DIR)
    image = _read_image(image_bytes)
    try:
        return pytesseract.image_to_string(
            image,
            lang="fra",
            config="--psm 6",
        ).strip()
    except TesseractNotFoundError as error:
        raise RuntimeError(
            "Tesseract OCR est introuvable. Vérifiez la variable TESSERACT_CMD."
        ) from error
    except TesseractError as error:
        raise RuntimeError(f"L'OCR Tesseract a échoué : {error}") from error


def extract_pdf_page_text(page: pymupdf.Page) -> str:
    if not (OCR_DATA_DIR / "fra.traineddata").is_file():
        raise RuntimeError(
            "Le modèle OCR français manque. Téléchargez-le avec "
            "`python -m backend.setup_ocr`."
        )
    pixmap = page.get_pixmap(dpi=180, alpha=False)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    image_buffer = BytesIO()
    image.save(image_buffer, format="PNG")
    return extract_image_text(image_buffer.getvalue())


def is_ocr_ready() -> bool:
    return (
        (OCR_DATA_DIR / "fra.traineddata").is_file()
        and _tesseract_path().is_file()
    )
