import hashlib
import re
import shutil
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import pymupdf
from qdrant_client import models

from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    INDEX_VERSION,
    MAX_PDF_PAGES,
    TEXT_COLLECTION,
    VISUAL_COLLECTION,
    VISUAL_IMAGE_MODEL,
)
from .storage import MaintiDocStore, utc_now
from .ocr import extract_pdf_page_text
from .ollama import embed_text
from .visual_embeddings import embed_visual_image


def make_document_id(filename: str) -> str:
    stem = Path(filename).stem
    normalized = unicodedata.normalize("NFKD", stem)
    ascii_stem = normalized.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_stem).strip("-")
    if not slug:
        slug = "document"
    return slug[:60]


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start, end)
            if boundary > start + size // 2:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap)
    return chunks


def extract_table_rows(
    page: pymupdf.Page,
    page_number: int,
) -> list[tuple[str, str, dict[str, Any]]]:
    extracted: list[tuple[str, str, dict[str, Any]]] = []
    for table_index, table in enumerate(page.find_tables().tables, start=1):
        rows = table.extract()
        if not rows:
            continue
        headers = [
            str(value).strip() if value is not None else ""
            for value in rows[0]
        ]
        for row_index, row in enumerate(rows[1:], start=1):
            values = [
                str(value).strip() if value is not None else ""
                for value in row
            ]
            fields = [
                f"{header}: {value}"
                for header, value in zip(headers, values)
                if header and value
            ]
            if not fields:
                continue
            element_id = f"page-{page_number}-table-{table_index}-row-{row_index}"
            extracted.append(
                (
                    element_id,
                    "Tableau de maintenance : " + " ; ".join(fields),
                    {
                        "content_type": "table_row",
                        "table_id": f"page-{page_number}-table-{table_index}",
                        "table_headers": headers,
                        "row_number": row_index,
                    },
                )
            )
    return extracted


def ingest_pdf(
    store: MaintiDocStore,
    content: bytes,
    filename: str,
    document_id: str,
    equipment_type: str,
    access_groups: list[str],
) -> tuple[dict[str, Any], bool]:
    sha256 = hashlib.sha256(content).hexdigest()
    previous = store.get_document(document_id)
    if (
        previous
        and previous["sha256"] == sha256
        and previous["index_version"] == INDEX_VERSION
    ):
        return previous, False

    revision = previous["revision"] + 1 if previous else 1
    created_at = previous["created_at"] if previous else utc_now()
    updated_at = utc_now()
    text_units: list[tuple[int, str, str, dict[str, Any]]] = []
    visual_pages: list[tuple[int, Path, str]] = []
    text_points: list[models.PointStruct] = []
    visual_points: list[models.PointStruct] = []
    staging_dir = Path(tempfile.mkdtemp(prefix="maintidoc-", dir=store.data_dir))
    final_dir = store.documents_dir / document_id / f"rev-{revision}"
    promoted = False

    try:
        pdf_path = staging_dir / "original.pdf"
        pdf_path.write_bytes(content)
        preview_dir = staging_dir / "pages"
        preview_dir.mkdir()
        page_texts: list[tuple[int, str]] = []

        try:
            pdf = pymupdf.open(stream=content, filetype="pdf")
        except pymupdf.FileDataError as error:
            raise ValueError("Le fichier fourni n'est pas un PDF valide.") from error

        with pdf:
            if len(pdf) == 0:
                raise ValueError("Le PDF ne contient aucune page.")
            if len(pdf) > MAX_PDF_PAGES:
                raise ValueError(
                    f"Le PDF dépasse la limite de {MAX_PDF_PAGES} pages."
                )

            for page_index, page in enumerate(pdf):
                page_number = page_index + 1
                page_text = page.get_text("text").strip()
                ocr_used = False
                if not page_text and page.get_images(full=True):
                    page_text = extract_pdf_page_text(page)
                    ocr_used = bool(page_text)
                page_texts.append((page_number, page_text))
                for chunk_index, chunk in enumerate(split_text(page_text), start=1):
                    element_id = f"page-{page_number}-chunk-{chunk_index}"
                    text_units.append(
                        (
                            page_number,
                            element_id,
                            chunk,
                            {
                                "content_type": "ocr",
                                "ocr_engine": "tesseract",
                                "ocr_language": "fra",
                            }
                            if ocr_used
                            else {},
                        )
                    )

                text_units.extend(
                    (page_number, element_id, text, payload)
                    for element_id, text, payload in extract_table_rows(
                        page,
                        page_number,
                    )
                )

                preview_name = f"page-{page_number}.png"
                pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1, 1), alpha=False)
                preview_path = preview_dir / preview_name
                pixmap.save(str(preview_path))
                visual_pages.append((page_number, preview_path, page_text))

        for page_number, element_id, text, extra_payload in text_units:
            vector = embed_text(text)
            text_points.append(
                models.PointStruct(
                    id=store.point_id(document_id, revision, element_id),
                    vector=vector,
                    payload={
                        "document_id": document_id,
                        "filename": filename,
                        "sha256": sha256,
                        "revision": revision,
                        "index_version": INDEX_VERSION,
                        "equipment_type": equipment_type,
                        "access_groups": access_groups,
                        "page": page_number,
                        "element_id": element_id,
                        "modality": "text",
                        "text": text,
                        "preview": (
                            f"/api/documents/{document_id}/pages/{page_number}.png"
                        ),
                        **extra_payload,
                    },
                )
            )

        for page_number, preview_path, page_text in visual_pages:
            visual_element_id = f"page-{page_number}-visual"
            table_context = " ".join(
                text
                for unit_page, _, text, _ in text_units
                if unit_page == page_number
            )
            visual_description = (
                table_context
                or page_text
                or f"Illustration du document {filename}, page {page_number}."
            )[:2000]
            visual_vector = embed_visual_image(preview_path.read_bytes())
            visual_points.append(
                models.PointStruct(
                    id=store.point_id(document_id, revision, visual_element_id),
                    vector=visual_vector,
                    payload={
                        "document_id": document_id,
                        "filename": filename,
                        "sha256": sha256,
                        "revision": revision,
                        "index_version": INDEX_VERSION,
                        "equipment_type": equipment_type,
                        "access_groups": access_groups,
                        "page": page_number,
                        "element_id": visual_element_id,
                        "modality": "visual",
                        "embedding_source": "clip_image",
                        "image_model": VISUAL_IMAGE_MODEL,
                        "description": visual_description,
                        "page_text": page_text[:2000],
                        "preview": (
                            f"/api/documents/{document_id}/pages/{page_number}.png"
                        ),
                    },
                )
            )

        final_dir.parent.mkdir(parents=True, exist_ok=True)
        final_dir.mkdir()
        shutil.move(str(pdf_path), str(final_dir / "original.pdf"))
        shutil.move(str(preview_dir), str(final_dir / "pages"))
        promoted = True

        store.upsert_points(TEXT_COLLECTION, text_points)
        store.upsert_points(VISUAL_COLLECTION, visual_points)

        document = {
            "document_id": document_id,
            "filename": filename,
            "sha256": sha256,
            "revision": revision,
            "equipment_type": equipment_type,
            "access_groups": access_groups,
            "page_count": len(page_texts),
            "text_chunks": len(text_points),
            "visual_items": len(visual_points),
            "index_version": INDEX_VERSION,
            "original_path": str(final_dir / "original.pdf"),
            "created_at": created_at,
            "updated_at": updated_at,
        }
        store.save_document(document)
        store.remove_old_revisions(document_id, revision)
        return document, True
    except Exception:
        if promoted:
            store.rollback_revision(document_id, revision)
            for child in final_dir.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            final_dir.rmdir()
        raise
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
