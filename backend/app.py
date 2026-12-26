import atexit
import asyncio
import json
import re
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import urllib.error
import urllib.request
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
import pymupdf

from .agent import MaintiDocAgent
from .auth import Principal, require_role
from .config import (
    MAX_QUERY_IMAGE_BYTES,
    MAX_UPLOAD_BYTES,
    OLLAMA_AGENT_MODEL,
    OLLAMA_EMBED_MODEL,
    OLLAMA_URL,
    OLLAMA_VLM_MODEL,
    RERANKER_MODEL,
    VISUAL_EMBED_MODEL,
    VISUAL_IMAGE_MODEL,
)
from .evaluation import run_evaluation
from .ingestion import ingest_pdf, make_document_id
from .mcp_api import router as mcp_router
from .ocr import extract_image_text, is_ocr_ready
from .retrieval import search_documents
from .storage import MaintiDocStore
from .visual_embeddings import validate_image


store = MaintiDocStore()
atexit.register(store.close)
agent = MaintiDocAgent(store)
ingestion_lock = asyncio.Lock()
LOCAL_PRINCIPAL = Principal(
    username="local",
    display_name="Utilisateur local",
    role="admin",
    groups=("maintenance", "admin"),
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    store.close()


app = FastAPI(
    title="MaintiDoc — stockage documentaire",
    description="Ingestion documentaire, recherche et outils de maintenance MCP locaux.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(mcp_router)


@app.middleware("http")
async def local_access_middleware(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        request.state.principal = LOCAL_PRINCIPAL
    return await call_next(request)


@app.get("/api/health")
def health() -> dict:
    counts = store.collection_counts()
    ollama_available = False
    available_models: set[str] = set()
    request = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            tags = json.loads(response.read())
            ollama_available = True
            available_models = {
                model["name"]
                for model in tags.get("models", [])
                if isinstance(model, dict) and isinstance(model.get("name"), str)
            }
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        pass
    try:
        ocr_available = is_ocr_ready()
        ocr_error = (
            None
            if ocr_available
            else "Installez Tesseract 5 et lancez `python -m backend.setup_ocr`."
        )
    except RuntimeError as error:
        ocr_available = False
        ocr_error = str(error)
    return {
        "status": "ok",
        "storage": "qdrant-local",
        "collections": counts,
        "ollama_available": ollama_available,
        "agent_model": OLLAMA_AGENT_MODEL,
        "agent_model_available": OLLAMA_AGENT_MODEL in available_models,
        "vision_model": OLLAMA_VLM_MODEL,
        "vision_model_available": OLLAMA_VLM_MODEL in available_models,
        "embedding_model": OLLAMA_EMBED_MODEL,
        "visual_embedding_model": VISUAL_EMBED_MODEL,
        "visual_image_model": VISUAL_IMAGE_MODEL,
        "reranker_model": RERANKER_MODEL,
        "ocr_available": ocr_available,
        "ocr_error": ocr_error,
    }


@app.get("/api/documents")
def documents(request: Request) -> dict:
    principal = request.state.principal
    allowed = set(principal.groups)
    items = [
        document
        for document in store.list_documents()
        if allowed.intersection(document["access_groups"])
    ]
    return {"items": items}


@app.post("/api/evaluation")
def evaluate_retrieval(request: Request) -> dict:
    require_role(request.state.principal, "maintenance")
    try:
        return run_evaluation(store=store)
    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=f"L'évaluation est indisponible : {error}",
        ) from error


@app.post("/api/documents")
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File()],
    document_id: Annotated[str | None, Form()] = None,
    equipment_type: Annotated[str, Form()] = "SAN",
    access_groups: Annotated[str, Form()] = "maintenance",
) -> dict:
    require_role(request.state.principal, "maintenance")
    filename = Path(file.filename or "document.pdf").name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="Seuls les fichiers PDF sont acceptés.")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Le fichier dépasse la limite de {MAX_UPLOAD_BYTES // (1024 * 1024)} Mo.",
        )
    if not content:
        raise HTTPException(status_code=400, detail="Le fichier est vide.")

    selected_id = (document_id or make_document_id(filename)).strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,59}", selected_id):
        raise HTTPException(
            status_code=422,
            detail="L'identifiant doit contenir 1 à 60 lettres minuscules, chiffres, tirets ou underscores.",
        )
    groups = sorted(
        {
            group.strip()
            for group in access_groups.split(",")
            if group.strip()
        }
    )
    if not groups:
        raise HTTPException(
            status_code=422,
            detail="Indiquez au moins un groupe d'accès.",
        )
    if not set(groups).issubset(request.state.principal.groups):
        raise HTTPException(
            status_code=403,
            detail="Vous ne pouvez attribuer que vos propres groupes d'accès.",
        )
    equipment_type = equipment_type.strip()
    if not equipment_type:
        raise HTTPException(status_code=422, detail="Le type d'équipement est obligatoire.")

    try:
        async with ingestion_lock:
            document, indexed = await asyncio.to_thread(
                ingest_pdf,
                store,
                content,
                filename,
                selected_id,
                equipment_type,
                groups,
            )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Échec de l'indexation du document : {error}",
        ) from error
    return {"document": document, "indexed": indexed}


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str, request: Request) -> dict:
    principal = request.state.principal
    require_role(principal, "maintenance")
    existing = store.get_document(document_id)
    if existing is not None and not set(principal.groups).intersection(
        existing["access_groups"]
    ):
        raise HTTPException(status_code=403, detail="Accès au document refusé.")
    try:
        document = store.delete_document(document_id)
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Le nettoyage du stockage du document a échoué : {error}",
        ) from error
    if document is None:
        raise HTTPException(status_code=404, detail="Document introuvable.")
    return {"deleted": document_id}


@app.get("/api/documents/{document_id}/file")
def document_file(document_id: str, request: Request) -> FileResponse:
    document = store.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document introuvable.")
    if not set(request.state.principal.groups).intersection(document["access_groups"]):
        raise HTTPException(status_code=403, detail="Accès au document refusé.")
    path = Path(document["original_path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Le fichier original est introuvable.")
    return FileResponse(path, media_type="application/pdf", filename=document["filename"])


@app.get("/api/documents/{document_id}/pages/{page_number}.png")
def document_page(document_id: str, page_number: int, request: Request) -> FileResponse:
    document = store.get_document(document_id)
    if document is None or page_number < 1 or page_number > document["page_count"]:
        raise HTTPException(status_code=404, detail="Page introuvable.")
    if not set(request.state.principal.groups).intersection(document["access_groups"]):
        raise HTTPException(status_code=403, detail="Accès à la page refusé.")
    path = (
        Path(document["original_path"]).parent
        / "pages"
        / f"page-{page_number}.png"
    )
    if not path.is_file():
        raise HTTPException(status_code=404, detail="L'aperçu de la page est introuvable.")
    return FileResponse(path, media_type="image/png")


def _source_crop_rect(
    page: pymupdf.Page,
    page_number: int,
    element_id: str | None,
    focus: str | None,
) -> pymupdf.Rect:
    if element_id:
        table_match = re.fullmatch(
            rf"page-{page_number}-table-(\d+)(?:-row-(\d+))?",
            element_id,
        )
        if table_match:
            table_index = int(table_match.group(1)) - 1
            tables = page.find_tables().tables
            if table_index >= len(tables):
                raise HTTPException(status_code=404, detail="Table source introuvable.")
            table = tables[table_index]
            row_number = table_match.group(2)
            if row_number is None:
                rect = pymupdf.Rect(table.bbox)
            else:
                row_index = int(row_number)
                if not 1 <= row_index < len(table.rows):
                    raise HTTPException(status_code=404, detail="Ligne source introuvable.")
                cells = [
                    pymupdf.Rect(cell)
                    for cell in table.rows[row_index].cells
                    if cell is not None
                ]
                if not cells:
                    raise HTTPException(status_code=404, detail="Ligne source introuvable.")
                rect = pymupdf.Rect(
                    min(cell.x0 for cell in cells),
                    min(cell.y0 for cell in cells),
                    max(cell.x1 for cell in cells),
                    max(cell.y1 for cell in cells),
                )
            rect.x0 -= 4
            rect.y0 -= 3
            rect.x1 += 4
            rect.y1 += 3
            return _half_page_context(page, rect)

    if focus:
        def normalize(value: str) -> str:
            return "".join(
                character
                for character in unicodedata.normalize("NFKD", value).casefold()
                if character.isalnum()
            )

        focus_terms = {
            normalize(term)
            for term in re.findall(
                r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:-[A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*",
                focus,
            )
            if len(normalize(term)) >= 4 or any(character.isdigit() for character in term)
        }
        lines: dict[int, list[tuple[float, float, float, float, str]]] = {}
        for word in page.get_text("words"):
            normalized_word = normalize(word[4])
            if not normalized_word:
                continue
            line_key = round(((word[1] + word[3]) / 2) / 6)
            lines.setdefault(line_key, []).append(
                (word[0], word[1], word[2], word[3], normalized_word)
            )

        matches = []
        for words in lines.values():
            matched_terms = {
                word[4] for word in words if word[4] in focus_terms
            }
            if matched_terms:
                score = sum(
                    20 if any(character.isdigit() for character in term) else 1
                    for term in matched_terms
                )
                matches.append((score, words))
        if matches:
            _, words = max(
                matches,
                key=lambda item: (item[0], -min(word[1] for word in item[1])),
            )
            rect = pymupdf.Rect(
                min(word[0] for word in words),
                min(word[1] for word in words),
                max(word[2] for word in words),
                max(word[3] for word in words),
            )
            rect.x0 -= 8
            rect.y0 -= 5
            rect.x1 += 8
            rect.y1 += 5
            return _half_page_context(page, rect)

    return page.rect


def _half_page_context(page: pymupdf.Page, source_rect: pymupdf.Rect) -> pymupdf.Rect:
    page_rect = page.rect
    height = min(
        page_rect.height,
        max(source_rect.height + 16, page_rect.height * 0.48),
    )
    source_center = (source_rect.y0 + source_rect.y1) / 2
    y0 = max(
        page_rect.y0,
        min(source_center - height / 2, page_rect.y1 - height),
    )
    return pymupdf.Rect(page_rect.x0, y0, page_rect.x1, y0 + height)


@app.get("/api/documents/{document_id}/pages/{page_number}/crop.png")
def document_page_crop(
    document_id: str,
    page_number: int,
    request: Request,
    element_id: Annotated[str | None, Query(max_length=160)] = None,
    focus: Annotated[str | None, Query(max_length=1000)] = None,
    zoom: Literal["inc-104", "inc-117", "table"] = "table",
) -> Response:
    document = store.get_document(document_id)
    if document is None or page_number < 1 or page_number > document["page_count"]:
        raise HTTPException(status_code=404, detail="Page introuvable.")
    if request is not None:
        principal = getattr(request.state, "principal", None)
        if principal is not None and not set(principal.groups).intersection(
            document["access_groups"]
        ):
            raise HTTPException(status_code=403, detail="Accès à la page refusé.")

    original_path = Path(document["original_path"])
    if not original_path.is_file():
        raise HTTPException(status_code=404, detail="PDF introuvable.")
    try:
        with pymupdf.open(original_path) as pdf:
            page = pdf.load_page(page_number - 1)
            if element_id is None and focus is None:
                rect = {
                    "inc-104": pymupdf.Rect(48, 88, 510, 205),
                    "inc-117": pymupdf.Rect(48, 138, 510, 205),
                    "table": pymupdf.Rect(48, 88, 510, 205),
                }[zoom]
            else:
                rect = _source_crop_rect(page, page_number, element_id, focus)
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(2.0, 2.0),
                clip=rect,
                alpha=False,
            )
            return Response(content=pixmap.tobytes("png"), media_type="image/png")
    except (OSError, ValueError, RuntimeError) as error:
        raise HTTPException(
            status_code=422,
            detail=f"Recadrage impossible : {error}",
        ) from error


async def read_query_image(
    image: UploadFile | None,
    modality: str,
) -> bytes | None:
    if image is None:
        return None
    if modality == "text":
        raise HTTPException(
            status_code=422,
            detail="Choisissez la recherche visuelle ou hybride pour utiliser une photo.",
        )
    image_bytes = await image.read(MAX_QUERY_IMAGE_BYTES + 1)
    if len(image_bytes) > MAX_QUERY_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="La photo dépasse la limite de 5 Mo.",
        )
    valid_signatures = (
        image_bytes.startswith(b"\x89PNG\r\n\x1a\n"),
        image_bytes.startswith(b"\xff\xd8\xff"),
        image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP",
    )
    if not any(valid_signatures):
        raise HTTPException(
            status_code=415,
            detail="Format photo invalide : utilisez JPEG, PNG ou WebP.",
        )
    try:
        validate_image(image_bytes)
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=415,
            detail=f"Image illisible ou invalide : {error}",
        ) from error
    return image_bytes


@app.get("/api/search")
def search(
    request: Request,
    q: Annotated[str, Query(min_length=2, max_length=1000)],
    modality: Literal["text", "visual", "hybrid"] = "hybrid",
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
) -> dict:
    try:
        principal = request.state.principal
        results = search_documents(
            store,
            q,
            limit,
            modality,
            allowed_groups=principal.groups,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {
        "query": q,
        "modality": modality,
        "reranker": RERANKER_MODEL,
        "results": results,
    }


@app.post("/api/search")
async def search_with_image(
    request: Request,
    q: Annotated[str, Form(max_length=1000)] = "",
    image: Annotated[UploadFile | None, File()] = None,
    modality: Literal["text", "visual", "hybrid"] = "hybrid",
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
) -> dict:
    question = q.strip()
    if len(question) < 2 and image is None:
        raise HTTPException(
            status_code=422,
            detail="Saisissez une question ou ajoutez une image.",
        )

    image_bytes = await read_query_image(image, modality)
    image_ocr_text = ""
    try:
        if image_bytes is not None:
            image_ocr_text = await asyncio.to_thread(
                extract_image_text,
                image_bytes,
            )
        search_query = question
        if image_ocr_text:
            search_query = (
                f"{question}\nTexte OCR de la photo utilisateur : {image_ocr_text}"
            ).strip()
        results = await asyncio.to_thread(
            search_documents,
            store,
            search_query,
            limit,
            modality,
            image_bytes,
            request.state.principal.groups,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "query": question,
        "modality": modality,
        "reranker": RERANKER_MODEL,
        "image_search": image_bytes is not None,
        "image_ocr_text": image_ocr_text,
        "results": results,
    }


@app.post("/api/agent/ask")
async def ask_agent(
    request: Request,
    q: Annotated[str, Form(max_length=1000)] = "",
    clarification: Annotated[str, Form(max_length=500)] = "",
    image: Annotated[UploadFile | None, File()] = None,
    modality: Literal["text", "visual", "hybrid"] = "hybrid",
) -> dict:
    question = q.strip()
    clarification = clarification.strip()
    image_bytes = await read_query_image(image, modality)
    if len(question) < 2 and image_bytes is None:
        raise HTTPException(
            status_code=422,
            detail="Saisissez une question ou ajoutez une photo.",
        )
    if not question:
        question = "Que montre cette photo ?"
    if clarification:
        question = f"{question}\nPrécision de l'utilisateur : {clarification}"

    image_ocr_text = ""
    try:
        if image_bytes is not None:
            image_ocr_text = await asyncio.to_thread(
                extract_image_text,
                image_bytes,
            )
        retrieval_query = question
        if image_ocr_text:
            retrieval_query = (
                f"{question}\nTexte OCR de la photo utilisateur : {image_ocr_text}"
            )
        state = await agent.ainvoke(
            question=question,
            modality=modality,
            image=image_bytes,
            retrieval_query=retrieval_query,
            allowed_groups=request.state.principal.groups,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "status": "answered" if state.get("decision") == "answer" else "clarification",
        "answer": state.get("answer", ""),
        "clarification_question": state.get("clarification_question", ""),
        "strategy": state.get("strategy", ""),
        "retrieval_attempts": state.get("attempts", 0),
        "image_search": image_bytes is not None,
        "image_ocr_text": image_ocr_text,
        "results": state.get("evidence", []),
    }
