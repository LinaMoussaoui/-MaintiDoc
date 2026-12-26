import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("MAINTIDOC_DATA_DIR", str(ROOT_DIR / "data"))).resolve()
OCR_DATA_DIR = Path(
    os.getenv("MAINTIDOC_TESSDATA_DIR", str(DATA_DIR / "tessdata"))
).resolve()
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")
OLLAMA_AGENT_MODEL = os.getenv(
    "OLLAMA_AGENT_MODEL",
    "qwen2.5:1.5b",
)
OLLAMA_VLM_MODEL = os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:3b")
VISUAL_EMBED_MODEL = os.getenv(
    "MAINTIDOC_VISUAL_EMBED_MODEL",
    "sentence-transformers/clip-ViT-B-32-multilingual-v1",
)
VISUAL_IMAGE_MODEL = os.getenv(
    "MAINTIDOC_VISUAL_IMAGE_MODEL",
    "sentence-transformers/clip-ViT-B-32",
)
RERANKER_MODEL = os.getenv(
    "MAINTIDOC_RERANKER_MODEL",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
)
VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "768"))
VISUAL_VECTOR_SIZE = 512
INDEX_VERSION = 2
TEXT_COLLECTION = "maintidoc_text_v1"
VISUAL_COLLECTION = "maintidoc_visual_v2"
LEGACY_VISUAL_COLLECTIONS = ("maintidoc_visual_v1",)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_QUERY_IMAGE_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 250
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
