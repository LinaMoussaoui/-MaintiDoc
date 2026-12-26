from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from typing import TYPE_CHECKING

from PIL import Image, ImageOps

from .config import VISUAL_EMBED_MODEL, VISUAL_IMAGE_MODEL, VISUAL_VECTOR_SIZE

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def get_visual_text_encoder() -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(VISUAL_EMBED_MODEL, device="cpu")


@lru_cache(maxsize=1)
def get_visual_image_encoder() -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(VISUAL_IMAGE_MODEL, device="cpu")


def validate_image(image_bytes: bytes, max_pixels: int = 20_000_000) -> None:
    with Image.open(BytesIO(image_bytes)) as image:
        if image.width * image.height > max_pixels:
            raise ValueError("La photo dépasse la limite de 20 mégapixels.")
        image.verify()


def _encode(
    encoder: SentenceTransformer,
    input_value: str | Image.Image,
) -> list[float]:
    embeddings = encoder.encode(
        [input_value],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vector = [float(value) for value in embeddings[0]]
    if len(vector) != VISUAL_VECTOR_SIZE:
        raise RuntimeError(
            f"Dimension CLIP inattendue : {len(vector)}; "
            f"{VISUAL_VECTOR_SIZE} attendue."
        )
    return vector


def embed_visual_text(text: str) -> list[float]:
    if not text.strip():
        raise ValueError("La recherche visuelle nécessite une question non vide.")
    return _encode(get_visual_text_encoder(), text.strip())


def embed_visual_image(image_bytes: bytes) -> list[float]:
    with Image.open(BytesIO(image_bytes)) as opened:
        if opened.width * opened.height > 20_000_000:
            raise ValueError("L'image PDF dépasse la limite de 20 mégapixels.")
        image = ImageOps.exif_transpose(opened).convert("RGB")
    return _encode(get_visual_image_encoder(), image)
