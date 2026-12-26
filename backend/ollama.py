import json
import urllib.error
import urllib.request

from .config import OLLAMA_EMBED_MODEL, OLLAMA_URL, VECTOR_SIZE


def embed_text(text: str) -> list[float]:
    request_body = json.dumps(
        {"model": OLLAMA_EMBED_MODEL, "prompt": text}
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/embeddings",
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        if error.code == 404:
            raise RuntimeError(
                f"Modèle Ollama introuvable ({OLLAMA_EMBED_MODEL}). "
                f"Vérifiez la configuration Ollama. Détail : {detail}"
            ) from error
        raise RuntimeError(f"Ollama a refusé la requête : {detail}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError(
            f"Ollama est inaccessible à {OLLAMA_URL}. "
            "Vérifiez que l'application Ollama est démarrée."
        ) from error

    vector = result.get("embedding")
    if not isinstance(vector, list) or len(vector) != VECTOR_SIZE:
        actual_size = len(vector) if isinstance(vector, list) else "absente"
        raise RuntimeError(
            f"Dimension d'embedding inattendue : {actual_size}; "
            f"{VECTOR_SIZE} attendue. Vérifiez le modèle et VECTOR_SIZE."
        )
    return vector
