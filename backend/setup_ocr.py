import hashlib
import os
import tempfile
import urllib.request

from .config import OCR_DATA_DIR


MODEL_URL = (
    "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/"
    "87416418657359cb625c412a48b6e1d6d41c29bd/fra.traineddata"
)
MODEL_SHA256 = "ced037562e8c80c13122dece28dd477d399af80911a28791a66a63ac1e3445ca"
MAX_MODEL_SIZE = 8 * 1024 * 1024


def main() -> None:
    OCR_DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = OCR_DATA_DIR / "fra.traineddata"
    if target.is_file():
        existing_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        if existing_hash == MODEL_SHA256:
            print(f"Modèle OCR français prêt : {target}")
            return

    request = urllib.request.Request(
        MODEL_URL,
        headers={"User-Agent": "MaintiDoc-setup/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        model = response.read(MAX_MODEL_SIZE + 1)
    if len(model) > MAX_MODEL_SIZE:
        raise RuntimeError("Le fichier de langue OCR dépasse la limite de taille.")
    if hashlib.sha256(model).hexdigest() != MODEL_SHA256:
        raise RuntimeError("La vérification SHA-256 du modèle OCR français a échoué.")

    descriptor, temporary_path = tempfile.mkstemp(
        prefix="fra-",
        suffix=".traineddata",
        dir=OCR_DATA_DIR,
    )
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(model)
        os.replace(temporary_path, target)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
    print(f"Modèle OCR français installé : {target}")


if __name__ == "__main__":
    main()
