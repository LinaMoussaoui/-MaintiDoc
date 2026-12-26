import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from backend.config import VISUAL_VECTOR_SIZE
from backend.visual_embeddings import embed_visual_image, embed_visual_text, validate_image


class FakeEncoder:
    def encode(self, inputs, **_kwargs):
        self.inputs = inputs
        self.normalized = _kwargs["normalize_embeddings"]
        return np.ones((1, VISUAL_VECTOR_SIZE), dtype=np.float32)


class VisualEmbeddingTests(unittest.TestCase):
    def test_image_embeddings_accept_supported_image_data_and_normalize(self) -> None:
        image = Image.new("RGB", (32, 24), "white")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoder = FakeEncoder()

        with (
            patch("backend.visual_embeddings.get_visual_image_encoder", return_value=encoder),
            patch("backend.visual_embeddings.get_visual_text_encoder", return_value=encoder),
        ):
            validate_image(buffer.getvalue())
            image_vector = embed_visual_image(buffer.getvalue())
            text_vector = embed_visual_text("Voyant orange de maintenance")

        self.assertEqual(len(image_vector), VISUAL_VECTOR_SIZE)
        self.assertEqual(len(text_vector), VISUAL_VECTOR_SIZE)
        self.assertTrue(encoder.normalized)
        self.assertEqual(encoder.inputs[0], "Voyant orange de maintenance")

    def test_rejects_non_image_bytes(self) -> None:
        with self.assertRaises((OSError, ValueError)):
            validate_image(b"not an image")


if __name__ == "__main__":
    unittest.main()
