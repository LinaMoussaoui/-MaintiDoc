import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from qdrant_client import models

from backend.config import LEGACY_VISUAL_COLLECTIONS, VISUAL_COLLECTION
from backend.ingestion import extract_table_rows, make_document_id, split_text
from backend.storage import MaintiDocStore


class DocumentIdTests(unittest.TestCase):
    def test_document_id_is_safe_and_diacritic_insensitive(self) -> None:
        self.assertEqual(
            make_document_id("Manuel_Maintenance_SAN.pdf"),
            "manuel-maintenance-san",
        )
        self.assertEqual(make_document_id("Équipement A.pdf"), "equipement-a")


class TextChunkTests(unittest.TestCase):
    def test_splits_long_text_with_overlap_and_preserves_short_text(self) -> None:
        text = "un " * 1200
        chunks = split_text(text, size=300, overlap=30)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 300 for chunk in chunks))
        self.assertTrue(split_text("texte court", size=300) == ["texte court"])

    def test_extracts_table_rows_with_field_names_and_page_provenance(self) -> None:
        pdf = pymupdf.open()
        page = pdf.new_page(width=430, height=180)
        xs = [40, 160, 280, 410]
        ys = [30, 65, 100, 135]
        for y in ys:
            page.draw_line((xs[0], y), (xs[-1], y))
        for x in xs:
            page.draw_line((x, ys[0]), (x, ys[-1]))
        for row, values in enumerate(
            [
                ("Code", "Etat", "Reponse"),
                ("AL-01", "Orange", "Chemin FC degrade"),
                ("AL-02", "Orange", "Disque en pre-alerte"),
            ]
        ):
            for column, value in enumerate(values):
                page.insert_text((xs[column] + 3, ys[row] + 22), value)

        rows = extract_table_rows(page, page_number=5)
        pdf.close()

        self.assertEqual(len(rows), 2)
        element_id, text, metadata = rows[0]
        self.assertEqual(element_id, "page-5-table-1-row-1")
        self.assertIn("Code: AL-01", text)
        self.assertIn("Etat: Orange", text)
        self.assertIn("Reponse: Chemin FC degrade", text)
        self.assertEqual(metadata["table_headers"], ["Code", "Etat", "Reponse"])
        self.assertEqual(metadata["row_number"], 1)


class PersistentStoreTests(unittest.TestCase):
    def test_store_can_be_closed_by_lifespan_and_process_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            store = MaintiDocStore(Path(temporary_dir))
            store.close()
            store.close()

    def test_vectors_and_document_metadata_persist_after_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            document_dir = root / "documents" / "manuel" / "rev-1"
            (document_dir / "pages").mkdir(parents=True)
            (document_dir / "original.pdf").write_bytes(b"pdf")
            store = MaintiDocStore(root)
            try:
                document = {
                    "document_id": "manuel",
                    "filename": "manuel.pdf",
                    "sha256": "a",
                    "revision": 1,
                    "equipment_type": "SAN",
                    "access_groups": ["maintenance"],
                    "page_count": 1,
                    "text_chunks": 1,
                    "visual_items": 1,
                    "index_version": 2,
                    "original_path": str(document_dir / "original.pdf"),
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "updated_at": "2026-01-01T00:00:00+00:00",
                }
                store.save_document(document)
                self.assertEqual(store.get_document("manuel")["access_groups"], ["maintenance"])
                text_point_id = store.point_id("manuel", 1, "page-1-chunk-1")
                visual_point_id = store.point_id("manuel", 1, "page-1-visual")
                store.upsert_points(
                    "maintidoc_text_v1",
                    [
                        models.PointStruct(
                            id=text_point_id,
                            vector=[0.1] * 768,
                            payload={"document_id": "manuel", "revision": 1},
                        )
                    ],
                )
                store.upsert_points(
                    VISUAL_COLLECTION,
                    [
                        models.PointStruct(
                            id=visual_point_id,
                            vector=[0.2] * 512,
                            payload={"document_id": "manuel", "revision": 1},
                        )
                    ],
                )
                self.assertEqual(store.collection_counts(), {"text": 1, "visual": 1})
            finally:
                store.close()

            reopened = MaintiDocStore(root)
            try:
                self.assertEqual(reopened.get_document("manuel")["revision"], 1)
                self.assertTrue(reopened.client.collection_exists("maintidoc_text_v1"))
                self.assertTrue(reopened.client.collection_exists(VISUAL_COLLECTION))
                self.assertEqual(reopened.collection_counts(), {"text": 1, "visual": 1})
                self.assertEqual(
                    reopened.search("maintidoc_text_v1", [0.1] * 768, 1)[0]["id"],
                    text_point_id,
                )
            finally:
                reopened.close()


class PdfIngestionTests(unittest.TestCase):
    def test_rejects_invalid_pdf_with_clear_validation_error(self) -> None:
        from backend.ingestion import ingest_pdf

        with tempfile.TemporaryDirectory() as temporary_dir:
            store = MaintiDocStore(Path(temporary_dir))
            try:
                with self.assertRaisesRegex(ValueError, "PDF valide"):
                    ingest_pdf(
                        store,
                        b"not a pdf",
                        "manuel.pdf",
                        "manuel",
                        "SAN",
                        ["maintenance"],
                    )
            finally:
                store.close()

    def test_pdf_indexes_text_and_persists_page_preview(self) -> None:
        from backend.ingestion import ingest_pdf

        with tempfile.TemporaryDirectory() as temporary_dir:
            pdf = pymupdf.open()
            page = pdf.new_page()
            page.insert_text((72, 72), "Alerte SAN de maintenance")
            content = pdf.tobytes()
            pdf.close()

            store = MaintiDocStore(Path(temporary_dir))
            legacy_collection = LEGACY_VISUAL_COLLECTIONS[0]
            store.client.create_collection(
                collection_name=legacy_collection,
                vectors_config=models.VectorParams(
                    size=768,
                    distance=models.Distance.COSINE,
                ),
            )
            try:
                with (
                    patch("backend.ingestion.embed_text", return_value=[0.1] * 768),
                    patch(
                        "backend.ingestion.embed_visual_image",
                        return_value=[0.2] * 512,
                    ),
                ):
                    document, indexed = ingest_pdf(
                        store,
                        content,
                        "manuel.pdf",
                        "manuel",
                        "SAN",
                        ["maintenance"],
                    )
                self.assertTrue(indexed)
                self.assertEqual(document["text_chunks"], 1)
                self.assertEqual(document["visual_items"], 1)
                self.assertEqual(document["index_version"], 2)
                self.assertTrue(
                    (
                        Path(document["original_path"]).parent
                        / "pages"
                        / "page-1.png"
                    ).is_file()
                )
                self.assertEqual(store.collection_counts(), {"text": 1, "visual": 1})
                legacy_point_id = store.point_id("manuel", 1, "page-1-visual")
                store.upsert_points(
                    legacy_collection,
                    [
                        models.PointStruct(
                            id=legacy_point_id,
                            vector=[0.3] * 768,
                            payload={"document_id": "manuel", "revision": 1},
                        )
                    ],
                )
                visual_result = store.search(
                    VISUAL_COLLECTION,
                    [0.2] * 512,
                    1,
                )[0]
                self.assertEqual(
                    visual_result["payload"]["embedding_source"],
                    "clip_image",
                )
                citation = store.validate_citations(
                    [
                        {
                            "id": visual_result["id"],
                            "payload": visual_result["payload"],
                        }
                    ]
                )
                self.assertEqual(citation[0]["citation"]["page"], 1)

                unchanged, indexed_again = ingest_pdf(
                    store, content, "manuel.pdf", "manuel", "SAN", ["maintenance"]
                )
                self.assertFalse(indexed_again)
                self.assertEqual(unchanged["revision"], 1)

                with store._connection() as connection:
                    connection.execute(
                        "UPDATE documents SET index_version = 1 "
                        "WHERE document_id = 'manuel'"
                    )
                with (
                    patch("backend.ingestion.embed_text", return_value=[0.1] * 768),
                    patch(
                        "backend.ingestion.embed_visual_image",
                        return_value=[0.2] * 512,
                    ),
                ):
                    upgraded, indexed_again = ingest_pdf(
                        store, content, "manuel.pdf", "manuel", "SAN", ["maintenance"]
                    )
                self.assertTrue(indexed_again)
                self.assertEqual(upgraded["revision"], 2)
                self.assertEqual(upgraded["index_version"], 2)
                self.assertEqual(
                    store.client.count(
                        collection_name=legacy_collection,
                        exact=True,
                    ).count,
                    0,
                )

                unchanged, indexed_again = ingest_pdf(
                    store, content, "manuel.pdf", "manuel", "SAN", ["maintenance"]
                )
                self.assertFalse(indexed_again)
                self.assertEqual(unchanged["revision"], 2)

                updated_pdf = pymupdf.open()
                updated_page = updated_pdf.new_page()
                updated_page.insert_text((72, 72), "Contrôleur SAN révisé")
                updated_content = updated_pdf.tobytes()
                updated_pdf.close()
                with (
                    patch("backend.ingestion.embed_text", return_value=[0.1] * 768),
                    patch(
                        "backend.ingestion.embed_visual_image",
                        return_value=[0.2] * 512,
                    ),
                ):
                    updated, indexed_update = ingest_pdf(
                        store,
                        updated_content,
                        "manuel.pdf",
                        "manuel",
                        "SAN",
                        ["maintenance"],
                    )
                self.assertTrue(indexed_update)
                self.assertEqual(updated["revision"], 3)
                self.assertEqual(store.collection_counts(), {"text": 1, "visual": 1})
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
