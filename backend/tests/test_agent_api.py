import io
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pymupdf
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import _source_crop_rect, app


class AgentApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_follow_up_clarification_is_combined_with_the_original_question(self) -> None:
        state = {
            "decision": "answer",
            "answer": "AL-01 signifie un chemin Fibre Channel dégradé.",
            "clarification_question": "",
            "strategy": "Recherche hybride et reranking",
            "attempts": 1,
            "evidence": [],
        }
        with patch("backend.app.agent.ainvoke", new_callable=AsyncMock) as invoke:
            invoke.return_value = state
            response = self.client.post(
                "/api/agent/ask?modality=hybrid",
                data={
                    "q": "Que signifie AL-01 ?",
                    "clarification": "Il s'agit du SAN-LAB 2000.",
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "answered")
        self.assertIn("Que signifie AL-01 ?", invoke.await_args.kwargs["question"])
        self.assertIn(
            "SAN-LAB 2000",
            invoke.await_args.kwargs["retrieval_query"],
        )

    def test_photo_request_passes_french_ocr_to_the_agent(self) -> None:
        buffer = io.BytesIO()
        Image.new("RGB", (20, 20), "white").save(buffer, format="PNG")
        photo = buffer.getvalue()
        state = {
            "decision": "clarify",
            "answer": "",
            "clarification_question": "Quel est le modèle de l'équipement ?",
            "strategy": "Recherche hybride et reranking",
            "attempts": 1,
            "evidence": [],
        }
        with (
            patch("backend.app.extract_image_text", return_value="AL-01 Orange"),
            patch("backend.app.agent.ainvoke", new_callable=AsyncMock) as invoke,
        ):
            invoke.return_value = state
            response = self.client.post(
                "/api/agent/ask?modality=hybrid",
                files={"image": ("photo.png", photo, "image/png")},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "clarification")
        self.assertIn(
            "AL-01 Orange",
            invoke.await_args.kwargs["retrieval_query"],
        )
        self.assertEqual(invoke.await_args.kwargs["image"], photo)

    def test_evaluation_endpoint_returns_metrics(self) -> None:
        report = {
            "case_count": 4,
            "hit_at_10": 0.75,
            "recall_at_5": 0.8,
            "ndcg_at_5": 0.7,
            "mrr_at_10": 0.6,
            "citation_accuracy": 0.75,
            "text_accuracy": 1.0,
            "cases": [],
        }
        with patch("backend.app.run_evaluation", return_value=report) as evaluate:
            response = self.client.post("/api/evaluation")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), report)
        evaluate.assert_called_once()

    def test_evaluation_endpoint_reports_model_errors(self) -> None:
        with patch(
            "backend.app.run_evaluation",
            side_effect=RuntimeError("Le modèle de recherche est indisponible."),
        ):
            response = self.client.post("/api/evaluation")

        self.assertEqual(response.status_code, 503)
        self.assertIn("modèle de recherche", response.json()["detail"])

    def test_source_crop_shows_half_page_context_around_the_cited_alarm_row(self) -> None:
        source_pdf = (
            Path(__file__).resolve().parents[2]
            / "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"
        )
        with pymupdf.open(source_pdf) as pdf:
            page = pdf[4]
            crop = _source_crop_rect(
                page,
                5,
                "page-5-table-1-row-1",
                None,
            )
            row = page.find_tables().tables[0].rows[1]
            row_rect = pymupdf.Rect(row.cells[0])
            page_height = page.rect.height
            page_width = page.rect.width

        self.assertAlmostEqual(crop.height, page_height * 0.48)
        self.assertLess(crop.y0, (row_rect.y0 + row_rect.y1) / 2)
        self.assertGreater(crop.y1, (row_rect.y0 + row_rect.y1) / 2)
        self.assertAlmostEqual(crop.width, page_width)


if __name__ == "__main__":
    unittest.main()
