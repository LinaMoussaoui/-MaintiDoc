import unittest
from unittest.mock import patch

from backend.retrieval import reciprocal_rank_fusion, rerank_results


def result(point_id: str, modality: str, text: str) -> dict:
    return {
        "id": point_id,
        "score": 0.5,
        "payload": {
            "filename": "manuel-san.pdf",
            "page": 5,
            "equipment_type": "SAN",
            "element_id": f"page-5-{point_id}",
            "modality": modality,
            "text": text,
        },
    }


class HybridSearchTests(unittest.TestCase):
    def test_rrf_combines_the_text_and_visual_rankings_without_duplicate_points(self) -> None:
        shared = result("shared", "text", "AL-01 chemin FC degrade")
        fused = reciprocal_rank_fusion(
            [shared, result("text-only", "text", "DIAG-FC-01")],
            [
                result("visual-only", "visual", "Figure du chemin FC"),
                {**shared, "payload": {**shared["payload"], "modality": "visual"}},
            ],
        )

        self.assertEqual(len(fused), 3)
        fused_shared = next(item for item in fused if item["id"] == "shared")
        self.assertEqual(
            fused_shared["retrieval_sources"],
            ["text", "visual_text"],
        )
        self.assertGreater(
            fused_shared["fusion_score"],
            next(item for item in fused if item["id"] == "text-only")["fusion_score"],
        )

    def test_multilingual_reranker_puts_relevant_french_evidence_first(self) -> None:
        candidates = [
            result("irrelevant", "text", "AL-02 indique un disque en pré-alerte."),
            result("relevant", "text", "AL-01 signifie un chemin Fibre Channel dégradé."),
        ]

        class FakeReranker:
            def predict(self, pairs, **_kwargs):
                self.pairs = pairs
                return [-3.0, 5.0]

        reranker = FakeReranker()
        with patch("backend.retrieval.get_reranker", return_value=reranker):
            ranked = rerank_results("Que signifie AL-01 ?", candidates, limit=1)

        self.assertEqual(ranked[0]["id"], "relevant")
        self.assertEqual(ranked[0]["rerank_score"], 5.0)
        self.assertEqual(ranked[0]["score_type"], "rerank")
        self.assertEqual(reranker.pairs[1][0], "Que signifie AL-01 ?")


if __name__ == "__main__":
    unittest.main()
