import math
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from backend.app import store as app_store
from backend.evaluation import run_evaluation


class EvaluationTests(unittest.TestCase):
    def test_real_manual_evaluation_is_available(self) -> None:
        report = run_evaluation(store=app_store)
        self.assertGreaterEqual(report["case_count"], 4)
        self.assertIn("hit_at_10", report)
        self.assertIn("recall_at_5", report)
        self.assertIn("ndcg_at_5", report)
        self.assertIn("mrr_at_10", report)
        self.assertIn("citation_accuracy", report)
        self.assertIn("text_accuracy", report)

    def test_ranked_evidence_produces_expected_retrieval_metrics(self) -> None:
        case = {
            "id": "target-at-rank-2",
            "query": "question de test",
            "expected_page": 7,
            "expected_element": "page-7-row-1",
            "expected_text": "texte attendu",
        }
        retrieved = [
            {
                "citation": {"page": 3, "element_id": "irrelevant"},
                "payload": {"text": "autre contenu"},
            },
            {
                "citation": {"page": 7, "element_id": "page-7-row-1"},
                "payload": {"text": "texte attendu"},
            },
        ]
        store = Mock()
        with (
            patch("backend.evaluation.MaintiDocStore", return_value=store),
            patch("backend.evaluation.search_documents", return_value=retrieved) as search,
        ):
            report = run_evaluation(Path("unused"), [case])

        search.assert_called_once_with(
            store,
            "question de test",
            10,
            "text",
            allowed_groups=("maintenance",),
        )
        self.assertEqual(report["recall_at_5"], 1)
        self.assertAlmostEqual(report["ndcg_at_5"], 1 / math.log2(3))
        self.assertEqual(report["mrr_at_10"], 1 / 2)
        self.assertEqual(report["citation_accuracy"], 1)
        self.assertEqual(report["text_accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
