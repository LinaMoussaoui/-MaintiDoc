from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .config import DATA_DIR
from .retrieval import search_documents
from .storage import MaintiDocStore


DEFAULT_CASES = [
    {
        "id": "alarm-al01",
        "query": "Que signifie l alarme AL-01 ?",
        "expected_page": 5,
        "expected_element": "page-5-table-1-row-1",
        "expected_text": "Chemin FC degrade",
    },
    {
        "id": "alarm-al02",
        "query": "Que signifie l alarme AL-02 ?",
        "expected_page": 5,
        "expected_element": "page-5-table-1-row-2",
        "expected_text": "Lien FC instable",
    },
    {
        "id": "alarm-al03",
        "query": "Que signifie l alarme AL-03 ?",
        "expected_page": 5,
        "expected_element": "page-5-table-1-row-3",
        "expected_text": "Volume indisponible",
    },
    {
        "id": "unknown-al99",
        "query": "Que signifie l alarme AL-99 ?",
        "expected_page": None,
        "expected_element": None,
        "expected_text": None,
    },
]


def run_evaluation(
    data_dir: Path = DATA_DIR,
    cases: list[dict[str, Any]] | None = None,
    store: MaintiDocStore | None = None,
) -> dict[str, Any]:
    owns_store = store is None
    if store is None:
        store = MaintiDocStore(data_dir)
    try:
        results: list[dict[str, Any]] = []
        for case in cases or DEFAULT_CASES:
            retrieved = search_documents(
                store,
                case["query"],
                10,
                "text",
                allowed_groups=("maintenance",),
            )
            top_pages = [item["citation"]["page"] for item in retrieved]
            top_elements = [item["citation"]["element_id"] for item in retrieved]
            expected_element = case["expected_element"]
            rank = (
                top_elements.index(expected_element) + 1
                if expected_element in top_elements
                else None
            )
            top_text = "\n".join(
                item["payload"].get("text") or item["payload"].get("description") or ""
                for item in retrieved
            )
            if case["expected_page"] is None:
                hit = not any(
                    element in top_elements
                    for element in ("page-5-table-1-row-1", "page-5-table-1-row-2", "page-5-table-1-row-3")
                )
            else:
                hit = (
                    case["expected_page"] in top_pages
                    and rank is not None
                )
            citation_present = (
                rank is not None
                if expected_element
                else True
            )
            text_present = (
                case["expected_text"].lower() in top_text.lower()
                if case["expected_text"]
                else True
            )
            recall_at_5 = (
                rank is not None and rank <= 5
                if expected_element
                else None
            )
            ndcg_at_5 = (
                1 / math.log2(rank + 1)
                if rank is not None and rank <= 5
                else 0.0
            ) if expected_element else None
            reciprocal_rank_at_10 = (
                1 / rank
                if rank is not None and rank <= 10
                else 0.0
            ) if expected_element else None
            results.append({
                "id": case["id"],
                "hit": hit,
                "citation_present": citation_present,
                "text_present": text_present,
                "expected_rank": rank,
                "recall_at_5": recall_at_5,
                "ndcg_at_5": ndcg_at_5,
                "reciprocal_rank_at_10": reciprocal_rank_at_10,
                "top_pages": top_pages,
                "top_elements": top_elements,
            })
        positive_cases = [item for item in results if item["recall_at_5"] is not None]
        return {
            "case_count": len(results),
            "hit_at_10": sum(item["hit"] for item in results) / len(results) if results else 0,
            "recall_at_5": (
                sum(item["recall_at_5"] for item in positive_cases) / len(positive_cases)
                if positive_cases else 0
            ),
            "ndcg_at_5": (
                sum(item["ndcg_at_5"] for item in positive_cases) / len(positive_cases)
                if positive_cases else 0
            ),
            "mrr_at_10": (
                sum(item["reciprocal_rank_at_10"] for item in positive_cases)
                / len(positive_cases)
                if positive_cases else 0
            ),
            "citation_accuracy": (
                sum(item["citation_present"] for item in results) / len(results)
                if results else 0
            ),
            "text_accuracy": (
                sum(item["text_present"] for item in results) / len(results)
                if results else 0
            ),
            "cases": results,
        }
    finally:
        if owns_store:
            store.close()


def main() -> None:
    print(json.dumps(run_evaluation(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
