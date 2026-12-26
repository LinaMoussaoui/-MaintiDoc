from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from .config import RERANKER_MODEL, TEXT_COLLECTION, VISUAL_COLLECTION
from .storage import MaintiDocStore

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        RERANKER_MODEL,
        max_length=384,
        device="cpu",
    )


def reciprocal_rank_fusion(
    text_results: list[dict[str, Any]],
    visual_results: list[dict[str, Any]],
    visual_image_results: list[dict[str, Any]] | None = None,
    constant: int = 60,
) -> list[dict[str, Any]]:
    fused: dict[str, dict[str, Any]] = {}
    rankings = [
        ("text", text_results),
        ("visual_text", visual_results),
        ("visual_image", visual_image_results or []),
    ]
    for modality, results in rankings:
        for rank, result in enumerate(results, start=1):
            point_id = result["id"]
            if point_id not in fused:
                fused[point_id] = {
                    **result,
                    "fusion_score": 0.0,
                    "retrieval_sources": [],
                }
            fused[point_id]["fusion_score"] += 1.0 / (constant + rank)
            fused[point_id]["retrieval_sources"].append(modality)
    return sorted(
        fused.values(),
        key=lambda result: result["fusion_score"],
        reverse=True,
    )


def _reranker_text(result: dict[str, Any]) -> str:
    payload = result["payload"]
    content = payload.get("text") or payload.get("description") or ""
    return (
        f"Document: {payload.get('filename', '')}. "
        f"Type: {payload.get('equipment_type', '')}. "
        f"Page: {payload.get('page', '')}. "
        f"Élément: {payload.get('element_id', '')}. "
        f"Preuve: {content}"
    )


def rerank_results(
    query: str,
    results: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    if not results:
        return []
    model = get_reranker()
    pairs = [(query, _reranker_text(result)) for result in results]
    scores = model.predict(pairs, batch_size=8, show_progress_bar=False)
    reranked = [
        {**result, "rerank_score": float(score), "score_type": "rerank"}
        for result, score in zip(results, scores)
    ]
    return sorted(
        reranked,
        key=lambda result: result["rerank_score"],
        reverse=True,
    )[:limit]


def search_documents(
    store: MaintiDocStore,
    query: str,
    limit: int,
    modality: str,
    image: bytes | None = None,
    allowed_groups: tuple[str, ...] | list[str] | None = None,
) -> list[dict[str, Any]]:
    from .ollama import embed_text
    from .visual_embeddings import embed_visual_image, embed_visual_text

    text_vector = (
        embed_text(query)
        if query.strip() and modality in ("text", "hybrid")
        else None
    )
    visual_text_vector = (
        embed_visual_text(query)
        if query.strip() and modality in ("visual", "hybrid")
        else None
    )
    visual_image_vector = (
        embed_visual_image(image)
        if image is not None and modality in ("visual", "hybrid")
        else None
    )
    candidate_limit = min(max(limit * 4, 12), 40)
    text_results = (
        store.search(TEXT_COLLECTION, text_vector, candidate_limit, allowed_groups)
        if modality in ("text", "hybrid") and text_vector is not None
        else []
    )
    visual_text_results = (
        store.search(VISUAL_COLLECTION, visual_text_vector, candidate_limit, allowed_groups)
        if modality in ("visual", "hybrid") and visual_text_vector is not None
        else []
    )
    visual_image_results = (
        store.search(VISUAL_COLLECTION, visual_image_vector, candidate_limit, allowed_groups)
        if modality in ("visual", "hybrid") and visual_image_vector is not None
        else []
    )

    if modality == "text":
        candidates = text_results
    elif modality == "visual":
        candidates = reciprocal_rank_fusion(
            visual_text_results,
            [],
            visual_image_results,
        )
    else:
        candidates = reciprocal_rank_fusion(
            text_results,
            visual_text_results,
            visual_image_results,
        )

    if query.strip():
        ranked = rerank_results(query, candidates, limit)
    else:
        ranked = [
            {
                **result,
                "rerank_score": float(result.get("fusion_score", result["score"])),
                "score_type": "fusion" if "fusion_score" in result else "similarity",
            }
            for result in candidates[:limit]
        ]
    return store.validate_citations(ranked)
