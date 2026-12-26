import json
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from qdrant_client import QdrantClient, models

from .config import (
    DATA_DIR,
    INDEX_VERSION,
    LEGACY_VISUAL_COLLECTIONS,
    TEXT_COLLECTION,
    VECTOR_SIZE,
    VISUAL_COLLECTION,
    VISUAL_VECTOR_SIZE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MaintiDocStore:
    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self._closed = False
        self.documents_dir = data_dir / "documents"
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)

        self.client = QdrantClient(path=str(data_dir / "qdrant"))
        for collection in (TEXT_COLLECTION, VISUAL_COLLECTION):
            if not self.client.collection_exists(collection):
                self.client.create_collection(
                    collection_name=collection,
                    vectors_config=models.VectorParams(
                        size=(
                            VECTOR_SIZE
                            if collection == TEXT_COLLECTION
                            else VISUAL_VECTOR_SIZE
                        ),
                        distance=models.Distance.COSINE,
                    ),
                )

        self.database_path = data_dir / "registry.sqlite3"
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    equipment_type TEXT NOT NULL,
                    access_groups TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    text_chunks INTEGER NOT NULL,
                    visual_items INTEGER NOT NULL,
                    index_version INTEGER NOT NULL DEFAULT 1,
                    original_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(documents)")
            }
            if "index_version" not in columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN index_version INTEGER NOT NULL DEFAULT 1"
                )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _index_collections(self) -> tuple[str, ...]:
        return (
            TEXT_COLLECTION,
            VISUAL_COLLECTION,
            *(
                collection
                for collection in LEGACY_VISUAL_COLLECTIONS
                if self.client.collection_exists(collection)
            ),
        )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return self._document_dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY updated_at DESC"
            ).fetchall()
        return [self._document_dict(row) for row in rows]

    @staticmethod
    def _document_dict(row: sqlite3.Row) -> dict[str, Any]:
        document = dict(row)
        document["access_groups"] = json.loads(document.pop("access_groups"))
        return document

    def save_document(self, document: dict[str, Any]) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    document_id, filename, sha256, revision, equipment_type,
                    access_groups, page_count, text_chunks, visual_items,
                    index_version, original_path, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    filename = excluded.filename,
                    sha256 = excluded.sha256,
                    revision = excluded.revision,
                    equipment_type = excluded.equipment_type,
                    access_groups = excluded.access_groups,
                    page_count = excluded.page_count,
                    text_chunks = excluded.text_chunks,
                    visual_items = excluded.visual_items,
                    index_version = excluded.index_version,
                    original_path = excluded.original_path,
                    updated_at = excluded.updated_at
                """,
                (
                    document["document_id"],
                    document["filename"],
                    document["sha256"],
                    document["revision"],
                    document["equipment_type"],
                    json.dumps(document["access_groups"], ensure_ascii=False),
                    document["page_count"],
                    document["text_chunks"],
                    document["visual_items"],
                    document.get("index_version", INDEX_VERSION),
                    document["original_path"],
                    document["created_at"],
                    document["updated_at"],
                ),
            )

    def delete_document(self, document_id: str) -> dict[str, Any] | None:
        document = self.get_document(document_id)
        if document is None:
            return None

        for collection in self._index_collections():
            self.client.delete(
                collection_name=collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=document_id),
                            )
                        ]
                    )
                ),
                wait=True,
            )

        with self._connection() as connection:
            connection.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,),
            )
        document_dir = self.documents_dir / document_id
        if document_dir.exists():
            shutil.rmtree(document_dir)
        return document

    def remove_old_revisions(self, document_id: str, revision: int) -> None:
        for collection in self._index_collections():
            self.client.delete(
                collection_name=collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=document_id),
                            ),
                            models.FieldCondition(
                                key="revision",
                                range=models.Range(lt=revision),
                            ),
                        ]
                    )
                ),
                wait=True,
            )

        document_dir = self.documents_dir / document_id
        for revision_dir in document_dir.glob("rev-*"):
            try:
                old_revision = int(revision_dir.name.removeprefix("rev-"))
            except ValueError:
                continue
            if old_revision < revision:
                shutil.rmtree(revision_dir)

    def collection_counts(self) -> dict[str, int]:
        return {
            "text": self.client.count(
                collection_name=TEXT_COLLECTION,
                exact=True,
            ).count,
            "visual": self.client.count(
                collection_name=VISUAL_COLLECTION,
                exact=True,
            ).count,
        }

    def upsert_points(
        self,
        collection: str,
        points: list[models.PointStruct],
    ) -> None:
        if points:
            self.client.upsert(collection_name=collection, points=points, wait=True)

    def rollback_revision(self, document_id: str, revision: int) -> None:
        for collection in self._index_collections():
            self.client.delete(
                collection_name=collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=document_id),
                            ),
                            models.FieldCondition(
                                key="revision",
                                match=models.MatchValue(value=revision),
                            ),
                        ]
                    )
                ),
                wait=True,
            )

    def search(
        self,
        collection: str,
        vector: list[float],
        limit: int,
        allowed_groups: tuple[str, ...] | list[str] | None = None,
    ) -> list[dict[str, Any]]:
        active_documents = self.list_documents()
        if not active_documents:
            return []
        if allowed_groups is not None:
            allowed = set(allowed_groups)
            active_documents = [
                document
                for document in active_documents
                if allowed.intersection(document["access_groups"])
            ]
            if not active_documents:
                return []
        active_versions = models.Filter(
            should=[
                models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document["document_id"]),
                        ),
                        models.FieldCondition(
                            key="revision",
                            match=models.MatchValue(value=document["revision"]),
                        ),
                    ]
                )
                for document in active_documents
            ]
        )
        results = self.client.query_points(
            collection_name=collection,
            query=vector,
            query_filter=active_versions,
            limit=limit,
            with_payload=True,
        ).points
        return [
            {
                "id": str(point.id),
                "score": point.score,
                "payload": point.payload or {},
            }
            for point in results
        ]

    def validate_citations(
        self,
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        documents = {
            document["document_id"]: document
            for document in self.list_documents()
        }
        validated: list[dict[str, Any]] = []
        for result in results:
            payload = result["payload"]
            document = documents.get(payload.get("document_id"))
            page = payload.get("page")
            element_id = payload.get("element_id")
            if (
                document is None
                or payload.get("revision") != document["revision"]
                or not isinstance(page, int)
                or not 1 <= page <= document["page_count"]
                or not isinstance(element_id, str)
                or not element_id.startswith(f"page-{page}-")
                or not Path(document["original_path"]).is_file()
            ):
                continue

            validated.append(
                {
                    **result,
                    "citation": {
                        "document_id": document["document_id"],
                        "filename": document["filename"],
                        "revision": document["revision"],
                        "page": page,
                        "element_id": element_id,
                        "equipment_type": document["equipment_type"],
                        "access_groups": document["access_groups"],
                        "page_url": (
                            f"/api/documents/{document['document_id']}"
                            f"/pages/{page}.png"
                        ),
                        "crop_url": (
                            f"/api/documents/{document['document_id']}"
                            f"/pages/{page}/crop.png"
                            f"?element_id={element_id}"
                        ),
                        "file_url": (
                            f"/api/documents/{document['document_id']}/file"
                            f"#page={page}"
                        ),
                    },
                }
            )
        return validated

    @staticmethod
    def point_id(document_id: str, revision: int, element_id: str) -> str:
        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"maintidoc:{document_id}:{revision}:{element_id}",
            )
        )

    def close(self) -> None:
        if not self._closed:
            self.client.close()
            self._closed = True
