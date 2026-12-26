from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator


class IdempotencyConflict(ValueError):
    pass


class TicketNotFound(LookupError):
    pass


class TicketStateConflict(ValueError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MaintenanceService:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS equipment_history (
                    event_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    details TEXT NOT NULL,
                    recorded_by TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    request_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS equipment_history_lookup
                    ON equipment_history (equipment_id, occurred_at DESC);

                CREATE TABLE IF NOT EXISTS maintenance_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('pending_approval', 'open', 'rejected')
                    ),
                    idempotency_key TEXT NOT NULL UNIQUE,
                    request_hash TEXT NOT NULL,
                    requested_at TEXT NOT NULL,
                    requested_by TEXT NOT NULL,
                    approved_at TEXT,
                    approved_by TEXT,
                    rejected_at TEXT,
                    rejected_by TEXT
                );
                CREATE INDEX IF NOT EXISTS maintenance_tickets_lookup
                    ON maintenance_tickets (equipment_id, status, requested_at DESC);

                CREATE TABLE IF NOT EXISTS maintenance_audit (
                    event_id TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS maintenance_audit_recent
                    ON maintenance_audit (created_at DESC);
                """
            )

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection, None, None]:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    @staticmethod
    def _equipment_id(value: str) -> str:
        normalized = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", normalized):
            raise ValueError("L'identifiant équipement est invalide.")
        return normalized

    @staticmethod
    def _idempotency_key(value: str) -> str:
        normalized = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9._:-]{8,128}", normalized):
            raise ValueError("La clé d'idempotence doit contenir 8 à 128 caractères autorisés.")
        return normalized

    @staticmethod
    def _required_text(value: str, field: str, limit: int) -> str:
        normalized = value.strip()
        if not normalized or len(normalized) > limit:
            raise ValueError(f"Le champ {field} est obligatoire (maximum {limit} caractères).")
        return normalized

    @staticmethod
    def _request_hash(values: dict[str, str]) -> str:
        canonical = json.dumps(values, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _audit(
        connection: sqlite3.Connection,
        entity_type: str,
        entity_id: str,
        action: str,
        actor: str,
        details: dict[str, Any],
    ) -> None:
        connection.execute(
            """
            INSERT INTO maintenance_audit (
                event_id, entity_type, entity_id, action, actor, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                entity_type,
                entity_id,
                action,
                actor,
                json.dumps(details, ensure_ascii=False, sort_keys=True),
                _utc_now(),
            ),
        )

    @staticmethod
    def _history_dict(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    @staticmethod
    def _ticket_dict(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    def get_equipment_history(self, equipment_id: str) -> list[dict[str, Any]]:
        equipment_id = self._equipment_id(equipment_id)
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT event_id, equipment_id, occurred_at, summary, details,
                       recorded_by, created_at
                FROM equipment_history
                WHERE equipment_id = ?
                ORDER BY occurred_at DESC, event_id DESC
                """,
                (equipment_id,),
            ).fetchall()
        return [self._history_dict(row) for row in rows]

    def record_equipment_history(
        self,
        equipment_id: str,
        occurred_at: str,
        summary: str,
        details: str,
        recorded_by: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        equipment_id = self._equipment_id(equipment_id)
        summary = self._required_text(summary, "résumé", 160)
        details = self._required_text(details, "détails", 2000)
        recorded_by = self._required_text(recorded_by, "opérateur", 100)
        idempotency_key = self._idempotency_key(idempotency_key)
        try:
            timestamp = datetime.fromisoformat(occurred_at.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("La date de l'événement doit être au format ISO 8601.") from error
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        occurred_at = timestamp.astimezone(timezone.utc).isoformat()
        request_hash = self._request_hash(
            {
                "equipment_id": equipment_id,
                "occurred_at": occurred_at,
                "summary": summary,
                "details": details,
                "recorded_by": recorded_by,
            }
        )

        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM equipment_history WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing:
                if existing["request_hash"] != request_hash:
                    raise IdempotencyConflict(
                        "Cette clé d'idempotence a déjà été utilisée pour un autre événement."
                    )
                self._audit(
                    connection,
                    "equipment_history",
                    existing["event_id"],
                    "history_record_replayed",
                    recorded_by,
                    {"idempotency_key": idempotency_key},
                )
                return {**self._history_dict(existing), "replayed": True}

            event = {
                "event_id": str(uuid.uuid4()),
                "equipment_id": equipment_id,
                "occurred_at": occurred_at,
                "summary": summary,
                "details": details,
                "recorded_by": recorded_by,
                "idempotency_key": idempotency_key,
                "request_hash": request_hash,
                "created_at": _utc_now(),
            }
            connection.execute(
                """
                INSERT INTO equipment_history (
                    event_id, equipment_id, occurred_at, summary, details,
                    recorded_by, idempotency_key, request_hash, created_at
                ) VALUES (
                    :event_id, :equipment_id, :occurred_at, :summary, :details,
                    :recorded_by, :idempotency_key, :request_hash, :created_at
                )
                """,
                event,
            )
            self._audit(
                connection,
                "equipment_history",
                event["event_id"],
                "history_recorded",
                recorded_by,
                {
                    "equipment_id": equipment_id,
                    "summary": summary,
                    "idempotency_key": idempotency_key,
                },
            )
        return {key: value for key, value in event.items() if key != "request_hash"} | {
            "replayed": False
        }

    def get_open_tickets(
        self,
        equipment_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT ticket_id, equipment_id, title, description, status,
                   requested_at, requested_by, approved_at, approved_by
            FROM maintenance_tickets
            WHERE status = 'open'
        """
        parameters: tuple[str, ...] = ()
        if equipment_id is not None:
            query += " AND equipment_id = ?"
            parameters = (self._equipment_id(equipment_id),)
        query += " ORDER BY requested_at DESC, ticket_id"
        with self._connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [self._ticket_dict(row) for row in rows]

    def get_pending_tickets(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT ticket_id, equipment_id, title, description, status,
                       requested_at, requested_by
                FROM maintenance_tickets
                WHERE status = 'pending_approval'
                ORDER BY requested_at, ticket_id
                """
            ).fetchall()
        return [self._ticket_dict(row) for row in rows]

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        idempotency_key: str,
        requested_by: str = "MCP",
    ) -> dict[str, Any]:
        equipment_id = self._equipment_id(equipment_id)
        title = self._required_text(title, "titre", 160)
        description = self._required_text(description, "description", 2000)
        requested_by = self._required_text(requested_by, "demandeur", 100)
        idempotency_key = self._idempotency_key(idempotency_key)
        request_hash = self._request_hash(
            {
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "requested_by": requested_by,
            }
        )

        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM maintenance_tickets WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing:
                if existing["request_hash"] != request_hash:
                    raise IdempotencyConflict(
                        "Cette clé d'idempotence a déjà été utilisée pour une autre demande."
                    )
                self._audit(
                    connection,
                    "ticket",
                    existing["ticket_id"],
                    "ticket_draft_replayed",
                    requested_by,
                    {"idempotency_key": idempotency_key},
                )
                return {**self._ticket_dict(existing), "replayed": True}

            ticket = {
                "ticket_id": f"MD-{uuid.uuid4().hex[:12].upper()}",
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "status": "pending_approval",
                "idempotency_key": idempotency_key,
                "request_hash": request_hash,
                "requested_at": _utc_now(),
                "requested_by": requested_by,
                "approved_at": None,
                "approved_by": None,
                "rejected_at": None,
                "rejected_by": None,
            }
            connection.execute(
                """
                INSERT INTO maintenance_tickets (
                    ticket_id, equipment_id, title, description, status,
                    idempotency_key, request_hash, requested_at, requested_by
                ) VALUES (
                    :ticket_id, :equipment_id, :title, :description, :status,
                    :idempotency_key, :request_hash, :requested_at, :requested_by
                )
                """,
                ticket,
            )
            self._audit(
                connection,
                "ticket",
                ticket["ticket_id"],
                "ticket_draft_created",
                requested_by,
                {
                    "equipment_id": equipment_id,
                    "title": title,
                    "idempotency_key": idempotency_key,
                    "status": "pending_approval",
                },
            )
        return {key: value for key, value in ticket.items() if key != "request_hash"} | {
            "replayed": False
        }

    def approve_ticket(
        self,
        ticket_id: str,
        approved_by: str,
        confirmation_phrase: str,
    ) -> dict[str, Any]:
        approved_by = self._required_text(approved_by, "approbateur", 100)
        if confirmation_phrase != f"APPROUVER {ticket_id}":
            raise ValueError("La confirmation explicite du ticket est incorrecte.")

        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM maintenance_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
            if row is None:
                raise TicketNotFound("La demande de ticket est introuvable.")
            if row["status"] == "open":
                return {**self._ticket_dict(row), "replayed": True}
            if row["status"] != "pending_approval":
                raise TicketStateConflict("Seule une demande en attente peut être approuvée.")

            approved_at = _utc_now()
            connection.execute(
                """
                UPDATE maintenance_tickets
                SET status = 'open', approved_at = ?, approved_by = ?
                WHERE ticket_id = ? AND status = 'pending_approval'
                """,
                (approved_at, approved_by, ticket_id),
            )
            self._audit(
                connection,
                "ticket",
                ticket_id,
                "ticket_approved",
                approved_by,
                {"status": "open"},
            )
            updated = connection.execute(
                "SELECT * FROM maintenance_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
        return {**self._ticket_dict(updated), "replayed": False}

    def reject_ticket(
        self,
        ticket_id: str,
        rejected_by: str,
        confirmation_phrase: str,
    ) -> dict[str, Any]:
        rejected_by = self._required_text(rejected_by, "opérateur", 100)
        if confirmation_phrase != f"REFUSER {ticket_id}":
            raise ValueError("La confirmation explicite du refus est incorrecte.")

        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM maintenance_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
            if row is None:
                raise TicketNotFound("La demande de ticket est introuvable.")
            if row["status"] == "rejected":
                return {**self._ticket_dict(row), "replayed": True}
            if row["status"] != "pending_approval":
                raise TicketStateConflict("Seule une demande en attente peut être refusée.")

            connection.execute(
                """
                UPDATE maintenance_tickets
                SET status = 'rejected', rejected_at = ?, rejected_by = ?
                WHERE ticket_id = ? AND status = 'pending_approval'
                """,
                (_utc_now(), rejected_by, ticket_id),
            )
            self._audit(
                connection,
                "ticket",
                ticket_id,
                "ticket_rejected",
                rejected_by,
                {"status": "rejected"},
            )
            updated = connection.execute(
                "SELECT * FROM maintenance_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
        return {**self._ticket_dict(updated), "replayed": False}

    def get_audit_events(self, limit: int = 50) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("La limite d'audit doit être comprise entre 1 et 100.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT event_id, entity_type, entity_id, action, actor,
                       details_json, created_at
                FROM maintenance_audit
                ORDER BY created_at DESC, event_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                **dict(row),
                "details": json.loads(row["details_json"]),
            }
            for row in rows
        ]
