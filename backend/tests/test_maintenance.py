import asyncio
import tempfile
import unittest
from pathlib import Path

from mcp.shared.memory import create_connected_server_and_client_session

from backend.maintenance import (
    IdempotencyConflict,
    MaintenanceService,
    TicketStateConflict,
)
from backend.mcp_server import create_mcp_server


class MaintenanceServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_dir = tempfile.TemporaryDirectory()
        self.service = MaintenanceService(
            Path(self.temporary_dir.name) / "maintenance.sqlite3"
        )

    def tearDown(self) -> None:
        self.temporary_dir.cleanup()

    def test_history_is_persisted_and_idempotent(self) -> None:
        event = {
            "equipment_id": "SAN-LAB-2000",
            "occurred_at": "2026-12-19T10:00:00+01:00",
            "summary": "Vérification du voyant",
            "details": "Contrôle effectué par l'équipe de maintenance.",
            "recorded_by": "Technicien",
            "idempotency_key": "history-test-001",
        }

        first = self.service.record_equipment_history(**event)
        replay = self.service.record_equipment_history(**event)
        reopened = MaintenanceService(self.service.database_path)

        self.assertFalse(first["replayed"])
        self.assertTrue(replay["replayed"])
        self.assertEqual(first["event_id"], replay["event_id"])
        self.assertEqual(
            [
                item["event_id"]
                for item in reopened.get_equipment_history("SAN-LAB-2000")
            ],
            [first["event_id"]],
        )

    def test_reusing_an_idempotency_key_for_different_content_is_rejected(self) -> None:
        self.service.create_ticket(
            "SAN-LAB-2000",
            "Vérifier AL-01",
            "Analyser le journal d'alarme.",
            "ticket-test-001",
        )

        with self.assertRaises(IdempotencyConflict):
            self.service.create_ticket(
                "SAN-LAB-2000",
                "Autre demande",
                "Contenu différent.",
                "ticket-test-001",
            )

    def test_ticket_remains_pending_until_an_explicit_human_approval(self) -> None:
        draft = self.service.create_ticket(
            "SAN-LAB-2000",
            "Vérifier AL-01",
            "Analyser le journal d'alarme.",
            "ticket-test-002",
        )
        replay = self.service.create_ticket(
            "SAN-LAB-2000",
            "Vérifier AL-01",
            "Analyser le journal d'alarme.",
            "ticket-test-002",
        )

        self.assertEqual(draft["status"], "pending_approval")
        self.assertTrue(replay["replayed"])
        self.assertEqual(replay["ticket_id"], draft["ticket_id"])
        self.assertEqual(self.service.get_open_tickets("SAN-LAB-2000"), [])
        with self.assertRaises(ValueError):
            self.service.approve_ticket(
                draft["ticket_id"],
                "Technicien",
                "APPROUVER AUTRE-TICKET",
            )
        self.assertEqual(self.service.get_pending_tickets()[0]["ticket_id"], draft["ticket_id"])

        approved = self.service.approve_ticket(
            draft["ticket_id"],
            "Technicien",
            f"APPROUVER {draft['ticket_id']}",
        )
        replay = self.service.approve_ticket(
            draft["ticket_id"],
            "Technicien",
            f"APPROUVER {draft['ticket_id']}",
        )

        self.assertEqual(approved["status"], "open")
        self.assertFalse(approved["replayed"])
        self.assertTrue(replay["replayed"])
        self.assertEqual(len(self.service.get_open_tickets("SAN-LAB-2000")), 1)
        actions = {event["action"] for event in self.service.get_audit_events()}
        self.assertIn("ticket_draft_created", actions)
        self.assertIn("ticket_approved", actions)

    def test_rejected_ticket_cannot_be_approved(self) -> None:
        draft = self.service.create_ticket(
            "SAN-LAB-2000",
            "Inspecter le SAN",
            "Faire un contrôle documentaire.",
            "ticket-test-003",
        )
        self.service.reject_ticket(
            draft["ticket_id"],
            "Technicien",
            f"REFUSER {draft['ticket_id']}",
        )

        with self.assertRaises(TicketStateConflict):
            self.service.approve_ticket(
                draft["ticket_id"],
                "Technicien",
                f"APPROUVER {draft['ticket_id']}",
            )
        self.assertEqual(self.service.get_open_tickets(), [])

    def test_mcp_protocol_exposes_read_tools_and_draft_only_ticket_creation(self) -> None:
        async def exercise_mcp() -> None:
            server = create_mcp_server(self.service)
            async with create_connected_server_and_client_session(server) as client:
                tools = await client.list_tools()
                names = {tool.name for tool in tools.tools}
                self.assertEqual(
                    names,
                    {"get_equipment_history", "get_open_tickets", "create_ticket"},
                )
                result = await client.call_tool(
                    "create_ticket",
                    {
                        "equipment_id": "SAN-LAB-2000",
                        "title": "Contrôler le SAN",
                        "description": "Revoir le dernier journal d'alarme.",
                        "idempotency_key": "mcp-ticket-001",
                    },
                )

                self.assertFalse(result.isError)
                self.assertIsNotNone(result.structuredContent)
                response = result.structuredContent
                self.assertEqual(response["status"], "pending_approval")
                self.assertTrue(response["approval_required"])
                self.assertEqual(self.service.get_open_tickets(), [])

        asyncio.run(exercise_mcp())


if __name__ == "__main__":
    unittest.main()
