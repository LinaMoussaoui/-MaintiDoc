import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.auth import Principal
from backend.maintenance import MaintenanceService
from backend.mcp_api import router


class MaintenanceApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_dir = tempfile.TemporaryDirectory()
        self.service = MaintenanceService(
            Path(self.temporary_dir.name) / "maintenance.sqlite3"
        )
        self.service_patch = patch("backend.mcp_api.service", self.service)
        self.service_patch.start()
        app = FastAPI()

        @app.middleware("http")
        async def add_test_principal(request, call_next):
            request.state.principal = Principal(
                username="admin",
                display_name="Test admin",
                role="admin",
                groups=("maintenance", "admin"),
            )
            return await call_next(request)

        app.include_router(router)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.service_patch.stop()
        self.temporary_dir.cleanup()

    def test_ticket_api_requires_confirmation_before_opening_a_ticket(self) -> None:
        response = self.client.post(
            "/api/mcp/tickets",
            json={
                "equipment_id": "SAN-LAB-2000",
                "title": "Contrôler AL-01",
                "description": "Vérifier la source dans le manuel.",
                "idempotency_key": "api-ticket-001",
                "requested_by": "Assistant MaintiDoc",
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        ticket = response.json()["ticket"]
        self.assertEqual(ticket["status"], "pending_approval")
        self.assertEqual(
            self.client.get("/api/mcp/equipment/SAN-LAB-2000/tickets").json()["items"],
            [],
        )

        rejected_approval = self.client.post(
            f"/api/mcp/tickets/{ticket['ticket_id']}/approve",
            json={"operator": "Opérateur", "confirmation_phrase": "CONFIRMER"},
        )
        self.assertEqual(rejected_approval.status_code, 422)

        approved = self.client.post(
            f"/api/mcp/tickets/{ticket['ticket_id']}/approve",
            json={
                "operator": "Opérateur",
                "confirmation_phrase": f"APPROUVER {ticket['ticket_id']}",
            },
        )
        self.assertEqual(approved.status_code, 200, approved.text)
        self.assertEqual(approved.json()["ticket"]["status"], "open")
        self.assertEqual(
            len(self.client.get("/api/mcp/equipment/SAN-LAB-2000/tickets").json()["items"]),
            1,
        )
        audit = self.client.get("/api/mcp/audit").json()["items"]
        self.assertEqual(
            {event["action"] for event in audit},
            {"ticket_draft_created", "ticket_approved"},
        )

    def test_equipment_history_api_deduplicates_an_idempotent_request(self) -> None:
        request = {
            "occurred_at": "2026-12-19T10:00:00+01:00",
            "summary": "Vérification du voyant",
            "details": "Événement saisi par un opérateur.",
            "recorded_by": "Opérateur",
            "idempotency_key": "api-history-001",
        }
        first = self.client.post(
            "/api/mcp/equipment/SAN-LAB-2000/history",
            json=request,
        )
        replay = self.client.post(
            "/api/mcp/equipment/SAN-LAB-2000/history",
            json=request,
        )

        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(replay.status_code, 200, replay.text)
        self.assertFalse(first.json()["event"]["replayed"])
        self.assertTrue(replay.json()["event"]["replayed"])
        history = self.client.get(
            "/api/mcp/equipment/SAN-LAB-2000/history"
        ).json()["items"]
        self.assertEqual(len(history), 1)


if __name__ == "__main__":
    unittest.main()
