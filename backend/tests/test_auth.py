import unittest

from fastapi.testclient import TestClient

from backend.app import app


class LocalAccessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_api_and_documents_are_available_without_a_session(self) -> None:
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        self.assertEqual(self.client.get("/api/documents").status_code, 200)
        self.assertEqual(self.client.get("/api/mcp/audit").status_code, 200)

    def test_login_endpoints_are_removed(self) -> None:
        self.assertEqual(self.client.get("/api/auth/me").status_code, 404)
        self.assertEqual(
            self.client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "admin"},
            ).status_code,
            404,
        )

    def test_local_operator_can_reach_maintenance_routes(self) -> None:
        response = self.client.post(
            "/api/documents",
            files={"file": ("not-a-pdf.txt", b"invalid", "text/plain")},
        )
        self.assertEqual(response.status_code, 415, response.text)


if __name__ == "__main__":
    unittest.main()
