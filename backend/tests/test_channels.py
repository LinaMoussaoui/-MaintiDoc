import unittest

from backend.channels import format_agent_response, parse_allowed_users


class ChannelTests(unittest.TestCase):
    def test_allowed_user_ids_are_parsed_and_validated(self) -> None:
        self.assertEqual(parse_allowed_users("123, 456"), {123, 456})
        with self.assertRaises(ValueError):
            parse_allowed_users("123,not-an-id")
        with self.assertRaises(ValueError):
            parse_allowed_users("-123")

    def test_agent_answer_and_clarification_are_forwarded(self) -> None:
        self.assertEqual(
            format_agent_response({"status": "answered", "answer": "Réponse vérifiée."}),
            "Réponse vérifiée.",
        )
        self.assertEqual(
            format_agent_response(
                {
                    "status": "clarification",
                    "clarification_question": "Quel équipement ?",
                }
            ),
            "Quel équipement ?",
        )
        with self.assertRaises(RuntimeError):
            format_agent_response({"status": "answered", "answer": ""})


if __name__ == "__main__":
    unittest.main()
