import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.agent import MaintiDocAgent
from backend.storage import MaintiDocStore


def evidence() -> dict:
    return {
        "id": "proof-1",
        "score": 0.9,
        "rerank_score": 4.2,
        "score_type": "rerank",
        "payload": {
            "filename": "manuel-san.pdf",
            "page": 5,
            "element_id": "page-5-table-1-row-1",
            "modality": "text",
            "text": "AL-01 signifie chemin Fibre Channel dégradé.",
        },
        "citation": {
            "filename": "manuel-san.pdf",
            "page": 5,
            "element_id": "page-5-table-1-row-1",
        },
    }


def ticket_evidence(ticket: str, date: str, asset: str, observation: str, row: int) -> dict:
    element_id = f"page-7-table-1-row-{row}"
    return {
        "id": f"proof-{ticket.lower()}",
        "score": 0.9,
        "rerank_score": 4.2,
        "score_type": "rerank",
        "payload": {
            "filename": "manuel-san.pdf",
            "page": 7,
            "element_id": element_id,
            "modality": "text",
            "content_type": "table_row",
            "text": (
                f"Tableau de maintenance : Ticket: {ticket} ; Date: {date} ; "
                f"Actif: {asset} ; Observation / suite: {observation}"
            ),
        },
        "citation": {
            "filename": "manuel-san.pdf",
            "page": 7,
            "element_id": element_id,
            "crop_url": f"/api/documents/san-man/pages/7/crop.png?element_id={element_id}",
        },
    }


class FakeChatModel:
    def __init__(self, responses: list[dict]) -> None:
        self.responses = iter(responses)
        self.messages = []

    async def ainvoke(self, messages):
        self.messages.append(messages)
        return SimpleNamespace(
            content=json.dumps(next(self.responses), ensure_ascii=False)
        )


class FakeVisionClient:
    def __init__(self) -> None:
        self.arguments = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def chat(self, **kwargs):
        self.arguments = kwargs
        return SimpleNamespace(
            message=SimpleNamespace(
                content=json.dumps(
                    {
                        "decision": "answer",
                        "answer": "AL-01 signifie chemin Fibre Channel dégradé.",
                        "clarification_question": "",
                        "evidence_ids": ["E1"],
                    },
                    ensure_ascii=False,
                )
            )
        )


class AgentWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temporary_dir = tempfile.TemporaryDirectory()
        self.store = MaintiDocStore(Path(self.temporary_dir.name))
        self.search_queries: list[str] = []
        self.search_arguments = []

        def fake_search(store, query, limit, modality, image, allowed_groups=None):
            self.search_queries.append(query)
            self.search_arguments.append((store, limit, modality, image))
            return [evidence()]

        self.search_patch = patch(
            "backend.agent.search_documents",
            side_effect=fake_search,
        )
        self.search_patch.start()
        self.addCleanup(self.search_patch.stop)

    async def asyncTearDown(self) -> None:
        self.store.close()
        self.temporary_dir.cleanup()

    async def test_answers_with_only_the_evidence_selected_by_the_model(self) -> None:
        model = FakeChatModel(
            [
                {
                    "decision": "answer",
                    "answer": "AL-01 indique un chemin Fibre Channel dégradé.",
                    "evidence_ids": ["E1"],
                }
            ]
        )
        with patch("backend.agent.get_chat_model", return_value=model):
            state = await MaintiDocAgent(self.store).ainvoke(
                "Quel code signifie un chemin Fibre Channel dégradé ?"
            )

        self.assertEqual(state["decision"], "answer")
        self.assertEqual(state["attempts"], 1)
        self.assertEqual([item["id"] for item in state["evidence"]], ["proof-1"])

    async def test_empty_text_search_retries_once_in_hybrid_mode(self) -> None:
        table_evidence = evidence()
        table_evidence["payload"]["content_type"] = "table_row"
        table_evidence["payload"]["text"] = (
            "Tableau de maintenance : Code: AL-01 ; "
            "Signification: chemin Fibre Channel dégradé."
        )
        with patch(
            "backend.agent.search_documents",
            side_effect=[[], [table_evidence]],
        ) as search, patch(
            "backend.agent.get_chat_model",
            side_effect=AssertionError("An exact table match does not need generation."),
        ):
            state = await MaintiDocAgent(self.store).ainvoke(
                "Que signifie AL-01 ?"
            )

        self.assertEqual(state["decision"], "answer")
        self.assertEqual(state["attempts"], 2)
        self.assertEqual(search.call_count, 2)
        self.assertEqual(search.call_args_list[0].args[1], "AL-01")
        self.assertEqual(search.call_args_list[0].args[3], "text")
        self.assertEqual(search.call_args_list[1].args[3], "hybrid")
        self.assertEqual(
            state["answer"],
            "Code: AL-01 ; Signification: chemin Fibre Channel dégradé.",
        )

    async def test_inc104_answer_uses_the_retrieved_ticket_row(self) -> None:
        with patch(
            "backend.agent.search_documents",
            return_value=[
                ticket_evidence(
                    "INC-104",
                    "2026-09-18",
                    "Fabric A",
                    "Perte temporaire de chemin HBA1 ; surveillance",
                    1,
                )
            ],
        ), patch(
            "backend.agent.get_chat_model",
            side_effect=AssertionError("La ligne exacte du ticket suffit."),
        ):
            state = await MaintiDocAgent(self.store).ainvoke(
                "Quelles sont les informations du ticket INC-104 ?"
            )
        self.assertEqual(state["decision"], "answer")
        self.assertIn("Date : 2026-09-18", state["answer"])
        self.assertIn("Ticket INC-104", state["answer"])
        self.assertIn("Fabric A", state["answer"])
        self.assertIn("HBA1", state["answer"])
        self.assertEqual(state["evidence"][0]["citation"]["page"], 7)
        self.assertEqual(
            state["evidence"][0]["citation"]["element_id"],
            "page-7-table-1-row-1",
        )
        self.assertIn("element_id=page-7-table-1-row-1", state["evidence"][0]["citation"]["crop_url"])

    async def test_inc104_date_answer_is_short_and_complete(self) -> None:
        with patch(
            "backend.agent.search_documents",
            return_value=[
                ticket_evidence(
                    "INC-104",
                    "2026-09-18",
                    "Fabric A",
                    "Perte temporaire de chemin HBA1 ; surveillance",
                    1,
                )
            ],
        ), patch(
            "backend.agent.get_chat_model",
            side_effect=AssertionError("La date exacte du ticket est retrouvée."),
        ):
            state = await MaintiDocAgent(self.store).ainvoke(
                "Quelle est la date de l’intervention associée au ticket INC-104 ?"
            )
        self.assertEqual(state["decision"], "answer")
        self.assertEqual(state["answer"], "Date : 2026-09-18.")
        self.assertEqual(
            state["evidence"][0]["citation"]["element_id"],
            "page-7-table-1-row-1",
        )

    async def test_b03_question_returns_its_inc117_antecedent(self) -> None:
        with patch(
            "backend.agent.search_documents",
            return_value=[
                ticket_evidence(
                    "INC-117",
                    "2026-10-02",
                    "Disque B03",
                    "Pré-alerte ; examen du groupe de protection",
                    2,
                )
            ],
        ), patch(
            "backend.agent.get_chat_model",
            side_effect=AssertionError("La ligne exacte du ticket suffit."),
        ):
            state = await MaintiDocAgent(self.store).ainvoke(
                "Le disque B03 a-t-il un antécédent ?"
            )
        self.assertEqual(state["decision"], "answer")
        self.assertIn("INC-117", state["answer"])
        self.assertIn("2026-10-02", state["answer"])
        self.assertIn("Pré-alerte", state["answer"])
        self.assertEqual(
            state["evidence"][0]["citation"]["element_id"],
            "page-7-table-1-row-2",
        )

    async def test_alarm_answer_is_structured_from_the_exact_manual_row(self) -> None:
        row = evidence()
        row["payload"]["text"] = (
            "Tableau de maintenance : Code: AL-01 ; Etat: Orange ; "
            "Signification pour le simulateur: Chemin FC degrade ; "
            "Reponse documentaire: Verifier DIAG-FC-01 et FIG-02"
        )
        row["payload"]["content_type"] = "table_row"
        with patch("backend.agent.search_documents", return_value=[row]), patch(
            "backend.agent.get_chat_model",
            side_effect=AssertionError("La ligne exacte du tableau suffit."),
        ):
            state = await MaintiDocAgent(self.store).ainvoke(
                "Que signifie l'alarme à L01 ?"
            )

        self.assertEqual(state["decision"], "answer")
        self.assertIn("Alarme AL-01", state["answer"])
        self.assertIn("État : Orange", state["answer"])
        self.assertIn("Signification pour le simulateur\nChemin FC degrade.", state["answer"])
        self.assertIn("Vérifier DIAG-FC-01 et FIG-02.", state["answer"])
        self.assertEqual(
            state["evidence"][0]["citation"]["element_id"],
            "page-5-table-1-row-1",
        )

    async def test_unknown_ticket_is_not_answered_from_an_unrelated_row(self) -> None:
        with patch(
            "backend.agent.get_chat_model",
            side_effect=AssertionError("Un ticket non retrouvé ne doit pas être inventé."),
        ):
            state = await MaintiDocAgent(self.store).ainvoke(
                "Quelles sont les informations du ticket INC-999 ?"
            )

        self.assertEqual(state["decision"], "clarify")
        self.assertEqual(state["answer"], "")
        self.assertEqual(state["attempts"], 2)
        self.assertEqual(self.search_queries, ["INC-999", "INC-999"])
        self.assertEqual(self.search_arguments[0][2], "text")
        self.assertEqual(self.search_arguments[1][2], "hybrid")

    async def test_photo_and_document_evidence_are_sent_to_the_local_vision_model(self) -> None:
        image = b"local-image-bytes"
        client = FakeVisionClient()
        with patch("backend.agent.AsyncClient", return_value=client):
            state = await MaintiDocAgent(self.store).ainvoke(
                "Quelle alarme est visible ?",
                image=image,
            )

        self.assertEqual(state["decision"], "answer")
        self.assertEqual(state["answer"], "AL-01 signifie chemin Fibre Channel dégradé.")
        self.assertEqual(client.arguments["model"], "qwen2.5vl:3b")
        self.assertEqual(
            client.arguments["messages"][1]["images"][0].value,
            image,
        )
        self.assertIn(
            "Preuves documentaires retrouvées",
            client.arguments["messages"][1]["content"],
        )

    async def test_state_question_returns_a_short_structured_answer(self) -> None:
        orange = evidence()
        orange["payload"]["text"] = (
            "Tableau de maintenance : Code: AL-01 ; Etat: Orange ; "
            "Signification pour le simulateur: Chemin FC degrade"
        )
        orange["payload"]["content_type"] = "table_row"
        orange["payload"]["page"] = 5
        orange["citation"]["page"] = 5

        green = evidence()
        green["id"] = "proof-2"
        green["payload"]["text"] = (
            "Tableau de maintenance : Code: AL-00 ; Etat: Vert ; "
            "Signification pour le simulateur: Etat nominal declare"
        )
        green["payload"]["content_type"] = "table_row"
        green["payload"]["element_id"] = "page-5-table-1-row-5"
        green["citation"]["element_id"] = "page-5-table-1-row-5"

        red = evidence()
        red["id"] = "proof-3"
        red["payload"]["text"] = (
            "Tableau de maintenance : Code: AL-03 ; Etat: Rouge ; "
            "Signification pour le simulateur: Volume indisponible"
        )
        red["payload"]["content_type"] = "table_row"
        red["payload"]["element_id"] = "page-5-table-1-row-3"
        red["citation"]["element_id"] = "page-5-table-1-row-3"

        with patch(
            "backend.agent.search_documents",
            return_value=[orange, green, red],
        ), patch(
            "backend.agent.get_chat_model",
            side_effect=AssertionError("La synthèse des états ne doit pas appeler le modèle."),
        ):
            state = await MaintiDocAgent(self.store).ainvoke(
                "Quels sont les états Orange, Vert et Rouge ?"
            )

        self.assertEqual(state["decision"], "answer")
        self.assertIn("AL-01", state["answer"])
        self.assertIn("AL-00", state["answer"])
        self.assertIn("AL-03", state["answer"])
        self.assertLessEqual(len(state["answer"]), 500)

    async def test_clarification_stops_without_an_unverified_answer(self) -> None:
        model = FakeChatModel(
            [
                {
                    "decision": "clarify",
                    "clarification_question": "Quel est le modèle du SAN ?",
                    "evidence_ids": [],
                }
            ]
        )
        with patch("backend.agent.get_chat_model", return_value=model):
            state = await MaintiDocAgent(self.store).ainvoke(
                "Mon équipement a une alarme."
            )

        self.assertEqual(state["decision"], "clarify")
        self.assertEqual(state["answer"], "")
        self.assertEqual(
            state["clarification_question"],
            "Quel est le modèle du SAN ?",
        )
        self.assertEqual(state["attempts"], 1)

    async def test_unknown_evidence_id_cannot_support_a_generated_answer(self) -> None:
        model = FakeChatModel(
            [
                {
                    "decision": "answer",
                    "answer": "Réponse non reliée à une source.",
                    "evidence_ids": ["E99"],
                }
            ]
        )
        with patch("backend.agent.get_chat_model", return_value=model):
            state = await MaintiDocAgent(self.store).ainvoke(
                "Quelle information est dans le manuel ?"
            )

        self.assertEqual(state["decision"], "answer")
        self.assertNotEqual(
            state["answer"],
            "Réponse non reliée à une source.",
        )
        self.assertEqual(state["evidence"][0]["id"], "proof-1")


if __name__ == "__main__":
    unittest.main()
