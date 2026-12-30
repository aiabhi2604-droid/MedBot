import unittest

from app import create_app


class FakeRagChain:
    def __init__(self) -> None:
        self.last_input: dict[str, str] | None = None

    def invoke(self, input: dict[str, str]) -> dict[str, str]:
        self.last_input = input
        return {"answer": "Acromegaly is caused by excess growth hormone."}


class FlaskAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rag_chain = FakeRagChain()
        self.app = create_app(self.rag_chain)
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def test_homepage_renders_chat_interface(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"MedBot", response.data)

    def test_chat_sends_question_to_rag_chain(self) -> None:
        response = self.client.post(
            "/api/chat",
            json={"question": "  What is acromegaly?  "},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {"answer": "Acromegaly is caused by excess growth hormone."},
        )
        self.assertEqual(
            self.rag_chain.last_input,
            {"input": "What is acromegaly?"},
        )

    def test_chat_rejects_empty_question(self) -> None:
        response = self.client.post("/api/chat", json={"question": "  "})

        self.assertEqual(response.status_code, 400)
        self.assertIn("Enter a question", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
