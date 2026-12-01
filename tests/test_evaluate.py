from __future__ import annotations

import json
import os
import tempfile
import unittest

from tokenreducer.evaluate import Document, Question, evaluate, load_dataset, matches
from tokenreducer.llm import CallableClient
from tokenreducer.samples import UNIVERSITY_TXT


def _mock_llm(prompt: str, system: str | None = None) -> str:
    if "Hannover" in prompt:
        return "Hannover"
    return "unknown"


class EvaluateTests(unittest.TestCase):
    def test_matches_normalises(self) -> None:
        self.assertTrue(matches("The answer is Hannover.", ["hannover"]))
        self.assertFalse(matches("Berlin", ["hannover"]))

    def test_evaluate_reports_accuracy_and_savings(self) -> None:
        documents = [
            Document(
                text=UNIVERSITY_TXT,
                questions=[Question("Which city?", ["Hannover"])],
            )
        ]
        report = evaluate(
            documents,
            CallableClient(_mock_llm),
            tokenizer="heuristic",
            mode="direct",
        )
        self.assertEqual(report["questions"], 1)
        self.assertEqual(report["accuracy_original"], 100.0)
        self.assertEqual(report["accuracy_compressed"], 100.0)
        self.assertGreater(report["savings_pct"], 0)
        self.assertEqual(len(report["rows"]), 1)
        self.assertIn("net_savings_pct", report)
        self.assertIn("prompt_overhead_tokens", report)
        self.assertGreater(report["prompt_overhead_tokens"], 0)
        # Net savings include the system prompt and per-question boilerplate,
        # so they can never exceed document-only savings.
        self.assertLessEqual(report["net_savings_pct"], report["savings_pct"])

    def test_hint_is_charged_when_no_system_prompt(self) -> None:
        documents = [
            Document(
                text=UNIVERSITY_TXT,
                questions=[Question("Which city?", ["Hannover"])],
            )
        ]
        with_system = evaluate(
            documents,
            CallableClient(_mock_llm),
            tokenizer="heuristic",
            mode="direct",
        )
        without_system = evaluate(
            documents,
            CallableClient(_mock_llm),
            tokenizer="heuristic",
            mode="direct",
            system=None,
        )
        self.assertEqual(with_system["hint_tokens"], 0)
        self.assertGreater(without_system["hint_tokens"], 0)
        self.assertEqual(without_system["system_tokens"], 0)
        self.assertLessEqual(
            without_system["net_savings_pct"], without_system["savings_pct"]
        )

    def test_chat_client_works_without_api_key(self) -> None:
        from tokenreducer.llm import ChatCompletionsClient

        client = ChatCompletionsClient(
            "local-model",
            base_url="http://localhost:11434/v1",
            api_key_env="TOKENREDUCER_TEST_MISSING_KEY",
        )
        self.assertEqual(client.api_key, "")
        self.assertEqual(client.base_url, "http://localhost:11434/v1")

    def test_chat_client_requires_an_explicit_endpoint(self) -> None:
        from unittest import mock

        from tokenreducer.llm import ChatCompletionsClient

        with mock.patch.dict(
            os.environ,
            {"TOKENREDUCER_BASE_URL": "", "OPENAI_BASE_URL": ""},
        ):
            with self.assertRaises(ValueError):
                ChatCompletionsClient("local-model")

    def test_transport_mode_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate(
                [Document("x", [Question("q", ["a"])])],
                CallableClient(_mock_llm),
                tokenizer="heuristic",
                mode="transport",
            )

    def test_load_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "document": "hello",
                            "questions": [{"q": "q?", "answers": ["hello"]}],
                        }
                    )
                    + "\n"
                )
            documents = load_dataset(path)
            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0].questions[0].q, "q?")


if __name__ == "__main__":
    unittest.main()
