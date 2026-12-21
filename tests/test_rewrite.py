import unittest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from backend import rewrite


class TestRewrite(unittest.TestCase):
    def test_reuses_reranker_scores_and_sets_confidence(self):
        state = {
            "retrieved_docs": [Document(page_content="doc")],
            "reranker_scores": [2.0, 1.0],
            "timings": {},
        }
        result = rewrite.evaluate_retrieval_node(state)
        self.assertIsNotNone(result["retrieval_confidence"])
        self.assertGreater(result["retrieval_confidence"], 0.7)

    def test_returns_none_confidence_when_unscored(self):
        state = {
            "retrieved_docs": [Document(page_content="doc")] * 10,
            "reranker_scores": [],
            "timings": {},
        }
        result = rewrite.evaluate_retrieval_node(state)
        self.assertIsNone(result["retrieval_confidence"])
        self.assertEqual(
            rewrite.route_after_evaluation({**state, **result, "retrieval_attempts": 0}),
            "generate_answer",
        )

    def test_rewrite_preserves_original_query(self):
        fake_llm = MagicMock()
        fake_response = MagicMock(content="expanded retrieval search query")
        with patch.object(rewrite, "get_llm", return_value=fake_llm), \
             patch.object(rewrite, "_REWRITE_PROMPT") as mock_prompt:
            mock_prompt.__or__.return_value.invoke.return_value = fake_response
            state = {"query": "original user question", "search_query": "original user question", "retrieval_attempts": 0, "timings": {}}
            updates = rewrite.rewrite_query_node(state)

        self.assertNotIn("query", updates)
        self.assertEqual(updates["search_query"], "expanded retrieval search query")
        self.assertEqual(updates["retrieval_attempts"], 1)


if __name__ == "__main__":
    unittest.main()
