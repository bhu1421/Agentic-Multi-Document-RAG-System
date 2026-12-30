import unittest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from backend import config, pipeline, query


def _fake_llm(output):
    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(lambda _x: output)
    return llm


class TestQueryValidation(unittest.TestCase):
    def test_rejects_empty_query(self):
        self.assertIsNotNone(pipeline.validate_query("   "))

    def test_rejects_oversized_query(self):
        self.assertIsNotNone(pipeline.validate_query("x" * (config.MAX_QUERY_LENGTH + 1)))

    def test_allows_normal_and_security_study_questions(self):
        self.assertIsNone(pipeline.validate_query("Summarize chapter 2"))
        self.assertIsNone(pipeline.validate_query("Explain how prompt injection and phishing attacks work"))


class TestRouterAndRewrite(unittest.TestCase):
    def test_no_indexed_sources_skips_llm(self):
        llm = MagicMock()
        result = query.route_and_contextualize("Summarize my PDF", llm, [])
        self.assertEqual(result, {"standalone_query": "Summarize my PDF", "strategy": "general_knowledge", "sources": []})
        llm.with_structured_output.assert_not_called()

    def test_match_sources_in_query_respects_boundaries(self):
        self.assertEqual(query.match_sources_in_query("Summarize resume.pdf please", ["resume.pdf", "notes.md"]), ["resume.pdf"])
        self.assertEqual(query.match_sources_in_query("Check my_notes.md", ["notes.md"]), [])
        self.assertEqual(query.match_sources_in_query("Compare LLM EvalS.pdf and notes.md", ["LLM EvalS.pdf", "notes.md"]), ["LLM EvalS.pdf", "notes.md"])

    def test_turn_one_filename_match_skips_llm(self):
        llm = MagicMock()
        result = query.route_and_contextualize("Summarize resume.pdf", llm, ["resume.pdf", "notes.md"])
        self.assertEqual(result, {"standalone_query": "Summarize resume.pdf", "strategy": "targeted_search", "sources": ["resume.pdf"]})
        llm.with_structured_output.assert_not_called()

    def test_turn_one_selected_sources_filter_skips_llm(self):
        llm = MagicMock()
        result = query.route_and_contextualize(
            "Summarize key metrics",
            llm,
            ["resume.pdf", "notes.md"],
            selected_sources=["notes.md", "deleted.pdf"],
        )
        self.assertEqual(result, {"standalone_query": "Summarize key metrics", "strategy": "targeted_search", "sources": ["notes.md"]})
        llm.with_structured_output.assert_not_called()

    def test_followup_merges_contextualize_and_upgrades_to_targeted_search(self):
        llm = _fake_llm(query.RouterDecision(standalone_query="What projects are on resume.pdf?", strategy="document_search"))
        result = query.route_and_contextualize(
            "What are his projects?",
            llm,
            ["resume.pdf", "notes.md"],
            chat_history=[{"role": "user", "content": "Summarize resume.pdf"}],
        )
        self.assertEqual(result["standalone_query"], "What projects are on resume.pdf?")
        self.assertEqual(result["strategy"], "targeted_search")
        self.assertEqual(result["sources"], ["resume.pdf"])
        self.assertEqual(llm.with_structured_output.call_count, 1)

    def test_general_knowledge_when_no_file_matches(self):
        llm = _fake_llm(query.RouterDecision(standalone_query="Hi there!", strategy="general_knowledge"))
        result = query.route_and_contextualize("Hi there!", llm, ["resume.pdf"])
        self.assertEqual(result, {"standalone_query": "Hi there!", "strategy": "general_knowledge", "sources": []})

    def test_reuses_reranker_scores_and_sets_confidence(self):
        state = {"retrieved_docs": [Document(page_content="doc")], "reranker_scores": [2.0, 1.0], "timings": {}}
        result = query.evaluate_retrieval_node(state)
        self.assertGreater(result["retrieval_confidence"], 0.7)

    def test_returns_none_confidence_when_unscored(self):
        state = {"retrieved_docs": [Document(page_content="doc")] * 5, "reranker_scores": [], "timings": {}}
        result = query.evaluate_retrieval_node(state)
        self.assertIsNone(result["retrieval_confidence"])
        self.assertEqual(
            query.route_after_evaluation({**state, **result, "retrieval_attempts": 0}),
            "generate_answer",
        )

    def test_rewrite_preserves_original_query(self):
        fake_llm = MagicMock()
        fake_resp = MagicMock(content="expanded retrieval search query")
        with patch.object(query.config, "get_llm", return_value=fake_llm), \
             patch.object(query, "_REWRITE_PROMPT") as mock_prompt:
            mock_prompt.__or__.return_value.invoke.return_value = fake_resp
            updates = query.rewrite_query_node(
                {"query": "original question", "search_query": "original question", "retrieval_attempts": 0, "timings": {}}
            )
        self.assertNotIn("query", updates)
        self.assertEqual(updates["search_query"], "expanded retrieval search query")
        self.assertEqual(updates["retrieval_attempts"], 1)


if __name__ == "__main__":
    unittest.main()
