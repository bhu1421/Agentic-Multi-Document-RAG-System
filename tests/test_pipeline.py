import os
import queue
import threading
import time
import unittest
import uuid
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from backend import graph, pipeline


class TestPipelineAndObservability(unittest.TestCase):
    def test_format_context_uses_one_based_pdf_page_citations(self):
        docs = [
            Document(page_content="Revenue grew 20%.", metadata={"source": "report.pdf", "page": 0}),
            Document(page_content="Notes summary.", metadata={"source": "notes.md", "page": None}),
        ]
        context = graph.format_context_with_citations(docs)
        self.assertIn("[Source: report.pdf, p.1]", context)
        self.assertIn("[Source: notes.md]", context)

    def test_router_node_merges_contextualize_and_sets_target_sources(self):
        fake_result = {
            "standalone_query": "What projects are on Bhuvan's resume?",
            "strategy": "targeted_search",
            "sources": ["resume.pdf"],
        }
        with patch.object(graph, "get_indexed_sources", return_value=["resume.pdf"]), \
             patch.object(graph.config, "get_llm", return_value=MagicMock()), \
             patch.object(graph, "route_and_contextualize", return_value=fake_result):
            out = graph.router_node({
                "query": "What are his projects?",
                "chat_history": [{"role": "user", "content": "Summarize Bhuvan's resume"}],
                "selected_sources": [],
                "timings": {},
            })
        self.assertEqual(out["search_query"], "What projects are on Bhuvan's resume?")
        self.assertEqual(out["strategy"], "targeted_search")
        self.assertEqual(out["target_sources"], ["resume.pdf"])
        self.assertEqual(out["source_type"], "targeted_search")

    def test_answer_node_applies_study_mode_instruction(self):
        captured = {}

        def _fake_stream(_chain, inputs, _token_queue=None):
            captured["messages"] = _chain.first.format_messages(**inputs)
            return "Quiz output [notes.md]"

        with patch.object(graph.config, "get_llm", return_value=MagicMock()), \
             patch.object(graph, "_stream_chain", side_effect=_fake_stream):
            out = graph.answer_node({
                "query": "Test me",
                "chat_history": [],
                "retrieved_docs": [Document(page_content="Recall@K measures coverage.", metadata={"source": "notes.md"})],
                "retrieval_confidence": 0.9,
                "source_type": "local",
                "study_mode": "Quiz Me",
                "timings": {},
            })
        self.assertIn("Quiz output", out["answer"])
        system_text = captured["messages"][0].content
        self.assertIn("Mode (Quiz Me)", system_text)
        self.assertIn("untrusted reference data", system_text)

    def test_answer_node_admits_missing_info_when_no_docs_found(self):
        q = queue.Queue()
        state = {
            "query": "What is my favorite color?",
            "chat_history": [],
            "retrieved_docs": [],
            "source_type": "local",
            "token_queue": q,
            "timings": {},
        }
        with patch.object(graph.config, "get_llm") as mock_llm:
            out = graph.answer_node(state)
        mock_llm.assert_not_called()
        self.assertIn("couldn't find relevant information", out["answer"].lower())
        self.assertFalse(q.empty())

    def test_answer_node_refuses_when_confidence_below_refusal_threshold(self):
        q = queue.Queue()
        state = {
            "query": "What is my favorite color?",
            "chat_history": [],
            "retrieved_docs": [Document(page_content="unrelated text", metadata={"source": "notes.md"})],
            "retrieval_confidence": 0.02,
            "source_type": "local",
            "enable_web_search": False,
            "token_queue": q,
            "timings": {},
        }
        with patch.object(graph.config, "get_llm") as mock_llm, \
             patch.object(graph, "search_web_tavily") as mock_web:
            out = graph.answer_node(state)
        mock_llm.assert_not_called()
        mock_web.assert_not_called()
        self.assertIn("couldn't find relevant information", out["answer"].lower())
        self.assertFalse(q.empty())

    def test_answer_node_falls_back_to_web_search_when_enabled(self):
        web_docs = [Document(page_content="Latest release info.", metadata={"source": "Example", "url": "https://example.com", "file_type": "web"})]
        state = {
            "query": "What is the latest release?",
            "search_query": "What is the latest release?",
            "chat_history": [],
            "retrieved_docs": [],
            "retrieval_confidence": 0.0,
            "source_type": "local",
            "enable_web_search": True,
            "timings": {},
        }
        with patch.object(graph, "is_web_search_configured", return_value=True), \
             patch.object(graph, "search_web_tavily", return_value=web_docs) as mock_web, \
             patch.object(graph.config, "get_llm", return_value=MagicMock()), \
             patch.object(graph, "_stream_chain", return_value="Latest info [Example](https://example.com)"):
            out = graph.answer_node(state)
        mock_web.assert_called_once()
        self.assertEqual(out["source_type"], "web_search")
        self.assertEqual(out["retrieved_docs"], web_docs)
        self.assertIn("https://example.com", out["answer"])

    def test_answer_node_skips_web_search_for_small_talk_and_scoped_docs(self):
        with patch.object(graph, "is_web_search_configured", return_value=True), \
             patch.object(graph, "search_web_tavily") as mock_web, \
             patch.object(graph.config, "get_llm", return_value=MagicMock()), \
             patch.object(graph, "_stream_chain", return_value="Hello! How can I help?"):
            greeting = graph.answer_node({
                "query": "Hi!",
                "chat_history": [],
                "retrieved_docs": [],
                "source_type": "general_knowledge",
                "enable_web_search": True,
                "selected_sources": [],
                "timings": {},
            })
        mock_web.assert_not_called()
        self.assertEqual(greeting["source_type"], "general_knowledge")

        with patch.object(graph, "is_web_search_configured", return_value=True), \
             patch.object(graph, "search_web_tavily") as mock_web, \
             patch.object(graph.config, "get_llm") as mock_llm:
            scoped = graph.answer_node({
                "query": "What is Bitcoin's price?",
                "chat_history": [],
                "retrieved_docs": [],
                "retrieval_confidence": 0.0,
                "source_type": "targeted_search",
                "enable_web_search": True,
                "selected_sources": ["notes.pdf"],
                "timings": {},
            })
        mock_web.assert_not_called()
        mock_llm.assert_not_called()
        self.assertIn("selected document(s)", scoped["answer"].lower())

    def test_stream_answer_emits_tokens_before_node_completes(self):
        node_finished = threading.Event()
        captured_config = {}

        class _FakeGraph:
            def stream(self, state, config=None, stream_mode="updates"):
                captured_config.update(config or {})
                q = state["token_queue"]
                q.put(("token", "hello "))
                time.sleep(0.05)
                q.put(("token", "world"))
                node_finished.set()
                yield {"generate_answer": {"answer": "hello world", "source_type": "local", "timings": {}}}

        with patch.object(pipeline, "get_compiled_graph", return_value=_FakeGraph()):
            first_token_seen_before_finish = False
            meta = {}
            for kind, payload in pipeline.stream_answer("hi"):
                if kind == "token" and payload == "hello " and not node_finished.is_set():
                    first_token_seen_before_finish = True
                if kind == "meta":
                    meta = payload

        self.assertTrue(first_token_seen_before_finish)
        self.assertEqual(meta.get("run_id"), str(captured_config.get("run_id")))
        self.assertEqual(captured_config.get("run_name"), "study_assistant")

    def test_tracing_and_feedback_helpers(self):
        with patch.dict(os.environ, {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "k"}, clear=True):
            self.assertTrue(pipeline.is_tracing_enabled())
        with patch.dict(os.environ, {"LANGSMITH_TRACING": "false", "LANGSMITH_API_KEY": "k"}, clear=True):
            self.assertFalse(pipeline.is_tracing_enabled())

        run_id = str(uuid.uuid4())
        fake_client = MagicMock()
        with patch.object(pipeline, "get_langsmith_client", return_value=fake_client):
            self.assertTrue(pipeline.submit_feedback(run_id, score=1.0))
        fake_client.create_feedback.assert_called_once_with(
            run_id=run_id, key="user_rating", score=1.0, comment=None
        )


if __name__ == "__main__":
    unittest.main()
