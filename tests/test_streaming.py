import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from backend import graph, rag


class _FakeChain:
    def __init__(self, tokens):
        self._tokens = tokens

    def stream(self, _inputs):
        for tok in self._tokens:
            yield SimpleNamespace(content=tok)


class TestStudyPipeline(unittest.TestCase):
    def test_format_context_uses_one_based_pdf_page_citations(self):
        docs = [
            Document(page_content="Revenue grew 20%.", metadata={"source": "report.pdf", "page": 0}),
            Document(page_content="Notes summary.", metadata={"source": "notes.md", "page": None}),
        ]
        context = graph.format_context_with_citations(docs)
        self.assertIn("[Source: report.pdf, p.1]", context)
        self.assertIn("[Source: notes.md]", context)

    def test_contextualize_skips_llm_when_no_history(self):
        with patch("backend.graph.get_llm") as mock_llm:
            out = graph.contextualize_node({"query": "Summarize my PDF", "chat_history": [], "timings": {}})
        self.assertEqual(out["search_query"], "Summarize my PDF")
        mock_llm.assert_not_called()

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
        with patch("backend.graph.get_llm") as mock_llm:
            out = graph.answer_node(state)
        mock_llm.assert_not_called()
        self.assertIn("couldn't find relevant information", out["answer"].lower())
        self.assertFalse(q.empty())

    def test_stream_chain_emits_every_token(self):
        q = queue.Queue()
        full = graph._stream_chain(_FakeChain(["See ", "[resume.pdf, p.1]"]), {}, token_queue=q)
        tokens = []
        while not q.empty():
            tokens.append(q.get())
        self.assertEqual(full, "See [resume.pdf, p.1]")
        self.assertEqual(tokens, [("token", "See "), ("token", "[resume.pdf, p.1]")])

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

        with patch.object(rag, "get_compiled_graph", return_value=_FakeGraph()):
            first_token_seen_before_finish = False
            meta = {}
            for kind, payload in rag.stream_answer("hi"):
                if kind == "token" and payload == "hello " and not node_finished.is_set():
                    first_token_seen_before_finish = True
                if kind == "meta":
                    meta = payload

        self.assertTrue(first_token_seen_before_finish)
        self.assertEqual(meta.get("run_id"), str(captured_config.get("run_id")))
        self.assertEqual(captured_config.get("run_name"), "study_assistant")

    def test_contextualize_calls_llm_with_history(self):
        fake_llm = MagicMock()
        fake_resp = MagicMock(content="What projects are on Bhuvan's resume?")
        with patch.object(graph, "get_llm", return_value=fake_llm), \
             patch.object(graph, "_CONTEXTUALIZE_PROMPT") as mock_prompt:
            mock_prompt.__or__.return_value.invoke.return_value = fake_resp
            out = graph.contextualize_node({
                "query": "What are his projects?",
                "chat_history": [{"role": "user", "content": "Summarize Bhuvan's resume"}],
                "timings": {},
            })
        self.assertEqual(out["search_query"], "What projects are on Bhuvan's resume?")


if __name__ == "__main__":
    unittest.main()
