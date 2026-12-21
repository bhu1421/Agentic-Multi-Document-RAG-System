import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.graph import _stream_chain, answer_node
from backend import rag


class _FakeChain:
    def __init__(self, tokens, delay=0.0):
        self._tokens = tokens
        self._delay = delay

    def stream(self, _inputs):
        for tok in self._tokens:
            if self._delay:
                time.sleep(self._delay)
            yield SimpleNamespace(content=tok)


class TestStreaming(unittest.TestCase):
    def test_suppresses_insufficient_context_marker_from_stream(self):
        q = queue.Queue()
        chain = _FakeChain(["INSUFF", "ICIENT_", "CONTEXT"])
        full = _stream_chain(chain, {}, token_queue=q, check_insufficient=True)
        self.assertEqual(full, "INSUFFICIENT_CONTEXT")
        self.assertTrue(q.empty())

    def test_flushes_normal_answer_tokens_after_prefix_check(self):
        q = queue.Queue()
        chain = _FakeChain(["IN", "DIA ", "is ", "great."])
        full = _stream_chain(chain, {}, token_queue=q, check_insufficient=True)
        emitted = []
        while not q.empty():
            emitted.append(q.get())
        self.assertEqual(full, "INDIA is great.")
        self.assertEqual("".join(text for _, text in emitted), "INDIA is great.")

    def test_stream_agentic_response_emits_tokens_before_node_completes(self):
        """Regression test: tokens must stream live, not after generate_answer ends."""
        node_finished = threading.Event()

        class _FakeGraph:
            def stream(self, state, stream_mode="updates"):
                q = state["token_queue"]
                q.put(("token", "hello "))
                time.sleep(0.05)
                q.put(("token", "world"))
                node_finished.set()
                yield {"generate_answer": {"answer": "hello world", "source_type": "llm_knowledge", "timings": {}}}

        with patch.object(rag, "get_compiled_graph", return_value=_FakeGraph()):
            first_token_seen_before_finish = False
            for kind, payload in rag.stream_agentic_response("hi"):
                if kind == "token" and payload == "hello " and not node_finished.is_set():
                    first_token_seen_before_finish = True

        self.assertTrue(first_token_seen_before_finish)

    def test_answer_node_does_not_hallucinate_when_web_search_failed(self):
        q = queue.Queue()
        state = {
            "query": "What is the gold price today?",
            "chat_history": [],
            "retrieved_docs": [],
            "web_search_attempted": True,
            "source_type": "web",
            "token_queue": q,
            "timings": {},
        }
        with patch("backend.graph.get_llm") as mock_llm:
            result = answer_node(state)
        mock_llm.assert_called_once()  # factory called, never invoked
        self.assertEqual(result["source_type"], "web")
        self.assertIn("couldn't retrieve live web search", result["answer"].lower())
        self.assertFalse(q.empty())


if __name__ == "__main__":
    unittest.main()
