import unittest
from unittest.mock import MagicMock

from langchain_core.runnables import RunnableLambda

from backend.router import RouterDecision, route_query


def _fake_llm(output):
    llm = MagicMock()
    llm.with_structured_output.return_value = RunnableLambda(lambda _x: output)
    return llm


class TestRouter(unittest.TestCase):
    def test_valid_targeted_search_keeps_exact_source(self):
        llm = _fake_llm(RouterDecision(strategy="targeted_search", sources=["resume.pdf"]))
        result = route_query("Summarize resume.pdf", llm, ["resume.pdf", "notes.md"])
        self.assertEqual(result, {"strategy": "targeted_search", "sources": ["resume.pdf"]})

    def test_invalid_targeted_source_falls_back_to_all_docs(self):
        llm = _fake_llm(RouterDecision(strategy="targeted_search", sources=["missing.pdf"]))
        result = route_query("Check missing.pdf", llm, ["resume.pdf"])
        self.assertEqual(result, {"strategy": "all_docs", "sources": []})

    def test_handles_dict_output_from_older_langchain(self):
        llm = _fake_llm({"strategy": "llm_knowledge", "sources": [], "reasoning": "general"})
        result = route_query("Explain how to analyze a resume", llm, ["resume.pdf"])
        self.assertEqual(result["strategy"], "llm_knowledge")


if __name__ == "__main__":
    unittest.main()
