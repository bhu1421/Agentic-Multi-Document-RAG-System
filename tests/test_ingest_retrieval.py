import os
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from backend.ingest import _get_vision_provider, _needs_vision, chunk_documents
from backend.retrieval import (
    _reading_order_key,
    add_neighbor_chunks,
    search_web_tavily,
    select_top_chunks,
)


class TestIngestAndRetrieval(unittest.TestCase):
    def test_assigns_deterministic_chunk_ids_and_indices(self):
        text = "\n\n".join(f"Paragraph {i}: " + ("word " * 120) for i in range(5))
        doc = Document(page_content=text, metadata={"source": "report.pdf", "page": 2})
        chunks = chunk_documents([doc])

        self.assertGreater(len(chunks), 1)
        parent_id = chunks[0].metadata["parent_id"]
        self.assertEqual([c.metadata["chunk_index"] for c in chunks], list(range(len(chunks))))
        self.assertEqual([c.metadata["chunk_id"] for c in chunks], [f"{parent_id}:{i}" for i in range(len(chunks))])

    def test_reading_order_key_handles_none_page_and_int_page(self):
        docs = [
            Document(page_content="c", metadata={"source": "a.pdf", "page": 1, "chunk_index": 2}),
            Document(page_content="a", metadata={"source": "a.pdf", "page": None, "chunk_index": 1}),
            Document(page_content="b", metadata={"source": "a.pdf", "page": 1, "chunk_index": 0}),
            Document(page_content="0", metadata={"source": "a.pdf", "page": None, "chunk_index": 0}),
        ]
        ordered = sorted(docs, key=_reading_order_key)
        self.assertEqual([d.page_content for d in ordered], ["0", "a", "b", "c"])

    def test_add_neighbor_chunks_fetches_exact_adjacent_ids(self):
        fetched_ids = []

        def fake_fetch(ids):
            fetched_ids.extend(ids)
            return [
                Document(page_content="chunk 149", metadata={"chunk_id": "bigdoc:149", "parent_id": "bigdoc", "chunk_index": 149, "source": "notes.md"}),
                Document(page_content="chunk 151", metadata={"chunk_id": "bigdoc:151", "parent_id": "bigdoc", "chunk_index": 151, "source": "notes.md"}),
            ]

        matched = [
            Document(page_content="chunk 150", metadata={"chunk_id": "bigdoc:150", "parent_id": "bigdoc", "chunk_index": 150, "source": "notes.md"})
        ]
        expanded = add_neighbor_chunks(matched, fetch_fn=fake_fetch, neighbor_window=1)
        self.assertEqual(fetched_ids, ["bigdoc:149", "bigdoc:151"])
        self.assertEqual([d.metadata["chunk_index"] for d in expanded], [149, 150, 151])

    def test_select_top_chunks_filters_noise_and_keeps_top_one_fallback(self):
        docs = [Document(page_content=f"d{i}") for i in range(5)]
        kept, kept_scores = select_top_chunks(docs, [3.0, 1.0, -2.0, -5.0, -6.0], max_k=4, min_score=0.35)
        self.assertEqual([d.page_content for d in kept], ["d0", "d1"])
        self.assertEqual(kept_scores, [3.0, 1.0])

        # Even when all scores are below min_score, top-1 is kept for downstream refusal scoring.
        fallback_docs, fallback_scores = select_top_chunks(docs[:2], [-4.0, -6.0], max_k=4, min_score=0.35)
        self.assertEqual([d.page_content for d in fallback_docs], ["d0"])
        self.assertEqual(fallback_scores, [-4.0])

    def test_needs_vision_flags_images_and_low_text_pages(self):
        self.assertTrue(_needs_vision("long text " * 30, image_count=1))
        self.assertTrue(_needs_vision("short", image_count=0))
        self.assertFalse(_needs_vision("normal page text " * 20, image_count=0))

    def test_get_vision_provider_detects_gemini_openai_or_none(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(_get_vision_provider())
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-key"}, clear=True):
            provider, key, model = _get_vision_provider()
            self.assertEqual((provider, key, model), ("gemini", "g-key", "gemini-2.5-flash"))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "o-key"}, clear=True):
            provider, key, model = _get_vision_provider()
            self.assertEqual((provider, key, model), ("openai", "o-key", "gpt-4o-mini"))

    def test_oversized_markdown_table_repeats_header_on_each_chunk(self):
        header = "| Metric | Description | Target |"
        sep = "|---|---|---|"
        rows = [f"| Metric {i} | " + ("details " * 18) + f"| > {i}% |" for i in range(10)]
        table = "\n".join([header, sep, *rows])
        doc = Document(page_content=f"Intro paragraph.\n\n{table}", metadata={"source": "notes.pdf", "page": 0})

        chunks = chunk_documents([doc])
        table_chunks = [c.page_content for c in chunks if "| Metric " in c.page_content]
        self.assertGreater(len(table_chunks), 1)
        for tc in table_chunks:
            self.assertTrue(tc.startswith(f"{header}\n{sep}\n"))

    def test_search_web_tavily_skips_without_key_and_maps_results(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(search_web_tavily("latest python release"), [])

        fake_resp = unittest.mock.MagicMock()
        fake_resp.json.return_value = {
            "results": [
                {"title": "Python Docs", "url": "https://docs.python.org", "content": "Python 3.13 notes."}
            ]
        }
        with patch.dict(os.environ, {"TAVILY_API_KEY": "tvly-test"}, clear=True), \
             patch("requests.post", return_value=fake_resp) as mock_post:
            docs = search_web_tavily("python release", max_results=3)

        mock_post.assert_called_once()
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].metadata["source"], "Python Docs")
        self.assertEqual(docs[0].metadata["url"], "https://docs.python.org")
        self.assertEqual(docs[0].metadata["file_type"], "web")


if __name__ == "__main__":
    unittest.main()
