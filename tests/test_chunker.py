from types import SimpleNamespace
import unittest
from langchain_core.documents import Document

from backend.chunker import chunk_documents
from backend.retrieval import _reading_order_key, expand_to_parent_context


class TestChunkerAndReadingOrder(unittest.TestCase):
    def test_assigns_monotonic_chunk_index(self):
        text = "\n\n".join(f"Paragraph {i}: " + ("word " * 120) for i in range(5))
        doc = Document(page_content=text, metadata={"source": "report.pdf", "page": 2, "user_id": "u1"})
        chunks = chunk_documents([doc])

        self.assertGreater(len(chunks), 1)
        indices = [c.metadata["chunk_index"] for c in chunks]
        self.assertEqual(indices, list(range(len(chunks))))
        self.assertEqual(len({c.metadata["parent_id"] for c in chunks}), 1)
        self.assertTrue(all(c.metadata["user_id"] == "u1" for c in chunks))

    def test_reading_order_key_handles_none_page_and_int_page(self):
        docs = [
            Document(page_content="c", metadata={"page": 1, "chunk_index": 2}),
            Document(page_content="a", metadata={"page": None, "chunk_index": 1}),
            Document(page_content="b", metadata={"page": 1, "chunk_index": 0}),
            Document(page_content="0", metadata={"page": None, "chunk_index": 0}),
        ]
        ordered = sorted(docs, key=_reading_order_key)
        self.assertEqual([d.page_content for d in ordered], ["0", "a", "b", "c"])

    def test_parent_expansion_preserves_late_matched_chunk_in_large_doc(self):
        """Regression test: matched chunk #150 in a 200-chunk single-parent doc must never be dropped."""
        records = [
            SimpleNamespace(
                payload={
                    "page_content": f"chunk {i}",
                    "metadata": {"chunk_id": f"c{i}", "parent_id": "bigdoc", "page": None, "chunk_index": i},
                }
            )
            for i in range(200)
        ]

        class _FakeClient:
            def scroll(self, **_kwargs):
                return records, None

        store = SimpleNamespace(client=_FakeClient(), collection_name="test")
        matched = [
            Document(
                page_content="chunk 150",
                metadata={"chunk_id": "c150", "parent_id": "bigdoc", "page": None, "chunk_index": 150},
            )
        ]
        expanded = expand_to_parent_context(matched, store, neighbor_window=1)
        self.assertEqual([d.metadata["chunk_index"] for d in expanded], [149, 150, 151])


if __name__ == "__main__":
    unittest.main()
