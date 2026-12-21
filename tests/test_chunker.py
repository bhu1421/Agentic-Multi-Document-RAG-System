import unittest
from langchain_core.documents import Document

from backend.chunker import chunk_documents
from backend.retrieval import _reading_order_key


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


if __name__ == "__main__":
    unittest.main()
