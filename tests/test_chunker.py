import unittest
from langchain_core.documents import Document

from backend.chunker import chunk_documents
from backend.retrieval import _reading_order_key, add_neighbor_chunks


class TestChunkerAndNeighborChunks(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
