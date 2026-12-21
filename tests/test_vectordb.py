from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from backend import config, vectordb


class TestPineconeVectorDB(unittest.TestCase):
    def tearDown(self):
        vectordb.get_pinecone_index.cache_clear()

    def test_raises_clear_error_on_dimension_mismatch(self):
        fake_pc = MagicMock()
        fake_pc.list_indexes.return_value = [SimpleNamespace(name=config.PINECONE_INDEX_NAME)]
        fake_pc.describe_index.return_value = SimpleNamespace(dimension=config.EMBEDDING_DIM + 128)

        vectordb.get_pinecone_index.cache_clear()
        with patch.object(vectordb, "get_pinecone_client", return_value=fake_pc):
            with self.assertRaises(ValueError) as ctx:
                vectordb.get_pinecone_index()
        self.assertIn("dimension", str(ctx.exception).lower())

    def test_clean_metadata_omits_none_values(self):
        chunk = Document(
            page_content="hello",
            metadata={
                "chunk_id": "p1:0",
                "chunk_index": 0,
                "parent_id": "p1",
                "source": "folder/notes.md",
                "page": None,
                "section": None,
                "file_type": "md",
            },
        )
        meta = vectordb._clean_metadata(chunk)
        self.assertEqual(meta["source"], "notes.md")
        self.assertNotIn("page", meta)
        self.assertNotIn("section", meta)
        self.assertEqual(meta["text"], "hello")

    def test_query_similar_builds_source_filter_and_maps_documents(self):
        fake_index = MagicMock()
        fake_index.query.return_value = SimpleNamespace(
            matches=[
                SimpleNamespace(
                    id="p1:0",
                    metadata={"text": "passage text", "source": "resume.pdf", "page": 0, "chunk_index": 0, "parent_id": "p1"},
                )
            ]
        )
        fake_embeddings = MagicMock()
        fake_embeddings.embed_query.return_value = [0.1, 0.2]

        with patch.object(vectordb, "get_pinecone_index", return_value=fake_index), \
             patch.object(vectordb, "get_embeddings", return_value=fake_embeddings):
            docs = vectordb.query_similar("skills", top_k=5, target_sources=["resume.pdf"])

        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].page_content, "passage text")
        self.assertEqual(docs[0].metadata["source"], "resume.pdf")
        _, kwargs = fake_index.query.call_args
        self.assertEqual(kwargs["filter"], {"source": {"$in": ["resume.pdf"]}})


if __name__ == "__main__":
    unittest.main()
