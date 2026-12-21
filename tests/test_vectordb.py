from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend import config, vectordb


class TestVectorDBDimensionCheck(unittest.TestCase):
    def tearDown(self):
        vectordb.get_vector_store.cache_clear()

    def test_raises_clear_error_on_embedding_dim_mismatch(self):
        fake_client = SimpleNamespace(
            get_collection=lambda _name: SimpleNamespace(
                config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=config.EMBEDDING_DIM + 128)))
            )
        )
        vectordb.get_vector_store.cache_clear()
        with patch.object(vectordb, "get_embeddings", return_value=object()), \
             patch.object(vectordb, "get_qdrant_client", return_value=fake_client):
            with self.assertRaises(ValueError) as ctx:
                vectordb.get_vector_store()
        self.assertIn("vector dim", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
