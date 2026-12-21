import unittest
from langchain_core.documents import Document

from backend.bm25 import _tokenise, reciprocal_rank_fusion


class TestBM25AndRRF(unittest.TestCase):
    def test_tokenise_splits_non_alphanumeric_and_drops_stopwords(self):
        self.assertEqual(_tokenise("What is the GPT-4.1 API_v2?"), ["gpt", "4", "1", "api", "v2"])

    def test_weighted_rrf_prefers_dense_over_noisy_bm25_tie(self):
        dense_top = Document(page_content="semantic hit", metadata={"chunk_id": "d1"})
        bm25_noise = Document(page_content="keyword noise", metadata={"chunk_id": "b1"})
        fused = reciprocal_rank_fusion(
            dense_docs=[dense_top, bm25_noise],
            bm25_docs=[bm25_noise, dense_top],
            k=60,
            dense_weight=0.7,
            bm25_weight=0.3,
        )
        self.assertEqual(fused[0].metadata["chunk_id"], "d1")

    def test_rrf_boosts_documents_in_both_lists_and_deduplicates(self):
        d1 = Document(page_content="only dense", metadata={"chunk_id": "c1"})
        d2 = Document(page_content="both lists", metadata={"chunk_id": "c2"})
        d3 = Document(page_content="only bm25", metadata={"chunk_id": "c3"})

        fused = reciprocal_rank_fusion(dense_docs=[d1, d2], bm25_docs=[d2, d3], k=60)
        ids = [d.metadata["chunk_id"] for d in fused]
        self.assertEqual(ids[0], "c2")
        self.assertEqual(len(ids), 3)


if __name__ == "__main__":
    unittest.main()
