import unittest
from unittest.mock import MagicMock, patch

from backend import cache


class TestCache(unittest.TestCase):
    def test_key_changes_with_user_corpus_and_history(self):
        base = cache.build_cache_key("u1", "Summarize this", corpus_version="v1", chat_history=[])
        diff_user = cache.build_cache_key("u2", "Summarize this", corpus_version="v1", chat_history=[])
        diff_corpus = cache.build_cache_key("u1", "Summarize this", corpus_version="v2", chat_history=[])
        diff_hist = cache.build_cache_key(
            "u1",
            "Summarize this",
            corpus_version="v1",
            chat_history=[{"role": "user", "content": "Previous question"}],
        )
        diff_model = cache.build_cache_key(
            "u1", "Summarize this", corpus_version="v1", chat_history=[], model_name="other-model"
        )
        self.assertNotEqual(base, diff_user)
        self.assertNotEqual(base, diff_corpus)
        self.assertNotEqual(base, diff_hist)
        self.assertNotEqual(base, diff_model)

    def test_key_normalises_whitespace_and_case(self):
        k1 = cache.build_cache_key("u1", "  What   is   RAG? ", corpus_version="v1")
        k2 = cache.build_cache_key("u1", "what is rag?", corpus_version="v1")
        self.assertEqual(k1, k2)

    def test_does_not_cache_web_search_answers(self):
        fake_client = MagicMock()
        state = {
            "user_id": "u1",
            "query": "gold price today",
            "source_type": "web",
            "answer": "Gold is $2650 today",
            "cache_hit": False,
            "guardrail_result": "pass",
            "timings": {},
        }
        with patch.object(cache, "get_redis_client", return_value=fake_client):
            cache.cache_store_node(state)
        fake_client.setex.assert_not_called()

    def test_route_after_cache(self):
        self.assertEqual(cache.route_after_cache({"cache_hit": True}), "__end__")
        self.assertEqual(cache.route_after_cache({"cache_hit": False}), "guardrail")


if __name__ == "__main__":
    unittest.main()
