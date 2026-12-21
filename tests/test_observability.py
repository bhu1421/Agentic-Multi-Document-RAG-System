import os
import unittest
import uuid
from unittest.mock import MagicMock, patch

from backend import observability


class TestObservability(unittest.TestCase):
    def test_is_tracing_enabled_requires_flag_and_key(self):
        with patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "true", "LANGCHAIN_API_KEY": "k"}, clear=False):
            self.assertTrue(observability.is_tracing_enabled())
        with patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "false", "LANGCHAIN_API_KEY": "k"}, clear=False):
            self.assertFalse(observability.is_tracing_enabled())
        with patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "true", "LANGCHAIN_API_KEY": ""}, clear=False):
            self.assertFalse(observability.is_tracing_enabled())

    def test_build_run_config_includes_run_id_tags_and_metadata(self):
        run_id = uuid.uuid4()
        cfg = observability.build_run_config(
            run_id=run_id,
            session_id="sess-1",
            mode="stream",
            enable_reranker=True,
        )
        self.assertEqual(cfg["run_id"], run_id)
        self.assertEqual(cfg["run_name"], "study_assistant")
        self.assertEqual(cfg["tags"], ["study-rag", "stream"])
        self.assertEqual(cfg["metadata"]["session_id"], "sess-1")
        self.assertTrue(cfg["metadata"]["enable_reranker"])

    def test_submit_feedback_skips_when_disabled(self):
        with patch.object(observability, "get_langsmith_client", return_value=None):
            self.assertFalse(observability.submit_feedback(str(uuid.uuid4()), score=1.0))

    def test_submit_feedback_calls_client_create_feedback(self):
        fake_client = MagicMock()
        run_id = str(uuid.uuid4())
        with patch.object(observability, "get_langsmith_client", return_value=fake_client):
            ok = observability.submit_feedback(run_id, score=0.0, key="user_rating", comment="missing citation")
        self.assertTrue(ok)
        fake_client.create_feedback.assert_called_once_with(
            run_id=run_id, key="user_rating", score=0.0, comment="missing citation"
        )


if __name__ == "__main__":
    unittest.main()
