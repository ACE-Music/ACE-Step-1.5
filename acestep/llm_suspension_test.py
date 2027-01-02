"""Unit tests for suspending and resuming the 5Hz LM."""

import unittest
from unittest.mock import MagicMock, patch

from acestep.llm_inference import LLMHandler
from acestep.llm_suspension import (
    LM_SUSPENDED_STATUS,
    LmSuspensionError,
    can_reuse_tokenizer,
    release_vllm_engine,
    resume_lm,
    suspend_lm,
)

_CONFIG = {"checkpoint_dir": "/ckpt", "lm_model_path": "lm-4B", "backend": "vllm"}


def _loaded_handler(backend: str = "vllm") -> LLMHandler:
    """Return a real handler that looks as if it had loaded an LM."""

    handler = LLMHandler()
    handler.llm = MagicMock()
    handler.llm_tokenizer = MagicMock()
    handler.constrained_processor = MagicMock()
    handler.llm_initialized = True
    handler.llm_backend = backend
    handler._last_initialize_config = dict(_CONFIG)
    handler._lm_tokenizer_path = "/ckpt/lm-4B"
    handler._vllm_memory_ratio = 0.731
    handler._clear_accelerator_cache = MagicMock()
    return handler


class SuspendLmTests(unittest.TestCase):
    """Suspending frees the model and keeps the CPU-side parts."""

    def test_suspend_exits_engine_and_keeps_tokenizer(self):
        """The engine is shut down; tokenizer and processor stay loaded."""

        handler = _loaded_handler()
        engine, tokenizer = handler.llm, handler.llm_tokenizer

        suspend_lm(handler)

        engine.exit.assert_called_once_with()
        handler._clear_accelerator_cache.assert_called_once_with()
        self.assertIsNone(handler.llm)
        self.assertFalse(handler.llm_initialized)
        self.assertIs(tokenizer, handler.llm_tokenizer)
        self.assertTrue(can_reuse_tokenizer(handler, "/ckpt/lm-4B"))
        self.assertFalse(can_reuse_tokenizer(handler, "/ckpt/lm-0.6B"))

    def test_suspend_twice_is_a_no_op(self):
        """A repeated call keeps the original settings."""

        handler = _loaded_handler()
        suspend_lm(handler)
        first = handler._suspended_lm
        suspend_lm(handler)
        self.assertIs(first, handler._suspended_lm)

    def test_suspend_without_lm_raises(self):
        """Nothing loaded means nothing to lend."""

        with self.assertRaises(LmSuspensionError):
            suspend_lm(LLMHandler())

    def test_initialize_is_refused_while_suspended(self):
        """No other code path may reload the LM into the borrowed memory."""

        handler = _loaded_handler()
        suspend_lm(handler)
        self.assertEqual((LM_SUSPENDED_STATUS, False), handler.initialize("/ckpt", "lm-4B"))

    def test_unload_also_exits_the_engine(self):
        """A plain unload must release the engine too."""

        handler = _loaded_handler()
        engine = handler.llm
        handler.unload()
        engine.exit.assert_called_once_with()
        self.assertIsNone(handler.llm_tokenizer)

    def test_release_tolerates_missing_or_failing_exit(self):
        """Engines without ``exit`` and failing exits are not fatal."""

        release_vllm_engine(None)
        release_vllm_engine(object())
        release_vllm_engine(MagicMock(exit=MagicMock(side_effect=RuntimeError("boom"))))


class ResumeLmTests(unittest.TestCase):
    """Resuming restores the same LM or leaves it suspended."""

    def _resume_with(self, handler, backend, ok=True):
        """Resume with a fake ``initialize`` ending on ``backend``."""

        seen = {}

        def fake_initialize(**kwargs):
            seen.update(kwargs, ratio=handler._resume_memory_ratio)
            handler.llm_initialized = ok
            handler.llm_backend = backend if ok else None
            return ("loaded" if ok else "❌ failed"), ok

        with patch.object(handler, "initialize", side_effect=fake_initialize):
            return resume_lm(handler), seen

    def test_resume_reuses_config_and_memory_ratio(self):
        """The LM comes back with its first settings and KV cache budget."""

        handler = _loaded_handler()
        suspend_lm(handler)
        (_, ok), seen = self._resume_with(handler, "vllm")
        self.assertTrue(ok)
        self.assertEqual({**_CONFIG, "ratio": 0.731}, seen)
        self.assertIsNone(handler._suspended_lm)
        self.assertIsNone(handler._resume_memory_ratio)

    def test_failed_resume_stays_suspended(self):
        """A failed load can be retried."""

        handler = _loaded_handler()
        suspend_lm(handler)
        (_, ok), _ = self._resume_with(handler, "vllm", ok=False)
        self.assertFalse(ok)
        self.assertIsNotNone(handler._suspended_lm)
        (_, ok), _ = self._resume_with(handler, "vllm")
        self.assertTrue(ok)

    def test_backend_fallback_counts_as_failure(self):
        """A silent PyTorch fallback is rejected and released."""

        handler = _loaded_handler()
        suspend_lm(handler)
        (status, ok), _ = self._resume_with(handler, "pt")
        self.assertFalse(ok)
        self.assertIn("expected vllm", status)
        self.assertFalse(handler.llm_initialized)
        self.assertIsNotNone(handler._suspended_lm)

    def test_resume_without_suspend_is_a_no_op(self):
        """Callers may resume unconditionally, for example at startup."""

        handler = _loaded_handler()
        self.assertTrue(resume_lm(handler)[1])
        self.assertTrue(handler.llm_initialized)


if __name__ == "__main__":
    unittest.main()
