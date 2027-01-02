"""Tests that a shut-down engine really lets go of its model runner.

``llm_engine.py`` is loaded by path with its package imports stubbed, so the
tests need neither CUDA nor the optional nano-vllm dependencies.
"""

import gc
import importlib.util
import sys
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_STUBBED_MODULES = (
    "nanovllm",
    "nanovllm.config",
    "nanovllm.sampling_params",
    "nanovllm.engine",
    "nanovllm.engine.sequence",
    "nanovllm.engine.scheduler",
    "nanovllm.engine.model_runner",
)


def _load_llm_engine():
    """Load the real ``llm_engine`` module with stubbed package imports."""

    path = Path(__file__).with_name("llm_engine.py")
    spec = importlib.util.spec_from_file_location("llm_engine_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: MagicMock() for name in _STUBBED_MODULES}):
        spec.loader.exec_module(module)
    return module


llm_engine = _load_llm_engine()


class _FakeRunner:
    """Stands in for the object that owns the weights and KV cache."""

    def __init__(self, *_args):
        self.calls = []

    def call(self, name):
        """Record a runner call."""

        self.calls.append(name)


def _build_engine():
    """Create a real ``LLMEngine`` around a fake runner."""

    with (
        patch.object(llm_engine, "Config", return_value=SimpleNamespace(tensor_parallel_size=1)),
        patch.object(llm_engine, "fields", return_value=[]),
        patch.object(llm_engine, "ModelRunner", _FakeRunner),
        patch.object(llm_engine, "Scheduler"),
    ):
        return llm_engine.LLMEngine("model", tokenizer=SimpleNamespace(eos_token_id=0))


class LLMEngineExitTests(unittest.TestCase):
    """``exit`` must undo the reference held by ``atexit``."""

    def test_exit_releases_engine_and_runner(self):
        """Nothing keeps the weights alive after ``exit``."""

        engine = _build_engine()
        runner = engine.model_runner
        engine_ref, runner_ref = weakref.ref(engine), weakref.ref(runner)
        engine.exit()
        self.assertEqual(["exit"], runner.calls)
        del engine, runner
        gc.collect()
        self.assertIsNone(runner_ref())
        self.assertIsNone(engine_ref())

    def test_exit_twice_is_safe(self):
        """A second call does not fail on the missing runner."""

        engine = _build_engine()
        engine.exit()
        engine.exit()


if __name__ == "__main__":
    unittest.main()
