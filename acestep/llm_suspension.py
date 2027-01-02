"""Suspend the 5Hz LM so another model can borrow its GPU memory, then resume it.

Suspending frees the LM weights and KV cache but keeps the tokenizer and the
constrained-decoding processor, which live in CPU memory and make up a large
part of the LM load time. The DiT, VAE and text encoder are not touched. While
suspended, ``LLMHandler.initialize`` refuses to run, so no request can reload
the LM into memory that now belongs to the other model.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Optional

from loguru import logger

LM_SUSPENDED_STATUS = "❌ 5Hz LM is suspended while another model uses the GPU"


class LmSuspensionError(RuntimeError):
    """Raised when the LM cannot be suspended in its current state."""


@dataclass(frozen=True)
class SuspendedLm:
    """What is needed to bring a suspended LM back exactly as it was.

    Attributes:
        config: Keyword arguments of the original ``initialize`` call.
        backend: Backend the LM was running on.
        memory_ratio: nano-vllm memory ratio of the original load, or ``None``
            for other backends. Reusing it keeps the KV cache the same size.
    """

    config: dict[str, Any]
    backend: str
    memory_ratio: Optional[float]


def release_vllm_engine(engine: Any) -> None:
    """Shut down a nano-vllm engine so its GPU memory can be reclaimed.

    Args:
        engine: The engine, or ``None``. Objects without ``exit`` are ignored.
    """

    exit_engine = getattr(engine, "exit", None)
    if not callable(exit_engine):
        return
    try:
        exit_engine()
    except Exception as exc:  # noqa: BLE001 - the references are dropped anyway
        logger.warning(f"[LM suspend] nano-vllm engine exit failed: {exc}")


def can_reuse_tokenizer(handler: Any, model_path: str) -> bool:
    """Return whether the loaded tokenizer and processor belong to ``model_path``."""

    return (
        handler.llm_tokenizer is not None
        and handler.constrained_processor is not None
        and handler._lm_tokenizer_path == model_path
    )


def suspend_lm(handler: Any) -> None:
    """Free the LM's accelerator memory, waiting for a running LM call first.

    Args:
        handler: The ``LLMHandler``. Already suspended is a no-op.

    Raises:
        LmSuspensionError: If no suspendable LM is loaded.
    """

    with handler._lm_generation_lock:
        if handler._suspended_lm is not None:
            return
        if not handler.llm_initialized or handler.llm_backend not in ("vllm", "pt"):
            raise LmSuspensionError(
                f"No suspendable LM is loaded (backend={handler.llm_backend})"
            )
        handler._suspended_lm = SuspendedLm(
            config=dict(handler._last_initialize_config),
            backend=handler.llm_backend,
            memory_ratio=handler._vllm_memory_ratio if handler.llm_backend == "vllm" else None,
        )
        _release_model(handler)
    logger.info("[LM suspend] 5Hz LM suspended")


def resume_lm(handler: Any) -> tuple[str, bool]:
    """Reload a suspended LM with its original settings.

    A load that ends up on another backend counts as a failure: falling back to
    PyTorch would silently slow down every later song. After any failure the LM
    stays suspended, so the call can be repeated.

    Args:
        handler: The ``LLMHandler``. Not suspended is a successful no-op.

    Returns:
        ``(status_message, success)``.
    """

    with handler._lm_generation_lock:
        suspended = handler._suspended_lm
        if suspended is None:
            return "5Hz LM is not suspended", True
        handler._suspended_lm = None
        handler._resume_memory_ratio = suspended.memory_ratio
        try:
            status, ok = handler.initialize(**suspended.config)
        finally:
            handler._resume_memory_ratio = None
        if ok and handler.llm_backend == suspended.backend:
            logger.info("[LM suspend] 5Hz LM resumed")
            return status, True
        if ok:
            status = f"❌ LM resumed on {handler.llm_backend}, expected {suspended.backend}"
        _release_model(handler)
        handler._suspended_lm = suspended
        logger.error(f"[LM suspend] 5Hz LM resume failed: {status}")
        return status, False


def _release_model(handler: Any) -> None:
    """Drop every model reference on ``handler`` and return its memory."""

    if handler.llm_backend == "vllm":
        release_vllm_engine(handler.llm)
        handler._cleanup_torch_distributed_state()
    handler.llm = None
    handler._hf_model_for_scoring = None
    handler.llm_initialized = False
    handler.llm_backend = None
    gc.collect()
    handler._clear_accelerator_cache()
