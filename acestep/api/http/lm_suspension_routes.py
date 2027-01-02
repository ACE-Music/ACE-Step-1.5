"""HTTP routes that lend the 5Hz LM's GPU memory to another model."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict

from fastapi import Depends, FastAPI, HTTPException

from acestep.llm_suspension import LmSuspensionError, resume_lm, suspend_lm


def _require_idle(store: Any) -> None:
    """Raise ``LmSuspensionError`` if jobs are queued or running."""

    stats = store.get_stats()
    active = stats["queued"] + stats["running"]
    if active:
        raise LmSuspensionError(f"{active} generation job(s) still active")


def _suspend(state: Any, store: Any) -> None:
    """Suspend the LM unless a job still needs it.

    Every job takes ``_llm_init_lock`` before it uses the LM. Counting jobs while
    holding that lock means a job is either seen here, or finds the LM suspended.

    Raises:
        LmSuspensionError: If jobs are queued or running, or no LM is loaded.
    """

    with state._llm_init_lock:
        _require_idle(store)
        suspend_lm(state.llm_handler)
        state._llm_initialized = False
        state._llm_init_error = None


def _resume(state: Any) -> tuple[str, bool]:
    """Resume the LM and clear errors left by requests made while suspended."""

    with state._llm_init_lock:
        status, ok = resume_lm(state.llm_handler)
        if ok:
            state._llm_initialized = bool(state.llm_handler.llm_initialized)
            state._llm_init_error = None
        return status, ok


def register_lm_suspension_routes(
    app: FastAPI,
    verify_api_key: Callable[..., Any],
    wrap_response: Callable[..., Dict[str, Any]],
    store: Any,
) -> None:
    """Register ``POST /v1/lm/suspend`` and ``POST /v1/lm/resume``.

    Args:
        app: The API application.
        verify_api_key: Auth dependency.
        wrap_response: Response envelope builder.
        store: Job store, checked for active jobs before suspending.
    """

    @app.post("/v1/lm/suspend")
    async def suspend_route(_: None = Depends(verify_api_key)):
        """Free the LM's GPU memory. 409 while generation jobs are active."""

        loop = asyncio.get_running_loop()
        try:
            # Songs occupy the executor: refuse here rather than queue behind them.
            _require_idle(store)
            await loop.run_in_executor(app.state.executor, _suspend, app.state, store)
        except LmSuspensionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return wrap_response({"llm_suspended": True})

    @app.post("/v1/lm/resume")
    async def resume_route(_: None = Depends(verify_api_key)):
        """Reload the LM. 503 when it did not come back; the call can be retried."""

        loop = asyncio.get_running_loop()
        status, ok = await loop.run_in_executor(app.state.executor, _resume, app.state)
        if not ok:
            raise HTTPException(status_code=503, detail=status)
        return wrap_response({"llm_suspended": False, "message": status})
