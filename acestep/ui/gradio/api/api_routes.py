"""
Gradio API Routes Module
Add API endpoints compatible with api_server.py and CustomAceStep to Gradio application
"""
import asyncio
import atexit
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Lock
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from loguru import logger

# Global results directory inside project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_RESULTS_DIR = os.path.join(PROJECT_ROOT, "gradio_outputs").replace("\\", "/")
os.makedirs(DEFAULT_RESULTS_DIR, exist_ok=True)

# API Key storage (set via setup_api_routes)
_api_key: Optional[str] = None
_api_key_lock = Lock()


def set_api_key(key: Optional[str]):
    """Set the API key for authentication."""
    global _api_key
    with _api_key_lock:
        _api_key = key


def _get_api_key() -> Optional[str]:
    """Read the current API key under lock."""
    with _api_key_lock:
        return _api_key


def _wrap_response(data: Any, code: int = 200, error: Optional[str] = None) -> Dict[str, Any]:
    """Wrap response data in standard format compatible with CustomAceStep."""
    return {
        "data": data,
        "code": code,
        "error": error,
        "timestamp": int(time.time() * 1000),
        "extra": None,
    }


def verify_token_from_request(body: dict, authorization: Optional[str] = None) -> Optional[str]:
    """
    Verify API key from request body (ai_token) or Authorization header.
    Returns the token if valid, None if no auth required.
    """
    key = _get_api_key()
    if key is None:
        return None  # No auth required

    # Try ai_token from body first
    ai_token = body.get("ai_token") if body else None
    if ai_token:
        if ai_token == key:
            return ai_token
        raise HTTPException(status_code=401, detail="Invalid ai_token")

    # Fallback to Authorization header
    if authorization:
        if authorization.startswith("Bearer "):
            token = authorization[7:]
        else:
            token = authorization
        if token == key:
            return token
        raise HTTPException(status_code=401, detail="Invalid API key")

    # No token provided but auth is required
    raise HTTPException(status_code=401, detail="Missing ai_token or Authorization header")


async def verify_api_key(authorization: Optional[str] = Header(None)):
    """Verify API key from Authorization header (legacy, for non-body endpoints)."""
    key = _get_api_key()
    if key is None:
        return  # No auth required

    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")

    # Support "Bearer <key>" format
    if authorization.startswith("Bearer "):
        token = authorization[7:]
    else:
        token = authorization

    if token != key:
        raise HTTPException(status_code=401, detail="Invalid API key")


# Use diskcache to store results
try:
    import diskcache
    _cache_dir = os.path.join(os.path.dirname(__file__), ".cache", "api_results")
    os.makedirs(_cache_dir, exist_ok=True)
    _result_cache = diskcache.Cache(_cache_dir)
    DISKCACHE_AVAILABLE = True
except ImportError:
    _result_cache = {}
    DISKCACHE_AVAILABLE = False

RESULT_EXPIRE_SECONDS = 7 * 24 * 60 * 60  # 7 days expiration
RESULT_KEY_PREFIX = "ace_step_v1.5_"
_result_cache_lock = Lock()  # guards the plain-dict fallback when diskcache is unavailable


def _close_result_cache():
    """Close the diskcache backend so pending writes are flushed on shutdown."""
    if DISKCACHE_AVAILABLE and hasattr(_result_cache, "close"):
        _result_cache.close()


atexit.register(_close_result_cache)

# =============================================================================
# Example Data for Random Sample
# =============================================================================

def _get_project_root() -> str:
    """Get project root directory.

    Returns:
        Absolute path to the repository root, five directories up from
        this file (acestep/ui/gradio/api/api_routes.py).
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_dir))))


def _load_all_examples(sample_mode: str = "simple_mode") -> List[Dict[str, Any]]:
    """Load all example JSON files from examples directory"""
    project_root = _get_project_root()
    if sample_mode == "simple_mode":
        examples_dir = os.path.join(project_root, "examples", "simple_mode")
    else:
        examples_dir = os.path.join(project_root, "examples", "text2music")

    if not os.path.isdir(examples_dir):
        return []

    all_examples = []
    for filename in os.listdir(examples_dir):
        if filename.endswith(".json"):
            filepath = os.path.join(examples_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        all_examples.extend(data)
                    elif isinstance(data, dict):
                        all_examples.append(data)
            except Exception:
                pass
    return all_examples


# Pre-load example data
SIMPLE_EXAMPLE_DATA = _load_all_examples("simple_mode")
CUSTOM_EXAMPLE_DATA = _load_all_examples("custom_mode")


def store_result(task_id: str, result: dict, status: str = "succeeded"):
    """Store generation result keyed by *task_id*."""
    data = {
        "result": result,
        "created_at": time.time(),
        "status": status,
    }
    key = f"{RESULT_KEY_PREFIX}{task_id}"
    if DISKCACHE_AVAILABLE:
        _result_cache.set(key, data, expire=RESULT_EXPIRE_SECONDS)
    else:
        with _result_cache_lock:
            _result_cache[key] = data


def get_result(task_id: str) -> Optional[dict]:
    """Retrieve a stored generation result by *task_id*."""
    key = f"{RESULT_KEY_PREFIX}{task_id}"
    if DISKCACHE_AVAILABLE:
        return _result_cache.get(key)
    with _result_cache_lock:
        return _result_cache.get(key)


_task_registry: Dict[str, Dict[str, Any]] = {}
_task_registry_lock = Lock()
_generation_task_handles = set()
_TASK_QUERY_STATUSES = {
    "queued": 0,
    "running": 0,
    "succeeded": 1,
    "failed": 2,
}
_TASK_REGISTRY_MAX_SIZE = 1000
# Reuse the standalone API queue limit without adding Gradio config plumbing.
# Positive values bound queued + running work; non-positive values keep the
# standalone queue's existing unlimited behavior.
_PENDING_GENERATION_MAX_SIZE = int(os.getenv("ACESTEP_QUEUE_MAXSIZE", "200"))
_pending_generation_count = 0
_pending_generation_task_ids: set[str] = set()
# Generation and formatting share mutable handler state, so use one worker.
_generation_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ace-step-generation")


def _cached_failed_task(task_id: str) -> bool:
    """Return whether a failed task can be restored from the result cache."""

    try:
        data = get_result(task_id)
    except Exception:
        logger.exception("Could not read cached Gradio generation task {}", task_id)
        return False
    return bool(data and data.get("status") == "failed")


def _prune_task_registry_locked(reserve_slot: bool = False) -> None:
    """Evict queryable terminal tasks without losing uncached failures.

    When ``reserve_slot`` is true, also make room for one new task at the cap.
    """

    while len(_task_registry) > _TASK_REGISTRY_MAX_SIZE or (
        reserve_slot and len(_task_registry) >= _TASK_REGISTRY_MAX_SIZE
    ):
        terminal_task_ids = []
        uncached_failed_task_ids = []
        for task_id, task in _task_registry.items():
            status = task["status"]
            if status == "failed" and not _cached_failed_task(task_id):
                uncached_failed_task_ids.append(task_id)
            elif status in {"succeeded", "failed"}:
                terminal_task_ids.append(task_id)

        if terminal_task_ids:
            del _task_registry[terminal_task_ids[0]]
            continue
        if uncached_failed_task_ids:
            # The cache write already failed; retain the registry error for polling.
            return
        task_id = next(iter(_task_registry))
        del _task_registry[task_id]


def _ensure_generation_registry_capacity_locked() -> None:
    """Make room for a task or reject when retained errors cannot be evicted."""

    if len(_task_registry) < _TASK_REGISTRY_MAX_SIZE:
        return
    _prune_task_registry_locked(reserve_slot=True)
    if len(_task_registry) >= _TASK_REGISTRY_MAX_SIZE:
        raise HTTPException(status_code=429, detail="Server busy: queue is full")


def _register_generation_task(task_id: str) -> None:
    """Register a queued task before scheduling its worker."""

    now = time.time()
    with _task_registry_lock:
        if task_id not in _task_registry:
            _ensure_generation_registry_capacity_locked()
        _task_registry[task_id] = {
            "id": task_id,
            "status": "queued",
            "result": [],
            "created_at": now,
            "updated_at": now,
        }
        _prune_task_registry_locked()


def _acquire_generation_slot(task_id: str) -> None:
    """Reserve a pending generation slot or reject a full queue."""

    global _pending_generation_count
    with _task_registry_lock:
        if (
            _PENDING_GENERATION_MAX_SIZE > 0
            and _pending_generation_count >= _PENDING_GENERATION_MAX_SIZE
        ):
            raise HTTPException(status_code=429, detail="Server busy: queue is full")
        _ensure_generation_registry_capacity_locked()
        _pending_generation_count += 1
        _pending_generation_task_ids.add(task_id)


def _release_generation_slot(task_id: str) -> None:
    """Release a reserved slot once, including cancellation callbacks."""

    global _pending_generation_count
    with _task_registry_lock:
        if task_id not in _pending_generation_task_ids:
            return
        _pending_generation_task_ids.remove(task_id)
        _pending_generation_count -= 1


def _update_generation_task(
    task_id: str,
    status: str,
    result: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Update a task's status and optional result under the registry lock."""

    with _task_registry_lock:
        record = _task_registry.get(task_id)
        # Late workers must not recreate evicted tasks or reopen terminal tasks.
        if record is None or record["status"] in {"succeeded", "failed"}:
            return
        record["status"] = status
        record["updated_at"] = time.time()
        if result is not None:
            record["result"] = result
        _prune_task_registry_locked()


def _get_generation_task(task_id: str) -> Optional[Dict[str, Any]]:
    """Return a snapshot of a task without exposing mutable registry state."""

    with _task_registry_lock:
        record = _task_registry.get(str(task_id))
        return dict(record) if record is not None else None


router = APIRouter()


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return _wrap_response({
        "status": "ok",
        "service": "ACE-Step Gradio API",
        "version": "1.0",
    })


@router.get("/v1/models")
async def list_models(request: Request, _: None = Depends(verify_api_key)):
    """List available DiT models"""
    dit_handler = request.app.state.dit_handler

    models = []
    if dit_handler and dit_handler.model is not None:
        # Get current loaded model name
        _params = getattr(dit_handler, 'last_init_params', None) or {}
        config_path = _params.get('config_path', '')
        model_name = os.path.basename(config_path.rstrip("/\\")) if config_path else "unknown"
        models.append({
            "name": model_name,
            "is_default": True,
        })

    return _wrap_response({
        "models": models,
        "default_model": models[0]["name"] if models else None,
    })


@router.get("/v1/audio")
async def get_audio(path: str, _: None = Depends(verify_api_key)):
    """Download audio file"""
    # Security: Validate path is within allowed directory to prevent path traversal
    resolved_path = os.path.realpath(path)
    allowed_dir = os.path.realpath(DEFAULT_RESULTS_DIR)
    if not resolved_path.startswith(allowed_dir + os.sep) and resolved_path != allowed_dir:
        raise HTTPException(status_code=403, detail="Access denied: path outside allowed directory")
    if not os.path.exists(resolved_path):
        raise HTTPException(status_code=404, detail="Audio file not found")

    ext = os.path.splitext(resolved_path)[1].lower()
    media_types = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
    }
    media_type = media_types.get(ext, "audio/mpeg")

    return FileResponse(resolved_path, media_type=media_type)


@router.post("/create_random_sample")
async def create_random_sample(request: Request, authorization: Optional[str] = Header(None)):
    """Get random sample parameters from pre-loaded example data"""
    content_type = (request.headers.get("content-type") or "").lower()

    if "json" in content_type:
        body = await request.json()
    else:
        form = await request.form()
        body = {k: v for k, v in form.items()}

    verify_token_from_request(body, authorization)
    sample_type = body.get("sample_type", "simple_mode") or "simple_mode"

    if sample_type == "simple_mode":
        example_data = SIMPLE_EXAMPLE_DATA
    else:
        example_data = CUSTOM_EXAMPLE_DATA

    if not example_data:
        return _wrap_response(None, code=500, error="No example data available")

    random_example = random.choice(example_data)
    return _wrap_response(random_example)


@router.post("/query_result")
async def query_result(request: Request, authorization: Optional[str] = Header(None)):
    """Batch query task results"""
    content_type = (request.headers.get("content-type") or "").lower()

    if "json" in content_type:
        body = await request.json()
    else:
        form = await request.form()
        body = {k: v for k, v in form.items()}

    verify_token_from_request(body, authorization)
    task_ids = body.get("task_id_list", [])

    if isinstance(task_ids, str):
        try:
            task_ids = json.loads(task_ids)
        except Exception:
            task_ids = []

    results = []
    for task_id in task_ids:
        task = _get_generation_task(task_id)
        if task is not None:
            status = _TASK_QUERY_STATUSES[task["status"]]
            result = task.get("result", []) if status else []
            results.append({
                "task_id": task_id,
                "status": status,
                "result": json.dumps(result, ensure_ascii=False),
            })
            continue

        # Keep supporting results written by older API workers.
        data = get_result(task_id)
        if data and data.get("status") in {"succeeded", "failed"}:
            status = _TASK_QUERY_STATUSES[data["status"]]
            results.append({
                "task_id": task_id,
                "status": status,
                "result": json.dumps(data["result"], ensure_ascii=False)
            })
        else:
            results.append({
                "task_id": task_id,
                "status": 0,
                "result": "[]"
            })

    return _wrap_response(results)


@router.post("/format_input")
async def format_input(request: Request, authorization: Optional[str] = Header(None)):
    """Format and enhance lyrics/caption via LLM"""
    llm_handler = request.app.state.llm_handler

    if not llm_handler or not llm_handler.llm_initialized:
        return _wrap_response(None, code=500, error="LLM not initialized")

    content_type = (request.headers.get("content-type") or "").lower()
    if "json" in content_type:
        body = await request.json()
    else:
        form = await request.form()
        body = {k: v for k, v in form.items()}

    verify_token_from_request(body, authorization)

    caption = body.get("prompt", "") or ""
    lyrics = body.get("lyrics", "") or ""
    temperature = float(body.get("temperature", 0.85))

    from acestep.inference import format_sample

    try:
        result = await _run_serialized(
            format_sample,
            llm_handler=llm_handler,
            caption=caption,
            lyrics=lyrics,
            temperature=temperature,
            use_constrained_decoding=True,
        )

        if not result.success:
            return _wrap_response(None, code=500, error=result.status_message)

        return _wrap_response({
            "caption": result.caption or caption,
            "lyrics": result.lyrics or lyrics,
            "bpm": result.bpm,
            "key_scale": result.keyscale,
            "time_signature": result.timesignature,
            "duration": result.duration,
            "vocal_language": result.language or "unknown",
        })
    except Exception as e:
        return _wrap_response(None, code=500, error=str(e))


async def _run_serialized(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Run a callable on the single worker shared by generation and formatting."""

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _generation_executor, partial(func, *args, **kwargs)
    )


def shutdown_generation_executor() -> None:
    """Cancel queued work without waiting for the active generation."""

    _generation_executor.shutdown(wait=False, cancel_futures=True)


def _generation_error(exc: Exception) -> List[Dict[str, Any]]:
    """Build a structured task error, including HTTP status information."""

    error = getattr(exc, "detail", str(exc))
    try:
        json.dumps(error)
    except (TypeError, ValueError):
        error = str(error)
    return [{
        "status": 2,
        "error": error,
        "status_code": getattr(exc, "status_code", 500),
    }]


def _run_generation_in_worker(
    task_id: str,
    dit_handler: Any,
    llm_handler: Any,
    body: dict,
) -> List[Dict[str, Any]]:
    """Mark a task running only when its serialized worker starts."""

    _update_generation_task(task_id, "running")
    return _release_task_impl(dit_handler, llm_handler, body)


def _normalize_param_obj(body: dict) -> None:
    """Validate and normalize the optional param_obj before task creation."""

    param_obj = body.get("param_obj", {})
    if param_obj is None:
        param_obj = {}
    elif isinstance(param_obj, str):
        try:
            param_obj = json.loads(param_obj)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Malformed param_obj JSON") from exc
    if not isinstance(param_obj, dict):
        raise HTTPException(status_code=400, detail="param_obj must be an object")
    body["param_obj"] = param_obj


def _mark_generation_task_cancelled(task_id: str) -> None:
    """Mark a cancelled generation as a terminal failed task."""

    error = [{"status": 2, "error": "Generation task cancelled", "status_code": 500}]
    try:
        store_result(task_id, error, status="failed")
    except Exception:
        logger.exception("Could not persist cancelled Gradio generation task {}", task_id)
    _update_generation_task(task_id, "failed", error)


async def _run_generation_task(
    task_id: str,
    dit_handler: Any,
    llm_handler: Any,
    body: dict,
) -> None:
    """Run generation serially and publish its terminal task state."""

    try:
        result = await _run_serialized(
            _run_generation_in_worker, task_id, dit_handler, llm_handler, body
        )
    except Exception as exc:
        logger.exception("Gradio generation task {} failed", task_id)
        error = _generation_error(exc)
        try:
            store_result(task_id, error, status="failed")
        except Exception:
            logger.exception("Could not persist failed Gradio generation task {}", task_id)
        _update_generation_task(task_id, "failed", error)
    else:
        try:
            store_result(task_id, result)
        except Exception as exc:
            logger.exception("Could not persist Gradio generation task {}", task_id)
            _update_generation_task(task_id, "failed", _generation_error(exc))
        else:
            _update_generation_task(task_id, "succeeded", result)


def _on_generation_task_done(task: asyncio.Task, task_id: str) -> None:
    """Persist cancellation before releasing the task's admission slot."""

    _generation_task_handles.discard(task)
    try:
        if task.cancelled():
            _mark_generation_task_cancelled(task_id)
    finally:
        _release_generation_slot(task_id)


@router.post("/release_task")
async def release_task(request: Request, authorization: Optional[str] = Header(None)):
    """Queue music generation and return its task ID immediately."""
    dit_handler = request.app.state.dit_handler
    llm_handler = request.app.state.llm_handler

    if not dit_handler or dit_handler.model is None:
        raise HTTPException(status_code=500, detail="DiT model not initialized")

    content_type = (request.headers.get("content-type") or "").lower()
    try:
        if "json" in content_type:
            body = await request.json()
        else:
            form = await request.form()
            body = {k: v for k, v in form.items()}
    except HTTPException:
        raise
    except Exception as exc:
        detail = "Malformed JSON payload" if "json" in content_type else "Malformed form payload"
        raise HTTPException(status_code=400, detail=detail) from exc

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON payload must be an object")
    verify_token_from_request(body, authorization)
    body.pop("ai_token", None)
    _normalize_param_obj(body)
    task_id = str(uuid4())
    _acquire_generation_slot(task_id)
    try:
        _register_generation_task(task_id)
    except Exception:
        _release_generation_slot(task_id)
        raise
    try:
        generation_task = asyncio.create_task(
            _run_generation_task(task_id, dit_handler, llm_handler, body)
        )
    except Exception as exc:
        try:
            _update_generation_task(task_id, "failed", _generation_error(exc))
        finally:
            _release_generation_slot(task_id)
        raise
    # The event loop only holds weak references to tasks.
    _generation_task_handles.add(generation_task)
    generation_task.add_done_callback(partial(_on_generation_task_done, task_id=task_id))
    return _wrap_response({"task_id": task_id, "status": "queued"})


def _release_task_impl(
    dit_handler: Any,
    llm_handler: Any,
    body: dict,
) -> List[Dict[str, Any]]:
    """Run generation in a worker thread and return its result payload."""

    from acestep.inference import generate_music, GenerationParams, GenerationConfig, create_sample, format_sample

    _normalize_param_obj(body)
    param_obj = body["param_obj"]

    # Helper to get param with aliases
    def get_param(key, *aliases, default=None):
        for k in [key] + list(aliases):
            if k in body and body[k] is not None:
                return body[k]
            if k in param_obj and param_obj[k] is not None:
                return param_obj[k]
        return default

    def to_bool(val, default=False):
        if val is None:
            return default
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.lower() in ("true", "1", "yes")
        return bool(val)

    try:
        # Get sample_mode and sample_query parameters
        sample_mode = to_bool(get_param("sample_mode", "sampleMode"), False)
        sample_query = get_param("sample_query", "sampleQuery", "description", "desc", default="") or ""
        use_format = to_bool(get_param("use_format", "useFormat"), False)
        has_sample_query = bool(sample_query and sample_query.strip())

        # Get base parameters
        caption = get_param("prompt", "caption", default="") or ""
        lyrics = get_param("lyrics", default="") or ""
        vocal_language = get_param("vocal_language", "language", default="en") or "en"
        lm_temperature = float(get_param("lm_temperature", "temperature", default=0.85) or 0.85)

        # Process sample_mode: use LLM to auto-generate caption/lyrics/metas
        if sample_mode or has_sample_query:
            if not llm_handler or not llm_handler.llm_initialized:
                raise HTTPException(status_code=500, detail="sample_mode requires LLM to be initialized")

            query = sample_query if has_sample_query else "NO USER INPUT"
            sample_result = create_sample(
                llm_handler=llm_handler,
                query=query,
                vocal_language=vocal_language if vocal_language not in ("en", "unknown", "") else None,
                temperature=lm_temperature,
            )

            if not sample_result.success:
                raise HTTPException(status_code=500, detail=sample_result.error or sample_result.status_message)

            # Use generated values
            caption = sample_result.caption or caption
            lyrics = sample_result.lyrics or lyrics
            # Override metas from sample result if available
            sample_bpm = sample_result.bpm
            sample_duration = sample_result.duration
            sample_keyscale = sample_result.keyscale
            sample_timesignature = sample_result.timesignature
            sample_language = sample_result.language or vocal_language
        else:
            sample_bpm = None
            sample_duration = None
            sample_keyscale = None
            sample_timesignature = None
            sample_language = vocal_language

        # Process use_format: enhance caption/lyrics via LLM
        if use_format and not sample_mode and not has_sample_query:
            if llm_handler and llm_handler.llm_initialized:
                format_result = format_sample(
                    llm_handler=llm_handler,
                    caption=caption,
                    lyrics=lyrics,
                    temperature=lm_temperature,
                )
                if format_result.success:
                    caption = format_result.caption or caption
                    lyrics = format_result.lyrics or lyrics
                    if format_result.bpm:
                        sample_bpm = format_result.bpm
                    if format_result.duration:
                        sample_duration = format_result.duration
                    if format_result.keyscale:
                        sample_keyscale = format_result.keyscale
                    if format_result.timesignature:
                        sample_timesignature = format_result.timesignature
                    if format_result.language:
                        sample_language = format_result.language

        # Build generation params with alias support
        params = GenerationParams(
            task_type=get_param("task_type", default="text2music"),
            caption=caption,
            lyrics=lyrics,
            bpm=sample_bpm or get_param("bpm"),
            keyscale=sample_keyscale or get_param("key_scale", "keyscale", "key", default=""),
            timesignature=sample_timesignature or get_param("time_signature", "timesignature", default=""),
            duration=sample_duration or get_param("audio_duration", "duration", default=-1),
            vocal_language=sample_language,
            inference_steps=get_param("inference_steps", default=8),
            guidance_scale=float(get_param("guidance_scale", default=7.0) or 7.0),
            seed=int(get_param("seed", default=-1) or -1),
            thinking=to_bool(get_param("thinking"), False),
            lm_temperature=lm_temperature,
            lm_cfg_scale=float(get_param("lm_cfg_scale", default=2.0) or 2.0),
            lm_negative_prompt=get_param("lm_negative_prompt", default="NO USER INPUT") or "NO USER INPUT",
            repaint_latent_crossfade_frames=int(
                get_param("repaint_latent_crossfade_frames", default=10) or 10,
            ),
            repaint_wav_crossfade_sec=float(
                get_param("repaint_wav_crossfade_sec", default=0.0) or 0.0,
            ),
            repaint_mode=get_param("repaint_mode", default="balanced") or "balanced",
            repaint_strength=float(
                get_param("repaint_strength", default=0.5) or 0.5,
            ),
        )

        # Resolve seed(s) into List[int] for GenerationConfig.seeds
        use_random_seed = get_param("use_random_seed", default=True)
        resolved_seeds = None
        if not use_random_seed:
            raw_seed = get_param("seed", default=-1)
            if isinstance(raw_seed, str) and raw_seed.strip():
                resolved_seeds = []
                for s in raw_seed.split(","):
                    s = s.strip()
                    if s and s != "-1":
                        try:
                            resolved_seeds.append(int(float(s)))
                        except (ValueError, TypeError):
                            pass
                if not resolved_seeds:
                    resolved_seeds = None
            elif isinstance(raw_seed, (int, float)) and int(raw_seed) >= 0:
                resolved_seeds = [int(raw_seed)]

        config = GenerationConfig(
            batch_size=get_param("batch_size", default=2),
            use_random_seed=use_random_seed,
            seeds=resolved_seeds,
            audio_format=get_param("audio_format", default="flac"),
            mp3_bitrate=get_param("mp3_bitrate", default="128k"),
            mp3_sample_rate=get_param("mp3_sample_rate", default=48000),
        )

        # Get output directory
        save_dir = os.path.join(DEFAULT_RESULTS_DIR, f"api_{int(time.time())}").replace("\\", "/")
        os.makedirs(save_dir, exist_ok=True)

        # Call generation function
        result = generate_music(
            dit_handler=dit_handler,
            llm_handler=llm_handler if llm_handler and llm_handler.llm_initialized else None,
            params=params,
            config=config,
            save_dir=save_dir,
        )

        if not result.success:
            raise HTTPException(status_code=500, detail=result.error or result.status_message)

        # Build result data with download URLs and per-audio metadata.
        # Each audio in result.audios carries a "params" dict from GenerationParams
        # which includes the actual seed used, caption, bpm, keyscale, etc.
        from urllib.parse import urlencode
        result_data = []
        for audio in result.audios:
            audio_path = audio.get("path", "")
            if not audio_path:
                continue
            audio_params = audio.get("params", {})

            # Prefer CoT-derived metadata (model's actual decision) over input hints
            item = {
                "file": audio_path,
                "url": f"/v1/audio?{urlencode({'path': audio_path})}",
                "status": 1,
                "create_time": int(time.time()),
                # Per-audio generation metadata
                "seed": audio_params.get("seed"),
                "caption": audio_params.get("cot_caption") or audio_params.get("caption", ""),
                "lyrics": audio_params.get("cot_lyrics") or audio_params.get("lyrics", ""),
                "bpm": (audio_params.get("cot_bpm") if audio_params.get("cot_bpm") and audio_params.get("cot_bpm") > 0 else None) or (audio_params.get("bpm") if audio_params.get("bpm") and audio_params.get("bpm") > 0 else None),
                "duration": (audio_params.get("cot_duration") if audio_params.get("cot_duration") and audio_params.get("cot_duration") > 0 else None) or (audio_params.get("duration") if audio_params.get("duration") and audio_params.get("duration") > 0 else None),
                "keyscale": audio_params.get("cot_keyscale") or audio_params.get("keyscale", ""),
                "timesignature": audio_params.get("cot_timesignature") or audio_params.get("timesignature", ""),
                "vocal_language": audio_params.get("cot_vocal_language") or audio_params.get("vocal_language", ""),
            }
            result_data.append(item)

        return result_data

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Origins that are expected to call the API:
#  - "null"                    → local files opened via file:// protocol
#  - http://localhost:*        → local dev servers / Gradio UI
#  - http://127.0.0.1:*        → same, numeric form
_CORS_KWARGS = dict(
    allow_origins=["null", "http://localhost", "http://127.0.0.1"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


def _add_cors_middleware(app):
    """Add CORS middleware so browser-based local frontends can call the API."""
    app.add_middleware(CORSMiddleware, **_CORS_KWARGS)


def _add_cors_middleware_post_launch(app):
    """Wrap an already-started app's middleware stack with CORS.

    ``add_middleware`` raises after Starlette has started, so we patch the
    compiled middleware stack directly instead.
    """
    from starlette.middleware.cors import CORSMiddleware as _CORSImpl

    if app.middleware_stack is not None:
        app.middleware_stack = _CORSImpl(app=app.middleware_stack, **_CORS_KWARGS)
    else:
        # App hasn't built its stack yet – safe to use the normal path
        _add_cors_middleware(app)


def setup_api_routes_to_app(app, dit_handler, llm_handler, api_key: Optional[str] = None):
    """
    Mount API routes to a FastAPI application (for use with gr.mount_gradio_app)

    Args:
        app: FastAPI application instance
        dit_handler: DiT handler
        llm_handler: LLM handler
        api_key: Optional API key for authentication
    """
    set_api_key(api_key)
    _add_cors_middleware(app)
    app.state.dit_handler = dit_handler
    app.state.llm_handler = llm_handler
    app.include_router(router)


def setup_api_routes(demo, dit_handler, llm_handler, api_key: Optional[str] = None):
    """
    Mount API routes to Gradio application

    Args:
        demo: Gradio Blocks instance
        dit_handler: DiT handler
        llm_handler: LLM handler
        api_key: Optional API key for authentication
    """
    set_api_key(api_key)
    app = demo.app
    _add_cors_middleware_post_launch(app)
    app.state.dit_handler = dit_handler
    app.state.llm_handler = llm_handler
    app.include_router(router)
