"""Regression tests for asynchronous Gradio generation task lifecycle."""

import asyncio
import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from acestep.ui.gradio.api import api_routes
from acestep.ui.gradio.api.api_routes import set_api_key, setup_api_routes_to_app


class GradioReleaseTaskAsyncTests(unittest.TestCase):
    """Verify non-blocking submission, polling, and failure reporting."""

    def setUp(self):
        """Build an API app with deterministic handlers and no authentication."""

        self.app = FastAPI()
        dit_handler = SimpleNamespace(model=object(), last_init_params={})
        llm_handler = SimpleNamespace(llm_initialized=False)
        setup_api_routes_to_app(self.app, dit_handler, llm_handler)
        set_api_key(None)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        """Close the test client and reset authentication state."""

        self.client.__exit__(None, None, None)
        set_api_key(None)

    @contextmanager
    def _inference(self, generate_music):
        """Replace inference with fakes and yield the result-store mock."""

        with mock.patch("acestep.inference.generate_music", side_effect=generate_music), mock.patch(
            "acestep.inference.GenerationParams", new=lambda **kwargs: SimpleNamespace(**kwargs)
        ), mock.patch(
            "acestep.inference.GenerationConfig", new=lambda **kwargs: SimpleNamespace(**kwargs)
        ), mock.patch(
            "acestep.ui.gradio.api.api_routes.store_result"
        ) as store_result:
            yield store_result

    @contextmanager
    def _pending_limit(self, limit):
        """Isolate pending admission state and set a small cap."""

        with mock.patch.object(
            api_routes, "_PENDING_GENERATION_MAX_SIZE", limit
        ), mock.patch.object(
            api_routes, "_pending_generation_count", 0
        ), mock.patch.object(
            api_routes, "_pending_generation_task_ids", set()
        ):
            yield

    def _wait_for_terminal_status(self, task_id, headers=None):
        """Poll the public query endpoint until a task reaches status 1 or 2."""

        deadline = time.monotonic() + 3
        while True:
            response = self.client.post(
                "/query_result", json={"task_id_list": [task_id]}, headers=headers
            )
            self.assertEqual(200, response.status_code)
            data = response.json()["data"][0]
            if data["status"] != 0:
                return data
            if time.monotonic() >= deadline:
                self.fail("generation did not reach a terminal query status")
            time.sleep(0.01)

    def test_release_task_returns_and_other_post_stays_responsive(self):
        """A blocked generation must not block submission or another POST."""

        generation_started = threading.Event()
        release_generation = threading.Event()
        generation_finished = threading.Event()

        def fake_generate_music(**_kwargs):
            """Block until the test releases the generation worker."""

            generation_started.set()
            if not release_generation.wait(timeout=5):
                raise AssertionError("test did not release generation")
            generation_finished.set()
            return SimpleNamespace(success=True, audios=[], error=None, status_message="")

        with self._inference(fake_generate_music), ThreadPoolExecutor(max_workers=2) as request_pool:
            request_future = request_pool.submit(
                self.client.post, "/release_task", json={"prompt": "soft piano"}
            )
            try:
                self.assertTrue(generation_started.wait(timeout=2), "generation did not start")
                try:
                    response = request_future.result(timeout=1)
                except FutureTimeoutError:
                    self.fail("POST /release_task waited for generation to finish")

                self.assertEqual(200, response.status_code)
                task_id = response.json()["data"]["task_id"]
                self.assertEqual("queued", response.json()["data"]["status"])

                query_future = request_pool.submit(
                    self.client.post,
                    "/query_result",
                    json={"task_id_list": [task_id]},
                )
                try:
                    query_response = query_future.result(timeout=1)
                except FutureTimeoutError:
                    self.fail("POST /query_result was blocked by generation")
                self.assertEqual(200, query_response.status_code)
                self.assertEqual(0, query_response.json()["data"][0]["status"])
            finally:
                release_generation.set()

            self.assertTrue(generation_finished.wait(timeout=2))
            query_data = self._wait_for_terminal_status(task_id)
            self.assertEqual(1, query_data["status"])
            self.assertEqual([], json.loads(query_data["result"]))

    def test_failed_generation_is_reported_as_failed(self):
        """A worker exception must become query status 2 with an error payload."""

        def fake_generate_music(**_kwargs):
            """Simulate a generation failure without running inference."""

            raise RuntimeError("boom")

        with self._inference(fake_generate_music) as store_result:
            response = self.client.post("/release_task", json={"prompt": "soft piano"})
            self.assertEqual(200, response.status_code)
            task_id = response.json()["data"]["task_id"]
            self.assertEqual("queued", response.json()["data"]["status"])
            query_data = self._wait_for_terminal_status(task_id)

        self.assertEqual(2, query_data["status"])
        self.assertIn("boom", json.loads(query_data["result"])[0]["error"])
        store_result.assert_called_once_with(
            task_id, json.loads(query_data["result"]), status="failed"
        )

    def test_release_task_strips_ai_token_before_generation(self):
        """Authentication uses the token, but generation receives no token."""

        set_api_key("expected-test-token")
        with mock.patch.object(
            api_routes, "_release_task_impl", side_effect=ValueError("bad temperature")
        ) as release_impl, mock.patch.object(api_routes, "store_result"):
            response = self.client.post(
                "/release_task",
                json={
                    "prompt": "soft piano",
                    "lm_temperature": "bad",
                    "ai_token": "expected-test-token",
                },
            )
            self.assertEqual(200, response.status_code)
            task_id = response.json()["data"]["task_id"]
            query_data = self._wait_for_terminal_status(
                task_id, headers={"Authorization": "Bearer expected-test-token"}
            )

        self.assertEqual(2, query_data["status"])
        release_impl.assert_called_once()
        generation_body = release_impl.call_args[0][2]
        self.assertNotIn("ai_token", generation_body)

    def test_release_task_rejects_wrong_ai_token(self):
        """A bad body token still fails authentication before task creation."""

        set_api_key("expected-test-token")
        with mock.patch.object(api_routes, "_register_generation_task") as register:
            response = self.client.post(
                "/release_task",
                json={"prompt": "soft piano", "ai_token": "wrong-test-token"},
            )

        self.assertEqual(401, response.status_code)
        register.assert_not_called()

    def test_overlapping_submissions_serialize(self):
        """A second generation stays queued until the first worker finishes."""

        first_started = threading.Event()
        release_first = threading.Event()
        second_started = threading.Event()
        active = 0
        max_active = 0
        call_count = 0
        state_lock = threading.Lock()

        def fake_generate_music(**_kwargs):
            """Hold the first call and record overlapping worker execution."""

            nonlocal active, max_active, call_count
            with state_lock:
                call_count += 1
                call_number = call_count
                active += 1
                max_active = max(max_active, active)
            try:
                if call_number == 1:
                    first_started.set()
                    if not release_first.wait(timeout=5):
                        raise AssertionError("test did not release first generation")
                else:
                    second_started.set()
                return SimpleNamespace(success=True, audios=[], error=None, status_message="")
            finally:
                with state_lock:
                    active -= 1

        with self._inference(fake_generate_music):
            first_response = self.client.post("/release_task", json={"prompt": "first"})
            self.assertEqual(200, first_response.status_code)
            first_task_id = first_response.json()["data"]["task_id"]
            self.assertTrue(first_started.wait(timeout=2), "first generation did not start")
            second_response = self.client.post("/release_task", json={"prompt": "second"})
            self.assertEqual(200, second_response.status_code)
            second_task_id = second_response.json()["data"]["task_id"]
            try:
                self.assertFalse(second_started.wait(timeout=0.2), "second generation ran early")
                self.assertEqual(
                    "running", api_routes._get_generation_task(first_task_id)["status"]
                )
                self.assertEqual(
                    "queued", api_routes._get_generation_task(second_task_id)["status"]
                )
            finally:
                release_first.set()

            self.assertTrue(second_started.wait(timeout=2), "second generation did not start")
            first_query = self._wait_for_terminal_status(first_task_id)
            second_query = self._wait_for_terminal_status(second_task_id)

        self.assertEqual(1, max_active)
        self.assertEqual(1, first_query["status"])
        self.assertEqual(1, second_query["status"])

    def test_success_path_writes_result_cache(self):
        """A successful generation persists its result for restart fallback."""

        def fake_generate_music(**_kwargs):
            """Return a successful empty generation result."""

            return SimpleNamespace(success=True, audios=[], error=None, status_message="")

        with self._inference(fake_generate_music) as store_result:
            response = self.client.post("/release_task", json={"prompt": "soft piano"})
            self.assertEqual(200, response.status_code)
            task_id = response.json()["data"]["task_id"]
            query_data = self._wait_for_terminal_status(task_id)

        self.assertEqual(1, query_data["status"])
        store_result.assert_called_once_with(task_id, [])

    def test_cache_write_failure_marks_task_failed(self):
        """A persistence error must not leave a task running forever."""

        def fake_generate_music(**_kwargs):
            """Return a successful generation before the cache write fails."""

            return SimpleNamespace(success=True, audios=[], error=None, status_message="")

        with self._inference(fake_generate_music) as store_result:
            store_result.side_effect = RuntimeError("cache unavailable")
            response = self.client.post("/release_task", json={"prompt": "soft piano"})
            self.assertEqual(200, response.status_code)
            task_id = response.json()["data"]["task_id"]
            query_data = self._wait_for_terminal_status(task_id)

        self.assertEqual(2, query_data["status"])
        error = json.loads(query_data["result"])[0]
        self.assertIn("cache unavailable", error["error"])
        self.assertEqual(500, error["status_code"])
        self.assertEqual("failed", api_routes._get_generation_task(task_id)["status"])

    def test_failed_generation_cache_write_failure_keeps_task_failed(self):
        """A failure-cache error leaves the original failure visible."""

        def fake_generate_music(**_kwargs):
            """Raise a generation error before the cache write fails."""

            raise RuntimeError("boom")

        with self._inference(fake_generate_music) as store_result:
            store_result.side_effect = RuntimeError("cache unavailable")
            response = self.client.post("/release_task", json={"prompt": "soft piano"})
            self.assertEqual(200, response.status_code)
            task_id = response.json()["data"]["task_id"]
            query_data = self._wait_for_terminal_status(task_id)

        self.assertEqual(2, query_data["status"])
        error = json.loads(query_data["result"])[0]
        self.assertIn("boom", error["error"])
        self.assertEqual("failed", api_routes._get_generation_task(task_id)["status"])
        store_result.assert_called_once_with(
            task_id, json.loads(query_data["result"]), status="failed"
        )

    def test_generation_http_error_includes_status_code(self):
        """Async generation failures retain an HTTP exception status code."""

        def fake_generate_music(**_kwargs):
            """Raise a validation-style error from inside generation."""

            raise HTTPException(status_code=422, detail="invalid generation")

        with self._inference(fake_generate_music):
            response = self.client.post("/release_task", json={"prompt": "soft piano"})
            task_id = response.json()["data"]["task_id"]
            query_data = self._wait_for_terminal_status(task_id)

        self.assertEqual(2, query_data["status"])
        error = json.loads(query_data["result"])[0]
        self.assertEqual(422, error["status_code"])
        self.assertEqual("invalid generation", error["error"])

    def test_malformed_json_is_rejected_before_task_creation(self):
        """Malformed JSON is a synchronous 400 and creates no task."""

        with mock.patch.object(api_routes, "_register_generation_task") as register:
            response = self.client.post(
                "/release_task",
                content="{",
                headers={"content-type": "application/json"},
            )

        self.assertEqual(400, response.status_code)
        register.assert_not_called()

    def test_pending_cap_rejects_second_submission(self):
        """A full pending queue rejects overflow before registry insertion."""

        generation_started = threading.Event()
        release_generation = threading.Event()
        generation_finished = threading.Event()

        def fake_generate_music(**_kwargs):
            """Hold the first generation while overflow is submitted."""

            generation_started.set()
            try:
                if not release_generation.wait(timeout=5):
                    raise AssertionError("test did not release generation")
                return SimpleNamespace(success=True, audios=[], error=None, status_message="")
            finally:
                generation_finished.set()

        with self._inference(fake_generate_music), self._pending_limit(1):
            first_response = self.client.post("/release_task", json={"prompt": "first"})
            self.assertEqual(200, first_response.status_code)
            first_task_id = first_response.json()["data"]["task_id"]
            self.assertTrue(generation_started.wait(timeout=2), "generation did not start")
            second_task_id = None
            try:
                with mock.patch.object(
                    api_routes,
                    "_register_generation_task",
                    wraps=api_routes._register_generation_task,
                ) as register:
                    second_response = self.client.post("/release_task", json={"prompt": "second"})
                if second_response.status_code == 200:
                    second_task_id = second_response.json()["data"]["task_id"]
                self.assertEqual(429, second_response.status_code)
                self.assertEqual("Server busy: queue is full", second_response.json()["detail"])
                register.assert_not_called()
            finally:
                release_generation.set()
                self.assertTrue(generation_finished.wait(timeout=2))
                self._wait_for_terminal_status(first_task_id)
                if second_task_id is not None:
                    self._wait_for_terminal_status(second_task_id)

    def test_pending_slot_released_after_success(self):
        """A completed generation lets a later submission through."""

        def fake_generate_music(**_kwargs):
            """Return a successful generation immediately."""

            return SimpleNamespace(success=True, audios=[], error=None, status_message="")

        with self._inference(fake_generate_music), self._pending_limit(1):
            first_response = self.client.post("/release_task", json={"prompt": "first"})
            self.assertEqual(200, first_response.status_code)
            first_task_id = first_response.json()["data"]["task_id"]
            self.assertEqual(1, self._wait_for_terminal_status(first_task_id)["status"])
            self.assertEqual(0, api_routes._pending_generation_count)
            self.assertEqual(set(), api_routes._pending_generation_task_ids)

            second_response = self.client.post("/release_task", json={"prompt": "second"})
            self.assertEqual(200, second_response.status_code)
            second_task_id = second_response.json()["data"]["task_id"]
            self.assertEqual(1, self._wait_for_terminal_status(second_task_id)["status"])

    def test_pending_slot_released_after_failure(self):
        """A failed generation lets a later submission through."""

        def fake_generate_music(**_kwargs):
            """Raise a generation error immediately."""

            raise RuntimeError("boom")

        with self._inference(fake_generate_music), self._pending_limit(1):
            first_response = self.client.post("/release_task", json={"prompt": "first"})
            self.assertEqual(200, first_response.status_code)
            first_task_id = first_response.json()["data"]["task_id"]
            self.assertEqual(2, self._wait_for_terminal_status(first_task_id)["status"])
            self.assertEqual(0, api_routes._pending_generation_count)
            self.assertEqual(set(), api_routes._pending_generation_task_ids)

            second_response = self.client.post("/release_task", json={"prompt": "second"})
            self.assertEqual(200, second_response.status_code)
            second_task_id = second_response.json()["data"]["task_id"]
            self.assertEqual(2, self._wait_for_terminal_status(second_task_id)["status"])

    def test_cancelled_generation_releases_pending_slot(self):
        """Cancelling a running generation releases its slot while its worker finishes."""

        generation_started = threading.Event()
        release_generation = threading.Event()
        generation_finished = threading.Event()

        def fake_generate_music(**_kwargs):
            """Hold a generation until the test cancels its async task."""

            generation_started.set()
            try:
                if not release_generation.wait(timeout=5):
                    raise AssertionError("test did not release generation")
                return SimpleNamespace(success=True, audios=[], error=None, status_message="")
            finally:
                generation_finished.set()

        with self._inference(fake_generate_music), self._pending_limit(1):
            first_response = self.client.post("/release_task", json={"prompt": "first"})
            self.assertEqual(200, first_response.status_code)
            first_task_id = first_response.json()["data"]["task_id"]
            self.assertTrue(generation_started.wait(timeout=2), "generation did not start")
            generation_task = next(iter(api_routes._generation_task_handles))
            cancelled = threading.Event()
            generation_task.add_done_callback(lambda _task: cancelled.set())
            second_task_id = None
            try:
                generation_task.get_loop().call_soon_threadsafe(generation_task.cancel)
                self.assertTrue(cancelled.wait(timeout=2), "generation task was not cancelled")
                self.assertEqual(2, self._wait_for_terminal_status(first_task_id)["status"])

                # The worker may still be finishing; cancellation must free admission now.
                self.assertFalse(
                    generation_finished.is_set(), "worker finished before cancellation"
                )
                second_response = self.client.post("/release_task", json={"prompt": "second"})
                self.assertEqual(200, second_response.status_code)
                second_task_id = second_response.json()["data"]["task_id"]
            finally:
                release_generation.set()
                self.assertTrue(generation_finished.wait(timeout=2))

            self._wait_for_terminal_status(first_task_id)
            if second_task_id is not None:
                self._wait_for_terminal_status(second_task_id)

    def test_cancellation_releases_slot_after_persistence(self):
        """Admission remains reserved until cancellation persistence completes."""

        async def run_test():
            pending_counts = []
            callback_done = asyncio.Event()

            def mark_cancelled(task_id):
                pending_counts.append(api_routes._pending_generation_count)

            def on_done(task):
                api_routes._on_generation_task_done(task, "cancelled-task")
                callback_done.set()

            with mock.patch.dict(
                api_routes._task_registry, {}, clear=True
            ), self._pending_limit(1):
                api_routes._acquire_generation_slot("cancelled-task")
                api_routes._register_generation_task("cancelled-task")
                with mock.patch.object(
                    api_routes, "_run_serialized", side_effect=asyncio.CancelledError
                ), mock.patch.object(
                    api_routes,
                    "_mark_generation_task_cancelled",
                    side_effect=mark_cancelled,
                ):
                    task = asyncio.create_task(
                        api_routes._run_generation_task(
                            "cancelled-task", None, None, {}
                        )
                    )
                    task.add_done_callback(on_done)
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    await asyncio.wait_for(callback_done.wait(), timeout=1)
                self.assertEqual([1], pending_counts)
                self.assertEqual(0, api_routes._pending_generation_count)

        asyncio.run(run_test())

    def test_nonpositive_pending_limit_preserves_queue_semantics(self):
        """Non-positive limits retain asyncio.Queue's unlimited behavior."""

        for limit in (0, -1):
            with self.subTest(limit=limit), self._pending_limit(limit):
                api_routes._acquire_generation_slot("first")
                api_routes._acquire_generation_slot("second")
                self.assertEqual(2, api_routes._pending_generation_count)
                api_routes._release_generation_slot("first")
                api_routes._release_generation_slot("second")
                self.assertEqual(0, api_routes._pending_generation_count)

    def test_late_worker_update_does_not_reopen_cancelled_task(self):
        """A late worker update cannot change a cancelled task back to running."""

        error = [{"status": 2, "error": "Generation task cancelled", "status_code": 500}]
        with mock.patch.dict(api_routes._task_registry, {}, clear=True):
            api_routes._register_generation_task("cancelled-task")
            api_routes._update_generation_task("cancelled-task", "failed", error)
            with mock.patch.object(api_routes, "_release_task_impl", return_value=[]):
                api_routes._run_generation_in_worker("cancelled-task", None, None, {})
            self.assertEqual(
                "failed", api_routes._get_generation_task("cancelled-task")["status"]
            )

    def test_cancelled_task_remains_queryable_after_eviction(self):
        """Cancellation persists an error for the cache fallback after eviction."""

        cached = {}

        def store_result(task_id, result, status=None):
            """Record a result in the fake cache."""

            cached[task_id] = {"status": status or "succeeded", "result": result}

        def get_result(task_id):
            """Read from the fake cache."""

            return cached.get(task_id)

        error = [{"status": 2, "error": "Generation task cancelled", "status_code": 500}]
        with mock.patch.dict(api_routes._task_registry, {}, clear=True), mock.patch.object(
            api_routes, "_TASK_REGISTRY_MAX_SIZE", 1
        ), mock.patch.object(
            api_routes, "store_result", side_effect=store_result
        ) as persist, mock.patch.object(
            api_routes, "get_result", side_effect=get_result
        ):
            api_routes._register_generation_task("cancelled-task")
            api_routes._mark_generation_task_cancelled("cancelled-task")
            api_routes._register_generation_task("newer-task")
            self.assertIsNone(api_routes._get_generation_task("cancelled-task"))

            response = self.client.post(
                "/query_result", json={"task_id_list": ["cancelled-task"]}
            )

        self.assertEqual(200, response.status_code)
        result = response.json()["data"][0]
        self.assertEqual(2, result["status"])
        self.assertEqual("Generation task cancelled", json.loads(result["result"])[0]["error"])
        persist.assert_called_once_with("cancelled-task", error, status="failed")

    def test_late_worker_update_does_not_recreate_evicted_task(self):
        """A late worker update cannot resurrect an evicted task."""

        with mock.patch.dict(api_routes._task_registry, {}, clear=True), mock.patch.object(
            api_routes, "_release_task_impl", return_value=[]
        ):
            api_routes._run_generation_in_worker("evicted-task", None, None, {})
            self.assertIsNone(api_routes._get_generation_task("evicted-task"))

    def test_done_callback_releases_slot_when_cancellation_update_fails(self):
        """Cancellation bookkeeping errors cannot leak an admission slot."""

        with self._pending_limit(1):
            api_routes._acquire_generation_slot("cancelled-task")
            task = mock.Mock()
            task.cancelled.return_value = True
            with mock.patch.object(
                api_routes,
                "_mark_generation_task_cancelled",
                side_effect=RuntimeError("registry unavailable"),
            ):
                with self.assertRaisesRegex(RuntimeError, "registry unavailable"):
                    api_routes._on_generation_task_done(task, "cancelled-task")
            self.assertEqual(0, api_routes._pending_generation_count)
            self.assertEqual(set(), api_routes._pending_generation_task_ids)

    def test_task_registry_evicts_oldest_when_capped(self):
        """The registry size cap evicts the oldest queued record first."""

        with mock.patch.dict(api_routes._task_registry, {}, clear=True), mock.patch.object(
            api_routes, "_TASK_REGISTRY_MAX_SIZE", 2
        ):
            for task_id in ("first", "second", "third"):
                api_routes._register_generation_task(task_id)
            self.assertEqual(2, len(api_routes._task_registry))
            self.assertNotIn("first", api_routes._task_registry)

    def test_evicted_failed_task_uses_cached_error(self):
        """A failed task remains queryable after registry eviction."""

        task_id = "failed-task"
        error = [{"status": 2, "error": "boom", "status_code": 500}]
        cached = {"status": "failed", "result": error}
        with mock.patch.dict(api_routes._task_registry, {}, clear=True), mock.patch.object(
            api_routes, "_TASK_REGISTRY_MAX_SIZE", 1
        ), mock.patch.object(api_routes, "get_result", return_value=cached):
            api_routes._register_generation_task(task_id)
            api_routes._update_generation_task(task_id, "failed", error)
            api_routes._register_generation_task("newer-task")
            self.assertIsNone(api_routes._get_generation_task(task_id))

            response = self.client.post("/query_result", json={"task_id_list": [task_id]})

        self.assertEqual(200, response.status_code)
        result = response.json()["data"][0]
        self.assertEqual(2, result["status"])
        self.assertEqual("boom", json.loads(result["result"])[0]["error"])


    def test_late_terminal_update_does_not_recreate_evicted_task(self):
        """A late terminal update cannot resurrect an evicted task."""

        error = [{"status": 2, "error": "failed", "status_code": 500}]
        cached = {"status": "failed", "result": error}
        with mock.patch.dict(api_routes._task_registry, {}, clear=True), mock.patch.object(
            api_routes, "_TASK_REGISTRY_MAX_SIZE", 1
        ), mock.patch.object(api_routes, "get_result", return_value=cached):
            api_routes._register_generation_task("old-task")
            api_routes._update_generation_task("old-task", "failed", error)
            api_routes._register_generation_task("new-task")
            self.assertIsNone(api_routes._get_generation_task("old-task"))

            with mock.patch.object(api_routes, "_TASK_REGISTRY_MAX_SIZE", 10):
                api_routes._update_generation_task("old-task", "succeeded", [])
            self.assertIsNone(api_routes._get_generation_task("old-task"))

    def test_terminal_update_does_not_overwrite_failed_task(self):
        """A late success cannot reopen a task that already failed."""

        error = [{"status": 2, "error": "failed", "status_code": 500}]
        with mock.patch.dict(api_routes._task_registry, {}, clear=True):
            api_routes._register_generation_task("terminal-task")
            api_routes._update_generation_task("terminal-task", "failed", error)
            api_routes._update_generation_task("terminal-task", "succeeded", [])
            self.assertEqual(
                "failed", api_routes._get_generation_task("terminal-task")["status"]
            )

    def test_uncached_failed_task_is_not_evicted(self):
        """At the cap, retained failures cause backpressure instead of loss."""

        error = [{"status": 2, "error": "cancelled", "status_code": 500}]
        with mock.patch.dict(api_routes._task_registry, {}, clear=True), mock.patch.object(
            api_routes, "_TASK_REGISTRY_MAX_SIZE", 1
        ), mock.patch.object(
            api_routes, "store_result", side_effect=RuntimeError("cache unavailable")
        ), mock.patch.object(api_routes, "get_result", return_value=None):
            api_routes._register_generation_task("failed-task")
            api_routes._mark_generation_task_cancelled("failed-task")
            with self.assertRaises(HTTPException) as raised:
                api_routes._register_generation_task("new-task")
            self.assertEqual(429, raised.exception.status_code)
            self.assertEqual(1, len(api_routes._task_registry))

            response = self.client.post(
                "/query_result", json={"task_id_list": ["failed-task"]}
            )

        self.assertEqual(200, response.status_code)
        result = response.json()["data"][0]
        self.assertEqual(2, result["status"])
        self.assertEqual(
            "Generation task cancelled", json.loads(result["result"])[0]["error"]
        )

    def test_shutdown_generation_executor_cancels_queued_futures(self):
        """Shutdown cancels queued work without waiting for active work."""

        executor = ThreadPoolExecutor(max_workers=1)
        started = threading.Event()
        release = threading.Event()

        def block_worker():
            started.set()
            if not release.wait(timeout=5):
                raise AssertionError("test did not release worker")

        running = executor.submit(block_worker)
        self.assertTrue(started.wait(timeout=2), "worker did not start")
        queued = executor.submit(lambda: None)
        try:
            with mock.patch.object(api_routes, "_generation_executor", executor):
                api_routes.shutdown_generation_executor()
            self.assertTrue(queued.cancelled())
            self.assertFalse(running.cancelled())
        finally:
            release.set()
            running.result(timeout=2)
            executor.shutdown(wait=True)

    def test_uncached_failures_trigger_backpressure_at_registry_cap(self):
        """Persistent cache failures preserve errors and reject new admissions."""

        def fake_generate_music(**_kwargs):
            """Fail generation while the result cache is unavailable."""

            raise RuntimeError("boom")

        with self._inference(fake_generate_music) as store_result, mock.patch.dict(
            api_routes._task_registry, {}, clear=True
        ), mock.patch.object(
            api_routes, "_TASK_REGISTRY_MAX_SIZE", 2
        ), mock.patch.object(
            api_routes, "get_result", return_value=None
        ), self._pending_limit(10):
            store_result.side_effect = RuntimeError("cache unavailable")
            task_ids = []
            for _ in range(2):
                response = self.client.post("/release_task", json={"prompt": "first"})
                self.assertEqual(200, response.status_code)
                task_id = response.json()["data"]["task_id"]
                task_ids.append(task_id)
                self.assertEqual(2, self._wait_for_terminal_status(task_id)["status"])

            third_response = self.client.post("/release_task", json={"prompt": "third"})
            if third_response.status_code == 200:
                third_task_id = third_response.json()["data"]["task_id"]
                self._wait_for_terminal_status(third_task_id)

            self.assertEqual(429, third_response.status_code)
            self.assertEqual("Server busy: queue is full", third_response.json()["detail"])
            self.assertLessEqual(len(api_routes._task_registry), 2)
            query_response = self.client.post(
                "/query_result", json={"task_id_list": [task_ids[0]]}
            )
            self.assertEqual(2, query_response.json()["data"][0]["status"])


if __name__ == "__main__":
    unittest.main()
