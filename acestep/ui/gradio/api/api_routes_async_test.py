"""Regression tests for asynchronous Gradio generation task lifecycle."""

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


if __name__ == "__main__":
    unittest.main()
