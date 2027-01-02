"""Regression tests for asynchronous Gradio generation task submission."""

import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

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
        """Replace inference with a deterministic fake and lightweight params."""

        with mock.patch("acestep.inference.generate_music", side_effect=generate_music), mock.patch(
            "acestep.inference.GenerationParams", new=lambda **kwargs: SimpleNamespace(**kwargs)
        ), mock.patch(
            "acestep.inference.GenerationConfig", new=lambda **kwargs: SimpleNamespace(**kwargs)
        ):
            yield

    def _wait_for_terminal_status(self, task_id):
        """Poll the public query endpoint until a task reaches status 1 or 2."""

        deadline = time.monotonic() + 3
        while True:
            response = self.client.post("/query_result", json={"task_id_list": [task_id]})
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

        with self._inference(fake_generate_music):
            response = self.client.post("/release_task", json={"prompt": "soft piano"})
            self.assertEqual(200, response.status_code)
            task_id = response.json()["data"]["task_id"]
            self.assertEqual("queued", response.json()["data"]["status"])
            query_data = self._wait_for_terminal_status(task_id)

        self.assertEqual(2, query_data["status"])
        self.assertIn("boom", json.loads(query_data["result"])[0]["error"])


if __name__ == "__main__":
    unittest.main()
