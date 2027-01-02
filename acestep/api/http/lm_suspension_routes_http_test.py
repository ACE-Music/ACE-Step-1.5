"""HTTP tests for the LM suspend/resume routes."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from acestep.api.http.lm_suspension_routes import register_lm_suspension_routes
from acestep.llm_suspension import LmSuspensionError

_ROUTES = "acestep.api.http.lm_suspension_routes"


async def _verify_api_key(authorization: str | None = Header(None)) -> None:
    """Accept one fixed key."""

    if authorization != "Bearer key":
        raise HTTPException(status_code=401)


class LmSuspensionRoutesHttpTests(unittest.TestCase):
    """Suspend/resume behavior as seen by the worker."""

    def setUp(self):
        """Build an app with a fake handler and job store."""

        self.stats = {"queued": 0, "running": 0}
        app = FastAPI()
        self.state = app.state
        self.state.executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.state.executor.shutdown)
        self.state._llm_init_lock = Lock()
        self.state._llm_initialized = True
        self.state._llm_init_error = None
        self.state.llm_handler = SimpleNamespace(llm_initialized=True)
        register_lm_suspension_routes(
            app=app,
            verify_api_key=_verify_api_key,
            wrap_response=lambda data, code=200, error=None: {"data": data, "code": code},
            store=SimpleNamespace(get_stats=lambda: dict(self.stats)),
        )
        self.client = TestClient(app, headers={"Authorization": "Bearer key"})

    def test_suspend_marks_llm_uninitialized(self):
        """Later jobs must not be handed a released LM."""

        with patch(f"{_ROUTES}.suspend_lm") as suspend:
            response = self.client.post("/v1/lm/suspend")
        self.assertEqual(200, response.status_code)
        suspend.assert_called_once_with(self.state.llm_handler)
        self.assertFalse(self.state._llm_initialized)

    def test_suspend_refused_while_jobs_are_active(self):
        """A queued or running job keeps the LM loaded."""

        for status in ("queued", "running"):
            with self.subTest(status=status), patch(f"{_ROUTES}.suspend_lm") as suspend:
                self.stats.update(queued=0, running=0)
                self.stats[status] = 1
                self.assertEqual(409, self.client.post("/v1/lm/suspend").status_code)
                suspend.assert_not_called()
                self.assertTrue(self.state._llm_initialized)

    def test_suspend_is_refused_without_waiting_for_busy_executor(self):
        """Running songs fill the executor; the refusal must not queue behind them."""

        song_done = Event()
        song = self.state.executor.submit(song_done.wait, 5)
        self.stats["running"] = 1
        try:
            self.assertEqual(409, self.client.post("/v1/lm/suspend").status_code)
            self.assertFalse(song.done())
        finally:
            song_done.set()

    def test_suspend_without_lm_is_a_conflict(self):
        """Handler refusals surface as 409."""

        with patch(f"{_ROUTES}.suspend_lm", side_effect=LmSuspensionError("no LM")):
            self.assertEqual(409, self.client.post("/v1/lm/suspend").status_code)

    def test_resume_clears_errors_left_while_suspended(self):
        """A request that hit the suspended LM must not break later jobs."""

        self.state._llm_initialized = False
        self.state._llm_init_error = "suspended"
        with patch(f"{_ROUTES}.resume_lm", return_value=("ok", True)):
            response = self.client.post("/v1/lm/resume")
        self.assertEqual(200, response.status_code)
        self.assertTrue(self.state._llm_initialized)
        self.assertIsNone(self.state._llm_init_error)

    def test_failed_resume_is_503(self):
        """The caller can tell that the LM is not back."""

        self.state._llm_initialized = False
        with patch(f"{_ROUTES}.resume_lm", return_value=("❌ failed", False)):
            self.assertEqual(503, self.client.post("/v1/lm/resume").status_code)
        self.assertFalse(self.state._llm_initialized)

    def test_requires_api_key(self):
        """Both routes sit behind the API key."""

        for path in ("/v1/lm/suspend", "/v1/lm/resume"):
            response = self.client.post(path, headers={"Authorization": "nope"})
            self.assertEqual(401, response.status_code)


if __name__ == "__main__":
    unittest.main()
