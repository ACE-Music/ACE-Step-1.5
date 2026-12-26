"""Regression test for AudioExportDegradedError handling in generate_music.

When save_audio fails to export the requested format but produces a WAV fallback,
generate_music should return the fallback path and saved-format metadata, and the
Gradio JSON sidecar should record the saved format.
"""

from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from acestep.audio_utils import AudioExportDegradedError
from acestep.inference import GenerationConfig, GenerationParams, generate_music
from acestep.ui.gradio.events.results import generation_progress


class MockDitHandler:
    """Stub DiT handler that returns a successful generation result."""

    def __init__(self) -> None:
        """Initialize DiT handler state."""
        self.lora_loaded = False
        self.use_lora = False
        self.lora_scale = 1.0

    def prepare_seeds(self, batch_size: int, seed: str, use_random_seed: bool) -> tuple[list[int], None]:
        """Return a fixed seed list."""
        return [1234] * batch_size, None

    def generate_music(self, **kwargs: Any) -> dict[str, Any]:
        """Return a stub success result with a dummy audio tensor."""
        return {
            "success": True,
            "status_message": "stub ok",
            "audios": [{"tensor": torch.zeros(2, 4800), "sample_rate": 48000}],
            "extra_outputs": {},
        }


class FakeAudioSaver:
    """Controllable audio saver for testing exception handling."""

    def __init__(self, default_format: str = "flac") -> None:
        """Initialize fake saver."""
        self.default_format = default_format

    def save_audio(self, *args: Any, **kwargs: Any) -> str:
        """Controlled by the test via patching or state."""
        # This method is replaced by MagicMock in the tests
        return "saved.flac"


class ExportDegradedTests(unittest.TestCase):
    """Tests that degraded export falls back to WAV path."""

    def setUp(self) -> None:
        """Prepare common test objects."""
        self.dit = MockDitHandler()
        self.llm = MagicMock()
        self.llm.llm_initialized = True
        self.params = GenerationParams(
            task_type="complete",
            src_audio="source.wav",
            caption="warm analog drums",
            lyrics="[Instrumental]",
            seed=42,
        )
        self.config = GenerationConfig(
            batch_size=1,
            seeds=None,
            use_random_seed=False,
            audio_format="mp3",
        )
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        """Clean up temp directory."""
        self.temp_dir.cleanup()

    def test_degraded_export_returns_wav_fallback_path(self) -> None:
        """Test that AudioExportDegradedError results in the fallback WAV path."""
        fallback_path = f"{self.temp_dir.name}/fallback.wav"
        with open(fallback_path, "w") as f:
            f.write("dummy")

        with patch("acestep.inference.AudioSaver", return_value=FakeAudioSaver()):
            with patch.object(FakeAudioSaver, "save_audio") as mock_save:
                mock_save.side_effect = AudioExportDegradedError("ffmpeg missing", fallback_path, "mp3")
                result = generate_music(self.dit, self.llm, self.params, self.config, save_dir=self.temp_dir.name)
                self.assertTrue(result.success)
                self.assertEqual(result.audios[0]["path"], fallback_path)
                self.assertEqual(result.audios[0]["params"]["audio_format"], "wav")

    def test_generic_save_failure_keeps_empty_path(self) -> None:
        """Test that general RuntimeError results in an empty path."""
        with patch("acestep.inference.AudioSaver", return_value=FakeAudioSaver()):
            with patch.object(FakeAudioSaver, "save_audio") as mock_save:
                mock_save.side_effect = RuntimeError("boom")
                result = generate_music(self.dit, self.llm, self.params, self.config, save_dir=self.temp_dir.name)
                self.assertTrue(result.success)
                self.assertEqual(result.audios[0]["path"], "")
                self.assertEqual(result.audios[0]["params"]["audio_format"], "mp3")

    def test_successful_save_returns_saver_path(self) -> None:
        """Test that successful save returns the path provided by the saver."""
        expected_path = "saved.mp3"
        with patch("acestep.inference.AudioSaver", return_value=FakeAudioSaver()):
            with patch.object(FakeAudioSaver, "save_audio") as mock_save:
                mock_save.return_value = expected_path
                result = generate_music(self.dit, self.llm, self.params, self.config, save_dir=self.temp_dir.name)
                self.assertEqual(result.audios[0]["path"], expected_path)
                self.assertEqual(result.audios[0]["params"]["audio_format"], "mp3")


class GradioExportDegradedTests(unittest.TestCase):
    """Tests saved-format metadata in Gradio sidecars."""

    def _generation_kwargs(self) -> dict[str, Any]:
        """Return shared arguments for the Gradio generator."""
        generate = generation_progress.generate_with_progress
        kwargs = {
            name: False if name.startswith(("auto_", "think", "use_", "allow_", "is_")) else 0
            for name, param in inspect.signature(generate).parameters.items()
            if param.default is inspect.Parameter.empty
        }
        kwargs.update(
            dit_handler=MagicMock(), llm_handler=MagicMock(), captions="warm analog drums",
            lyrics="[Instrumental]", key_scale="", time_signature="", vocal_language="unknown",
            inference_steps=8, guidance_scale=1.0, random_seed_checkbox=False, seed="42",
            audio_duration=5, batch_size_input=1, task_type="text2music", audio_format="mp3",
            mp3_bitrate="128k", mp3_sample_rate=48000, custom_timesteps="",
            text2music_audio_code_string="", repainting_start=0.0, repainting_end=-1,
            progress=lambda *a, **k: None,
        )
        return kwargs

    def test_degraded_export_sidecar_records_wav(self) -> None:
        """A degraded MP3 export records WAV in the JSON sidecar."""
        generate = generation_progress.generate_with_progress
        result = SimpleNamespace(
            success=True, status_message="ok", extra_outputs={},
            audios=[{"key": "k1", "tensor": torch.zeros(2, 4800), "sample_rate": 48000,
                     "params": {"audio_format": "mp3"}}],
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            fallback_path = str(Path(temp_dir) / "fallback.wav")
            with patch.object(generation_progress, "generate_music", return_value=result), \
                 patch.object(generation_progress, "save_audio", side_effect=AudioExportDegradedError(
                     "ffmpeg missing", fallback_path, "mp3")), \
                 patch.object(generation_progress, "DEFAULT_RESULTS_DIR", temp_dir):
                list(generate(**self._generation_kwargs()))
            sidecars = list(Path(temp_dir).rglob("fallback.json"))
            self.assertEqual(len(sidecars), 1)
            with sidecars[0].open(encoding="utf-8") as f:
                self.assertEqual(json.load(f)["audio_format"], "wav")

    def test_fallback_name_collision_keeps_separate_sidecars(self) -> None:
        """Fallback WAV collisions preserve both samples' metadata."""
        generate = generation_progress.generate_with_progress
        clock = MagicMock()
        clock.time.return_value = 1000.0
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = []
            with patch.object(generation_progress, "DEFAULT_RESULTS_DIR", temp_dir), \
                 patch.object(generation_progress, "time_module", clock), \
                 patch("acestep.audio_utils.subprocess.run", side_effect=FileNotFoundError):
                for seed in (1, 2):
                    result = SimpleNamespace(
                        success=True, status_message="ok", extra_outputs={},
                        audios=[{"key": "k1", "tensor": torch.zeros(2, 4800),
                                 "sample_rate": 48000, "params": {"seed": seed}}],
                    )
                    with patch.object(generation_progress, "generate_music", return_value=result):
                        paths.append(list(generate(**self._generation_kwargs()))[-1][8])
            self.assertNotEqual(paths[0][0], paths[1][0])
            for seed, (audio_path, json_path) in zip((1, 2), paths):
                self.assertEqual(Path(audio_path).stem, Path(json_path).stem)
                with open(json_path, encoding="utf-8") as f:
                    self.assertEqual(json.load(f)["seed"], seed)


if __name__ == "__main__":
    unittest.main()
