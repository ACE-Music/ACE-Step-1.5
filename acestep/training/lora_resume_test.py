"""Tests that resuming LoRA training restores the saved adapter weights."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from peft import get_peft_model_state_dict
from torch import nn

from acestep.training.configs import LoRAConfig, TrainingConfig
from acestep.training.lora_checkpoint import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from acestep.training.lora_injection import inject_lora_into_dit
from acestep.training.trainer import LoRATrainer
from acestep.training_v2.trainer_helpers import resume_checkpoint, save_checkpoint


class _Decoder(nn.Module):
    """Minimal decoder with one LoRA target layer."""

    def __init__(self) -> None:
        """Create the target layer."""
        super().__init__()
        self.q_proj = nn.Linear(8, 8)

    def forward(self, hidden_states: torch.Tensor, **_kwargs) -> tuple:
        """Project the hidden states."""
        return (self.q_proj(hidden_states),)


class _FabricWrapper(nn.Module):
    """Stand-in for Fabric's module wrapper."""

    def __init__(self, module: nn.Module) -> None:
        """Wrap module the way Fabric does."""
        super().__init__()
        self._forward_module = module


def _make_base_model() -> nn.Module:
    """Return a model with a plain decoder and always the same base weights."""
    torch.manual_seed(0)
    model = nn.Module()
    model.decoder = _Decoder()
    model.config = SimpleNamespace()
    return model


def _lora_config(rank: int = 2) -> LoRAConfig:
    """Return a LoRA configuration that targets the decoder's only layer."""
    return LoRAConfig(r=rank, alpha=4, dropout=0.0, target_modules=["q_proj"])


def _make_run(value: float | None = None, rank: int = 2) -> SimpleNamespace:
    """Return a LoRA model, optimizer and scheduler, trained one step if value is set."""
    model, _ = inject_lora_into_dit(_make_base_model(), _lora_config(rank))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    if value is not None:
        for param in params:
            param.data.fill_(value)
            param.grad = torch.ones_like(param)
        optimizer.step()
        scheduler.step()
    trainer = SimpleNamespace(
        adapter_type="lora",
        module=SimpleNamespace(model=model, device=torch.device("cpu"), lycoris_net=None),
    )
    return SimpleNamespace(
        model=model, optimizer=optimizer, scheduler=scheduler, trainer=trainer
    )


def _adapter(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a copy of the adapter weights of model."""
    return {k: v.clone() for k, v in get_peft_model_state_dict(model.decoder).items()}


class LoRAResumeTest(unittest.TestCase):
    """Checkpoints written by both trainers must be restored on resume."""

    def setUp(self) -> None:
        """Create a checkpoint directory inside a temporary safe root."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.realpath(tmp.name)
        self.checkpoint = os.path.join(self.root, "epoch_1")
        root_patch = patch("acestep.training.path_safety._SAFE_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def _assert_same_adapter(self, actual: dict, expected: dict) -> None:
        """Assert that both adapters have the same tensors."""
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in expected.items():
            torch.testing.assert_close(actual[key], value)

    def _resume_v2(self, run: SimpleNamespace) -> tuple[tuple | None, list]:
        """Run the V2 resume generator and return its result and updates."""
        updates = []
        generator = resume_checkpoint(run.trainer, self.checkpoint, run.optimizer, run.scheduler)
        while True:
            try:
                updates.append(next(generator))
            except StopIteration as stop:
                return stop.value, updates

    def test_v2_resume_restores_weights_through_fabric_wrappers(self) -> None:
        """The V2 trainer restores weights, optimizer state and progress."""
        saved = _make_run(value=0.5)
        save_checkpoint(saved.trainer, saved.optimizer, saved.scheduler, 1, 7, self.checkpoint)
        resumed = _make_run()
        peft_decoder = resumed.model.decoder
        resumed.model.decoder = _FabricWrapper(_FabricWrapper(peft_decoder))

        result, updates = self._resume_v2(resumed)

        self.assertEqual(result, (1, 7))
        self.assertEqual([update.kind for update in updates], ["info"])

        resumed.model.decoder = peft_decoder
        self._assert_same_adapter(_adapter(resumed.model), _adapter(saved.model))
        self.assertTrue(resumed.optimizer.state_dict()["state"])

    def _resume_gradio(self) -> tuple[nn.Module, list[str]]:
        """Resume LoRATrainer for one epoch in total; return its model and messages."""
        tensor_dir = os.path.join(self.root, "tensors")
        os.makedirs(tensor_dir)
        torch.save(
            {
                "target_latents": torch.zeros(4, 8),
                "attention_mask": torch.ones(4),
                "encoder_hidden_states": torch.zeros(2, 8),
                "encoder_attention_mask": torch.ones(2),
                "context_latents": torch.zeros(4, 8),
                "metadata": {},
            },
            os.path.join(tensor_dir, "sample.pt"),
        )
        output_dir = os.path.join(self.root, "output")
        handler = SimpleNamespace(
            model=_make_base_model(), device="cpu", dtype=torch.float32, quantization=None
        )
        config = TrainingConfig(
            output_dir=output_dir, max_epochs=1, num_workers=0, pin_memory=False
        )
        trainer = LoRATrainer(handler, _lora_config(), config)

        messages = [
            update[2]
            for update in trainer.train_from_preprocessed(tensor_dir, resume_from=self.checkpoint)
        ]
        return handler.model, messages

    def test_gradio_trainer_resume_restores_weights(self) -> None:
        """LoRATrainer, resumed with no epochs left, keeps the checkpoint weights."""
        saved = _make_run(value=0.5)
        save_training_checkpoint(
            saved.model, saved.optimizer, saved.scheduler, 1, 1, self.checkpoint
        )

        model, messages = self._resume_gradio()

        self.assertTrue(any("Resumed from epoch 1" in m for m in messages), messages)
        self._assert_same_adapter(_adapter(model), _adapter(saved.model))

    def test_gradio_trainer_reports_weights_only_restart(self) -> None:
        """LoRATrainer must not call a restart without training state a resume."""
        saved = _make_run(value=0.5)
        save_training_checkpoint(
            saved.model, saved.optimizer, saved.scheduler, 1, 1, self.checkpoint
        )
        with open(os.path.join(self.checkpoint, "training_state.pt"), "wb"):
            pass

        _, messages = self._resume_gradio()

        self.assertTrue(
            any("Only the LoRA weights were restored" in m for m in messages), messages
        )
        self.assertFalse(any("Resumed from" in m for m in messages), messages)
        self.assertFalse(any(m.startswith("❌") for m in messages), messages)
        self.assertIn("Training complete", messages[-1])

    def test_mismatched_checkpoint_raises_and_changes_nothing(self) -> None:
        """A checkpoint of another rank must not leave a half-restored run."""
        saved = _make_run(value=0.5, rank=4)
        save_checkpoint(saved.trainer, saved.optimizer, saved.scheduler, 1, 7, self.checkpoint)
        resumed = _make_run()
        before = _adapter(resumed.model)
        scheduler_before = resumed.scheduler.state_dict()

        with self.assertRaisesRegex(RuntimeError, "do not match the current LoRA"):
            self._resume_v2(resumed)

        self._assert_same_adapter(_adapter(resumed.model), before)
        self.assertFalse(resumed.optimizer.state_dict()["state"])
        self.assertEqual(resumed.scheduler.state_dict(), scheduler_before)

    def test_missing_adapter_file_leaves_training_state_untouched(self) -> None:
        """Without adapter weights, old optimizer state must not be applied."""
        saved = _make_run(value=0.5)
        save_checkpoint(saved.trainer, saved.optimizer, saved.scheduler, 1, 7, self.checkpoint)
        os.remove(os.path.join(self.checkpoint, "adapter_model.safetensors"))
        resumed = _make_run()
        scheduler_before = resumed.scheduler.state_dict()

        result, updates = self._resume_v2(resumed)

        self.assertIsNone(result)
        self.assertEqual([update.kind for update in updates], ["warn"])
        self.assertFalse(resumed.optimizer.state_dict()["state"])
        self.assertEqual(resumed.scheduler.state_dict(), scheduler_before)

    def test_unreadable_training_state_keeps_restored_weights(self) -> None:
        """A corrupt state file must not turn a restored adapter into a failed resume."""
        for content in (b"", b"not a checkpoint"):
            with self.subTest(content=content):
                saved = _make_run(value=0.5)
                save_checkpoint(
                    saved.trainer, saved.optimizer, saved.scheduler, 1, 7, self.checkpoint
                )
                with open(os.path.join(self.checkpoint, "training_state.pt"), "wb") as state:
                    state.write(content)
                resumed = _make_run()

                result, updates = self._resume_v2(resumed)

                self.assertEqual(result, (1, 0))
                self.assertEqual([update.kind for update in updates], ["warn"])
                self.assertIn("Only the LoRA weights were restored", updates[0].msg)
                self._assert_same_adapter(_adapter(resumed.model), _adapter(saved.model))
                self.assertFalse(resumed.optimizer.state_dict()["state"])

    def test_epoch_fallback_ignores_parent_directories(self) -> None:
        """Only the checkpoint's own directory name may supply the epoch."""
        run_dir = os.path.join(self.root, "epoch_500_experiment")
        for name, epoch in (
            ("epoch_3_loss_0.1", 3),
            (os.path.join("epoch_4_loss_0.1", "adapter"), 4),
            ("best", 0),
        ):
            with self.subTest(name=name):
                checkpoint = os.path.join(run_dir, name)
                os.makedirs(checkpoint)
                self.assertEqual(load_training_checkpoint(checkpoint)["epoch"], epoch)

    def test_checkpoint_metadata_can_be_read_without_a_decoder(self) -> None:
        """Existing callers that pass no decoder keep the old behaviour."""
        saved = _make_run(value=0.5)
        save_training_checkpoint(
            saved.model, saved.optimizer, saved.scheduler, 1, 7, self.checkpoint
        )

        info = load_training_checkpoint(self.checkpoint)

        self.assertEqual((info["epoch"], info["global_step"]), (1, 7))
        self.assertFalse(info["loaded_adapter"])


if __name__ == "__main__":
    unittest.main()
