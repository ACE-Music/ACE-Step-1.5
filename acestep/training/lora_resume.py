"""Restore saved LoRA adapter weights into a live PEFT decoder."""

import os
from typing import Optional

import torch
from loguru import logger
from torch.nn import Module


def load_adapter_weights(
    decoder: Module,
    adapter_path: str,
    device: Optional[torch.device] = None,
) -> bool:
    """Load adapter weights saved by ``save_pretrained`` into ``decoder``.

    PEFT removes the adapter name from the keys it saves (``lora_A.weight``),
    while the live module keeps it (``lora_A.default.weight``). A plain
    ``load_state_dict(strict=False)`` therefore matches nothing and silently
    leaves the adapter at its fresh initialisation, so PEFT's own loader is used.

    Args:
        decoder: PEFT decoder, optionally wrapped by Lightning Fabric.
        adapter_path: Directory containing ``adapter_model.safetensors`` or ``.bin``.
        device: Device to map ``.bin`` weights to.

    Returns:
        True when weights were loaded, False when the directory has no weights file.

    Raises:
        RuntimeError: If the saved tensors do not match the decoder's adapter. The
            decoder is left unchanged in that case.
    """
    safetensors_path = os.path.join(adapter_path, "adapter_model.safetensors")
    bin_path = os.path.join(adapter_path, "adapter_model.bin")
    if os.path.exists(safetensors_path):
        from safetensors.torch import load_file

        state_dict = load_file(safetensors_path)
    elif os.path.exists(bin_path):
        state_dict = torch.load(bin_path, map_location=device, weights_only=True)
    else:
        return False

    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    while hasattr(decoder, "_forward_module"):
        decoder = decoder._forward_module

    saved = {key: tuple(value.shape) for key, value in state_dict.items()}
    expected = {
        key: tuple(value.shape)
        for key, value in get_peft_model_state_dict(decoder).items()
    }
    mismatched = sorted(
        key for key in saved.keys() | expected.keys() if saved.get(key) != expected.get(key)
    )
    if mismatched:
        key = mismatched[0]
        raise RuntimeError(
            f"{len(mismatched)} adapter tensors in {adapter_path} do not match the current "
            f"LoRA configuration, e.g. {key}: checkpoint {saved.get(key)}, "
            f"model {expected.get(key)}. Use the rank and target modules of the original run"
        )

    set_peft_model_state_dict(decoder, state_dict)
    logger.info(f"Loaded {len(saved)} adapter tensors from {adapter_path}")
    return True
