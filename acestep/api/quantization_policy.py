"""Shared quantization-policy resolution for API model initialization."""

from __future__ import annotations

import os
from typing import Any, Optional

_NONE_ALIASES = {"", "none", "null"}


def resolve_quantization(gpu_config: Any) -> Optional[str]:
    """Resolve the DiT quantization mode from environment or GPU-tier default.

    Args:
        gpu_config: GPU tier configuration object (must expose
            ``quantization_default`` when queried).

    Returns:
        Canonical quantization mode, or ``None`` when quantization is disabled.
        ``ACESTEP_QUANTIZATION`` values ``none``/``null``/blank are treated as
        "disabled", matching ``acestep.cli_args.parse_quantization_arg``. When
        the variable is unset, the tier's ``quantization_default`` decides, but
        only on CUDA-capable hosts: the tier default is a VRAM-saving policy,
        and CPU/XPU/MPS-only hosts have no VRAM to save, so they stay
        unquantized unless the operator opts in explicitly.
    """
    raw = os.getenv("ACESTEP_QUANTIZATION")
    if raw is not None:
        normalized = raw.strip().lower()
        if normalized in _NONE_ALIASES:
            return None
        return normalized
    if not getattr(gpu_config, "quantization_default", False):
        return None
    # The tier default is a VRAM-saving policy; only apply it on CUDA-capable
    # hosts. CPU/XPU/MPS-only hosts report 0 GB (tier 1) and have no VRAM to
    # save, so they stay unquantized unless the operator opts in explicitly.
    device = os.getenv("ACESTEP_DEVICE", "auto")
    if device not in ("auto", "cuda") and not device.startswith("cuda:"):
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    return "int8_weight_only"