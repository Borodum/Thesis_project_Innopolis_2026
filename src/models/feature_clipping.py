"""Test-time Feature Clipping (FC) hook for OPT-style transformers.

Rolling FIFO memory bank of raw last-position activations; per-neuron
percentile bounds are refreshed on every forward call after the bank is
full. Only the last token position (the one used for next-token
prediction) is clipped.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn


class FeatureClippingMemoryBank:
    def __init__(
        self,
        module: nn.Module,
        hidden_size: int,
        capacity: int = 3000,
        percentile: float = 0.2,
    ):
        if not 0.0 < percentile < 50.0:
            raise ValueError("percentile must be in (0, 50).")

        self.hidden_size = int(hidden_size)
        self.capacity = int(capacity)
        self.percentile = float(percentile)

        self.buffer = torch.zeros(
            (self.capacity, self.hidden_size), dtype=torch.float16, device="cpu"
        )
        self.size = 0
        self.write_pos = 0
        self.lower: Optional[torch.Tensor] = None
        self.upper: Optional[torch.Tensor] = None

        # Diagnostics.
        self.hook_calls = 0
        self.clipped_value_count = 0
        self.seen_value_count = 0
        self.forward_calls_with_clipping = 0

        self.hook_handle = module.register_forward_hook(self._forward_hook)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def remove(self) -> None:
        try:
            self.hook_handle.remove()
        except (AttributeError, RuntimeError):
            pass

    def reset(self) -> None:
        self.buffer.zero_()
        self.size = 0
        self.write_pos = 0
        self.lower = None
        self.upper = None
        self.hook_calls = 0
        self.clipped_value_count = 0
        self.seen_value_count = 0
        self.forward_calls_with_clipping = 0

    def begin_question(self) -> None:
        """Refresh bounds at a question boundary (also refreshed per forward)."""
        self._refresh_bounds()

    def state_dict(self) -> dict:
        return {
            "buffer": self.buffer.clone(),
            "size": int(self.size),
            "write_pos": int(self.write_pos),
            "capacity": int(self.capacity),
            "hidden_size": int(self.hidden_size),
            "percentile": float(self.percentile),
            "hook_calls": int(self.hook_calls),
            "clipped_value_count": int(self.clipped_value_count),
            "seen_value_count": int(self.seen_value_count),
            "forward_calls_with_clipping": int(self.forward_calls_with_clipping),
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state["capacity"]) != self.capacity:
            raise ValueError("FC bank capacity mismatch.")
        if int(state["hidden_size"]) != self.hidden_size:
            raise ValueError("FC hidden size mismatch.")
        if float(state["percentile"]) != self.percentile:
            raise ValueError("FC percentile mismatch.")

        self.buffer.copy_(state["buffer"].to(dtype=torch.float16, device="cpu"))
        self.size = int(state["size"])
        self.write_pos = int(state["write_pos"])
        self.hook_calls = int(state.get("hook_calls", 0))
        self.clipped_value_count = int(state.get("clipped_value_count", 0))
        self.seen_value_count = int(state.get("seen_value_count", 0))
        self.forward_calls_with_clipping = int(
            state.get("forward_calls_with_clipping", 0)
        )
        self.lower = None
        self.upper = None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _push(self, features_cpu: torch.Tensor) -> None:
        if features_cpu.numel() == 0:
            return
        if features_cpu.ndim != 2 or features_cpu.shape[1] != self.hidden_size:
            raise ValueError(f"Unexpected FC activation shape: {tuple(features_cpu.shape)}")

        n = int(features_cpu.shape[0])
        if n >= self.capacity:
            self.buffer.copy_(features_cpu[-self.capacity :])
            self.size = self.capacity
            self.write_pos = 0
            return

        first = min(n, self.capacity - self.write_pos)
        self.buffer[self.write_pos : self.write_pos + first].copy_(features_cpu[:first])
        remaining = n - first
        if remaining:
            self.buffer[:remaining].copy_(features_cpu[first:])
        self.write_pos = (self.write_pos + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def _refresh_bounds(self) -> None:
        if self.size < self.capacity:
            self.lower = None
            self.upper = None
            return

        bank = self.buffer.float().numpy()
        q_low = self.percentile / 100.0
        bounds = np.quantile(
            bank, [q_low, 1.0 - q_low], axis=0, method="linear"
        ).astype(np.float32)
        self.lower = torch.from_numpy(bounds[0])
        self.upper = torch.from_numpy(bounds[1])

    def _forward_hook(self, module, inputs, output):
        is_tuple = isinstance(output, tuple)
        raw = output[0] if is_tuple else output
        if not torch.is_tensor(raw) or raw.ndim < 3:
            return output

        token_features = raw[:, -1, :]
        raw_cpu = token_features.detach().to(device="cpu", dtype=torch.float16).clone()

        # Use bank contents (not the current activation) for the bounds.
        self._refresh_bounds()
        clipped = token_features
        self.hook_calls += 1
        self.seen_value_count += token_features.numel()

        if self.lower is not None and self.upper is not None:
            lo = self.lower.to(device=token_features.device, dtype=token_features.dtype)
            hi = self.upper.to(device=token_features.device, dtype=token_features.dtype)
            clipped = torch.maximum(torch.minimum(token_features, hi), lo)
            self.forward_calls_with_clipping += 1
            self.clipped_value_count += int((clipped != token_features).sum().item())

        if clipped is not token_features:
            modified = raw.clone()
            modified[:, -1, :] = clipped
        else:
            modified = raw

        self._push(raw_cpu)

        return (modified, *output[1:]) if is_tuple else modified


def install_feature_clipping(
    model,
    target_layer: Union[str, int],
    hidden_size: int,
    capacity: int,
    percentile: float,
) -> FeatureClippingMemoryBank:
    """Resolve the target module (dotted path with `[-1]` indexing) and install FC."""
    module = _resolve_module(model, target_layer)
    return FeatureClippingMemoryBank(
        module=module,
        hidden_size=hidden_size,
        capacity=capacity,
        percentile=percentile,
    )


def _resolve_module(model: nn.Module, spec: Union[str, int]) -> nn.Module:
    if isinstance(spec, int):
        return model.model.decoder.layers[spec]
    target = model
    for part in spec.split("."):
        if part.endswith("]") and "[" in part:
            name, idx = part[:-1].split("[")
            target = getattr(target, name)[int(idx)]
        else:
            target = getattr(target, part)
    return target
