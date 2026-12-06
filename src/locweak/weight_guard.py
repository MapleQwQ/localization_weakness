"""Reversible, byte-verified parameter mutations."""

import math
from collections.abc import Iterable

import torch


class WeightGuard:
    def __init__(self, model: torch.nn.Module, param_names: Iterable[str], *, allow_zero: bool = False,
                 device_snapshot: bool = False):
        self.model = model
        self.param_names = tuple(dict.fromkeys(param_names))
        if not self.param_names:
            raise ValueError("At least one parameter must be guarded")
        self.device_snapshot = device_snapshot
        self.allow_zero = allow_zero
        self.originals: dict[str, torch.Tensor] = {}
        self.delta_l2 = 0.0
        self.weight_restored = False
        self._measured = False

    def __enter__(self):
        self.delta_l2 = 0.0
        self.weight_restored = False
        self._measured = False
        self.originals = {}
        for name in self.param_names:
            param = self.model.get_parameter(name).detach()
            self.originals[name] = param.clone() if self.device_snapshot else param.to("cpu", copy=True)
        return self

    @torch.no_grad()
    def measure(self) -> float:
        squared = 0.0
        for name, original in self.originals.items():
            param = self.model.get_parameter(name).detach()
            dtype = torch.float64 if param.dtype == torch.float64 else torch.float32
            snapshot = original.to(param.device)
            # 按原分块顺序归约，设备快照只取回最终标量。
            for value, before in zip(param.reshape(-1).split(2**22), snapshot.reshape(-1).split(2**22), strict=True):
                delta = value.to(dtype) - before.to(dtype)
                subtotal = delta.square().sum(dtype=torch.float64)
                if self.device_snapshot:
                    if isinstance(squared, torch.Tensor) and squared.device != subtotal.device:
                        squared = squared.to(subtotal.device)
                    squared = squared + subtotal
                else:
                    squared += subtotal.item()
        self.delta_l2 = math.sqrt(squared)
        self._measured = True
        if not math.isfinite(self.delta_l2) or (not self.allow_zero and self.delta_l2 <= 0):
            raise AssertionError(f"Expected a finite, nonzero edit, got {self.delta_l2}")
        return self.delta_l2

    @torch.no_grad()
    def restore(self) -> None:
        for name, original in self.originals.items():
            self.model.get_parameter(name).copy_(original)
        for name, original in self.originals.items():
            restored = self.model.get_parameter(name).detach().to(original.device)
            same_tensor = torch.equal(restored, original)
            same_bytes = torch.equal(
                restored.contiguous().reshape(-1).view(torch.uint8),
                original.contiguous().reshape(-1).view(torch.uint8),
            )
            if not (same_tensor and same_bytes):
                raise AssertionError(f"Bit-exact restoration failed for {name}")
        self.weight_restored = True

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None and not self._measured:
                self.measure()
        finally:
            self.restore()
