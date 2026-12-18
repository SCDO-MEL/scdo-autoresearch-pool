"""CPU and CUDA-event timers.

CUDA events are used only when the inputs live on a CUDA device and the
caller did not ask for mock mode. CPU timers never report a GPU name.
"""
from __future__ import annotations

import copy
import time
from typing import Any, Callable, List, Sequence, Tuple


def clone_data(data: Any) -> Any:
    module = type(data).__module__
    if module.startswith("torch") and hasattr(data, "clone"):
        return data.clone()
    if isinstance(data, (list, tuple, dict)):
        return copy.deepcopy(data)
    return data


def data_on_cuda(data: Any) -> bool:
    if hasattr(data, "is_cuda"):
        try:
            if bool(data.is_cuda):
                return True
        except Exception:
            return False
    if isinstance(data, dict):
        return any(data_on_cuda(value) for value in data.values())
    if isinstance(data, (list, tuple)):
        return any(data_on_cuda(item) for item in data)
    return False


class CpuTimer:
    """Wall-clock timer. This is not a GPU measurement."""

    backend = "cpu-fallback"

    def __init__(self, backend: str = "cpu-fallback"):
        self.backend = backend
        self.l2_cleared = None

    def sync(self) -> None:
        return None

    def prepare(self) -> None:
        return None

    def time(self, fn: Callable[[], Any]) -> float:
        start = time.perf_counter()
        fn()
        return (time.perf_counter() - start) * 1000.0


class CudaEventTimer:
    """Median-friendly CUDA event timer. Clears L2 before each sample."""

    backend = "cuda-events"

    def __init__(self, torch_module: Any):
        self.torch = torch_module
        self.start = torch_module.cuda.Event(enable_timing=True)
        self.end = torch_module.cuda.Event(enable_timing=True)
        self.l2_cleared = True

    def sync(self) -> None:
        self.torch.cuda.synchronize()

    def prepare(self) -> None:
        try:
            dummy = self.torch.empty((32, 1024, 1024), dtype=self.torch.int64, device="cuda")
            dummy.fill_(42)
            del dummy
        except Exception:
            self.l2_cleared = False
        self.sync()

    def time(self, fn: Callable[[], Any]) -> float:
        self.sync()
        self.start.record()
        fn()
        self.end.record()
        self.sync()
        return float(self.start.elapsed_time(self.end))


def measure_pair(
    reference_fn: Callable[[Any], Any],
    candidate_fn: Callable[[Any], Any],
    data: Any,
    *,
    timer: Any,
    warmup: int,
    iterations: int,
) -> Tuple[List[float], List[float]]:
    """Alternate reference and candidate samples inside one process."""
    if warmup < 0 or iterations < 1:
        raise ValueError("warmup must be >= 0 and iterations must be >= 1")
    for _ in range(warmup):
        reference_fn(clone_data(data))
        timer.sync()
        candidate_fn(clone_data(data))
        timer.sync()
    reference_samples: List[float] = []
    candidate_samples: List[float] = []
    for _ in range(iterations):
        timer.prepare()
        reference_samples.append(timer.time(lambda: reference_fn(clone_data(data))))
        timer.prepare()
        candidate_samples.append(timer.time(lambda: candidate_fn(clone_data(data))))
    return reference_samples, candidate_samples


def samples_are_positive(samples: Sequence[float]) -> bool:
    return bool(samples) and all(math_isfinite(value) and value > 0.0 for value in samples)


def math_isfinite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))
