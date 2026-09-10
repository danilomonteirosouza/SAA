from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any


@dataclass(frozen=True)
class ComputeRuntime:
    requested_backend: str
    backend: str
    cuda_available: bool
    device: str
    device_name: str
    total_memory_bytes: int
    torch_version: str | None
    cuda_version: str | None
    dtype: str
    min_batch_size: int
    max_batch_size: int
    deterministic: bool
    strict_deterministic: bool
    allow_cpu_fallback: bool
    fallback_reason: str | None

    @property
    def use_cuda(self) -> bool:
        return self.backend == "cuda" and self.cuda_available

    def manifest(self) -> dict[str, Any]:
        return self.__dict__.copy()

    def memory_snapshot(self) -> dict[str, Any]:
        payload = {
            "device": self.device_name,
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "peak_allocated_bytes": 0,
            "free_bytes": None,
            "total_bytes": self.total_memory_bytes or None,
        }
        if not self.use_cuda:
            return payload
        try:
            import torch
            index = int(self.device.split(":")[-1]) if ":" in self.device else 0
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            payload.update(
                allocated_bytes=int(torch.cuda.memory_allocated(index)),
                reserved_bytes=int(torch.cuda.memory_reserved(index)),
                peak_allocated_bytes=int(torch.cuda.max_memory_allocated(index)),
                free_bytes=int(free_bytes),
                total_bytes=int(total_bytes),
            )
        except Exception:
            pass
        return payload


def resolve_compute_runtime(config: dict[str, Any] | None) -> ComputeRuntime:
    cfg = dict(config or {})
    requested = str(cfg.get("backend", "auto")).lower()
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("compute.backend must be one of: auto, cpu, cuda")
    allow_fallback = bool(cfg.get("allow_cpu_fallback", True))
    deterministic = bool(cfg.get("deterministic", True))
    strict = bool(cfg.get("strict_deterministic", False))
    dtype = str(cfg.get("dtype", "float64")).lower()
    if dtype not in {"float64", "float32"}:
        raise ValueError("compute.dtype must be float64 or float32")
    min_batch = max(1, int(cfg.get("min_batch_size", 128)))
    max_batch = max(min_batch, int(cfg.get("max_batch_size", 8192)))
    cuda_available = False
    torch_version = None
    cuda_version = None
    device_name = "CPU"
    total_memory = 0
    fallback_reason = None

    # An explicit CPU request is a hard isolation boundary: do not import or
    # initialize PyTorch/CUDA at all.  Besides avoiding unnecessary startup
    # overhead, this prevents native CUDA/Torch state from leaking into CPU-only
    # tests and executions.  ``auto`` and ``cuda`` retain the probe below.
    if requested == "cpu":
        return ComputeRuntime(
            requested_backend=requested,
            backend="cpu",
            cuda_available=False,
            device="cpu",
            device_name="CPU",
            total_memory_bytes=0,
            torch_version=None,
            cuda_version=None,
            dtype=dtype,
            min_batch_size=min_batch,
            max_batch_size=max_batch,
            deterministic=deterministic,
            strict_deterministic=strict,
            allow_cpu_fallback=allow_fallback,
            fallback_reason=None,
        )

    try:
        import torch
        torch_version = str(torch.__version__)
        cuda_version = None if torch.version.cuda is None else str(torch.version.cuda)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            try:
                torch.use_deterministic_algorithms(True)
                if hasattr(torch.backends, "cudnn"):
                    torch.backends.cudnn.benchmark = False
                    torch.backends.cudnn.deterministic = True
            except Exception as error:
                if strict:
                    raise RuntimeError("Strict deterministic PyTorch setup failed") from error
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            device_name = str(props.name)
            total_memory = int(props.total_memory)
    except ImportError:
        if strict and requested == "cuda":
            raise RuntimeError("PyTorch is required for strict CUDA execution")
        fallback_reason = "torch_unavailable"
    except Exception as error:
        if requested == "cuda" and (strict or not allow_fallback):
            raise RuntimeError("CUDA runtime probe failed and CPU fallback is unavailable") from error
        fallback_reason = f"torch_probe_failed:{type(error).__name__}"

    if requested == "cpu":
        backend = "cpu"
    elif cuda_available:
        backend = "cuda"
    else:
        if requested == "cuda" and not allow_fallback:
            raise RuntimeError("CUDA requested but unavailable and CPU fallback is disabled")
        backend = "cpu"
        if requested == "cuda" and fallback_reason is None:
            fallback_reason = "cuda_unavailable"

    return ComputeRuntime(
        requested_backend=requested,
        backend=backend,
        cuda_available=cuda_available,
        device="cuda:0" if backend == "cuda" else "cpu",
        device_name=device_name if backend == "cuda" else "CPU",
        total_memory_bytes=total_memory if backend == "cuda" else 0,
        torch_version=torch_version,
        cuda_version=cuda_version,
        dtype=dtype,
        min_batch_size=min_batch,
        max_batch_size=max_batch,
        deterministic=deterministic,
        strict_deterministic=strict,
        allow_cpu_fallback=allow_fallback,
        fallback_reason=fallback_reason,
    )
