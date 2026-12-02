# Adapted from basal-omni-inference-opt src/basal_opt/runners/vllm_metrics.py (commit e292235), Apache-2.0.  # noqa: E501
"""Measurement-only RPCs installed in the vLLM CUDA worker (`worker_extension_cls`).

vLLM runs the model in its own engine process, so the PyTorch allocator of the calling process
says nothing about serving memory; these methods read it inside the worker via `collective_rpc`.
"""

from __future__ import annotations

import os

import torch


class WorkerMetrics:
    def reset_benchmark_gpu_memory(self) -> int:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return os.getpid()

    def peak_benchmark_gpu_memory(self) -> int:
        torch.cuda.synchronize()
        return int(torch.cuda.max_memory_allocated())

    def allocated_gpu_memory(self) -> int:
        torch.cuda.synchronize()
        return int(torch.cuda.memory_allocated())
