"""Shared timing, memory, accuracy, and reporting utilities for `benchmarks/`."""

from __future__ import annotations
from dataclasses import dataclass
import os
import sys
from typing import Callable, Tuple
import torch

# Allow running benchmark scripts directly without `pip install -e .`
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import dvt  # noqa: E402  (auto-registers backend="dvt")


@dataclass
class BenchResult:
    name: str
    eager_ms: float
    inductor_ms: float
    dvt_ms: float
    eager_mem_mb: float
    inductor_mem_mb: float
    dvt_mem_mb: float
    max_abs_diff: float
    rewrites_applied: int
    decision_summary: str

    @property
    def speedup_vs_inductor(self) -> float:
        return self.inductor_ms / max(self.dvt_ms, 1e-9)

    @property
    def speedup_vs_eager(self) -> float:
        return self.eager_ms / max(self.dvt_ms, 1e-9)

    @property
    def mem_saved_pct(self) -> float:
        if self.inductor_mem_mb <= 1e-6:
            return 0.0
        return (1.0 - self.dvt_mem_mb / self.inductor_mem_mb) * 100.0


def measure_cuda_fn(
    fn: Callable[[], torch.Tensor],
    device: str = "cuda:0",
    warmup: int = 10,
    iters: int = 50,
    use_cudagraph: bool = True,
) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)
    _ = fn()
    torch.cuda.synchronize(device)
    peak_temp_mb = max(0, torch.cuda.max_memory_allocated(device) - base_mem) / (1024 ** 2)

    if use_cudagraph:
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize(device)

            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            for _ in range(iters):
                g.replay()
            end_ev.record()
            torch.cuda.synchronize(device)
            return start_ev.elapsed_time(end_ev) / iters, peak_temp_mb
        except Exception:
            torch.cuda.synchronize(device)

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for _ in range(iters):
        fn()
    end_ev.record()
    torch.cuda.synchronize(device)
    avg_ms = start_ev.elapsed_time(end_ev) / iters
    return avg_ms, peak_temp_mb


def run_comparison(
    name: str,
    model: torch.nn.Module,
    inputs: Tuple[torch.Tensor, ...],
    atol: float = 2e-2,
    rtol: float = 2e-2,
    device: str = "cuda:0",
) -> BenchResult:
    with torch.inference_mode():
        torch._dynamo.reset()
        inductor_fn = torch.compile(model, backend="inductor")
        out_ind = inductor_fn(*inputs)
        ind_ms, ind_mem = measure_cuda_fn(lambda: inductor_fn(*inputs), device=device)

        torch._dynamo.reset()
        dvt_fn = torch.compile(model, backend="dvt")
        out_dvt = dvt_fn(*inputs)
        report = dvt.get_last_compile_report()
        dvt_ms, dvt_mem = measure_cuda_fn(lambda: dvt_fn(*inputs), device=device)

        eager_ms, eager_mem = measure_cuda_fn(lambda: model(*inputs), device=device)

        max_diff = (out_ind - out_dvt).abs().max().item()
        assert torch.allclose(out_ind, out_dvt, atol=atol, rtol=rtol), (
            f"[{name}] Numerical mismatch between TorchInductor and DVT: max_diff={max_diff}"
        )

        n_applied = report.num_applied if report else 0
        if report and report.entries:
            e0 = report.entries[0]
            ops_str = ", ".join(e0.eliminated_ops) if e0.eliminated_ops else "none"
            summary = f"{'APPLIED' if e0.applied else 'SKIPPED'} [{ops_str}] -> {e0.decision.reason}"
        else:
            summary = "no candidate subgraphs"

        res = BenchResult(
            name=name,
            eager_ms=eager_ms,
            inductor_ms=ind_ms,
            dvt_ms=dvt_ms,
            eager_mem_mb=eager_mem,
            inductor_mem_mb=ind_mem,
            dvt_mem_mb=dvt_mem,
            max_abs_diff=max_diff,
            rewrites_applied=n_applied,
            decision_summary=summary,
        )

        print("-" * 88)
        print(f"Benchmark : {res.name}")
        print(f"DVT Pass  : {res.decision_summary}")
        print(f"Accuracy  : PASS (max |Inductor - DVT| = {res.max_abs_diff:.5f})")
        print(f"  PyTorch Eager               : {res.eager_ms:7.3f} ms | Temp Mem: {res.eager_mem_mb:7.2f} MB")
        print(f"  PyTorch torch.compile       : {res.inductor_ms:7.3f} ms | Temp Mem: {res.inductor_mem_mb:7.2f} MB")
        print(f"  DVT (backend='dvt')         : {res.dvt_ms:7.3f} ms | Temp Mem: {res.dvt_mem_mb:7.2f} MB")
        print(
            f"  --> Speedup vs torch.compile: {res.speedup_vs_inductor:.2f}x "
            f"(vs Eager: {res.speedup_vs_eager:.2f}x) | Temp Mem Saved: {res.mem_saved_pct:.1f}%"
        )
        return res


def print_summary_table(results: list[BenchResult]) -> None:
    print("\n" + "=" * 108)
    print("CONSOLIDATED BENCHMARK SUMMARY (PyTorch Eager vs. PyTorch torch.compile vs. DVT Plugin)")
    print("=" * 108)
    header = (
        f"{'Workload':42s} | {'Eager':>8s} | {'Inductor':>8s} | {'DVT':>8s} | "
        f"{'vs Ind.':>7s} | {'Ind Mem':>8s} | {'DVT Mem':>7s} | {'Mem Save':>8s}"
    )
    print(header)
    print("-" * 108)
    for r in results:
        print(
            f"{r.name[:42]:42s} | {r.eager_ms:6.3f}ms | {r.inductor_ms:6.3f}ms | {r.dvt_ms:6.3f}ms | "
            f"{r.speedup_vs_inductor:6.2f}x | {r.inductor_mem_mb:6.1f}MB | {r.dvt_mem_mb:5.1f}MB | "
            f"{r.mem_saved_pct:7.1f}%"
        )
    print("=" * 108)
