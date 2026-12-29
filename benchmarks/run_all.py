"""
Master Benchmark Runner: PyTorch Eager vs. PyTorch `torch.compile` vs. `DVT` Plugin.

Quick start:
    conda activate clo
    python benchmarks/run_all.py
"""

from __future__ import annotations
import torch
from bench_utils import print_summary_table
from bench_sparse_attention import run_benchmark as run_sparse
from bench_deepseek_mla import run_benchmark as run_mla
from bench_gqa_masked_decode import run_benchmark as run_gqa_masked
from bench_cost_guard import run_benchmark as run_guard
from dvt.codegen import get_jit_stats


def main():
    print("=" * 108)
    print(f"DVT Prototype Benchmark Suite | PyTorch {torch.__version__} | GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 108)

    all_results = []
    all_results.extend(run_sparse())
    all_results.extend(run_mla())
    all_results.extend(run_gqa_masked())
    all_results.extend(run_guard())

    print_summary_table(all_results)
    stats = get_jit_stats()
    print(
        f"Structural JIT Cache Summary: {stats['compiled']} unique Triton kernel(s) compiled across "
        f"{len(all_results)} workloads ({stats['cache_hits']} structural cache hit(s) with 0 us runtime JIT overhead)."
    )


if __name__ == "__main__":
    main()
