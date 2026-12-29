"""Run all 3 PyTorch FX Compiler Pass Demos back-to-back on GPU."""

from demo1_dynamic_sparse_attn_pass import run_demo1
from demo2_mla_predicated_vt_pass import run_demo2
from demo3_mod_dynamic_gemm_pass import run_demo3

if __name__ == "__main__":
    run_demo1()
    print()
    run_demo2()
    print()
    run_demo3()
