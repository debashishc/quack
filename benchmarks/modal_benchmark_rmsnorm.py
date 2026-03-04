"""
Run with: modal run benchmarks/modal_benchmark_rmsnorm.py
"""

import modal

app = modal.App("quack-rmsnorm-bench")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "triton",
        "nvidia-cutlass-dsl[cu13]>=4.4.0",
        "apache-tvm-ffi>=0.1.6,<0.2",
        "torch-c-dlpack-ext",
        extra_index_url="https://download.pytorch.org/whl/cu130",
    )
    .add_local_dir(
        ".", remote_path="/root/quack", copy=True,
        ignore=[".venv", "__pycache__", "*.pyc", ".git"],
    )
    .run_commands("pip install -e /root/quack")
)


@app.function(gpu="B200", image=image, timeout=600)
def run_benchmark(M: int = 9450, N: int = 5120):
    import time
    import torch
    from triton.testing import do_bench
    from torch.profiler import profile as torch_profile, ProfilerActivity
    from quack.rmsnorm import rmsnorm_fwd, rmsnorm_ref

    import triton
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"torch: {torch.__version__}")
    print(f"triton: {triton.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print()

    # --- eager + compiled ref ---
    import sys
    sys.path.insert(0, "/root/quack/benchmarks")
    from benchmark_rmsnorm import run_rmsnorm

    print("=== eager quack + compiled ref ===")
    run_rmsnorm(M, N, dtype=torch.bfloat16, warmup_iterations=5000, iterations=5000)

    # --- torch.compile(rmsnorm_fwd) ---
    print("\n=== torch.compile(rmsnorm_fwd) ===")
    device = "cuda"
    x = torch.randn(M, N, device=device, dtype=torch.bfloat16)
    w = torch.randn(N, device=device, dtype=torch.float32)
    eps = 1e-6
    mem_bytes = 2 * x.numel() * x.dtype.itemsize + w.numel() * 4

    def report(avg_time, label):
        mem_bw = round(mem_bytes / (avg_time / 1000) / 1e9)
        print(f"[{label}]")
        print(f"Kernel execution time: {avg_time:.4f} ms")
        print(f"Mem throughput: {mem_bw:.2f} GB/s")

    # torch.compile 
    compiled_default = torch.compile(rmsnorm_fwd)
    for _ in range(5):
        compiled_default(x, w, eps=eps)
    time.sleep(0.5)
    avg_time = do_bench(lambda: compiled_default(x, w, eps=eps), warmup=5000, rep=5000)
    report(avg_time, "torch.compile(rmsnorm_fwd)")

    # torch.compile w/ reduce-overhead
    compiled_reduce = torch.compile(rmsnorm_fwd, mode="reduce-overhead")
    for _ in range(5):
        compiled_reduce(x, w, eps=eps)
    time.sleep(0.5)
    avg_time = do_bench(lambda: compiled_reduce(x, w, eps=eps), warmup=5000, rep=5000)
    report(avg_time, "torch.compile(rmsnorm_fwd, mode='reduce-overhead')")

    # --- Profiling ---
    print("\n=== Profiling: Eager vs torch.compile ===")

    def profile_fn(fn, label, warmup_iters=10):
        for _ in range(warmup_iters):
            fn()
        torch.cuda.synchronize()
        with torch_profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
        ) as prof:
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
        print(f"\n--- {label} ---")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))

    rmsnorm_fwd(x, w, eps=eps)
    profile_fn(lambda: rmsnorm_fwd(x, w, eps=eps), "Eager rmsnorm_fwd")
    profile_fn(lambda: compiled_default(x, w, eps=eps), "torch.compile(rmsnorm_fwd)")


@app.local_entrypoint()
def main():
    print("=== RMSNorm Benchmark ===\n")
    run_benchmark.remote()
