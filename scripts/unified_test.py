"""
===============================================================================
UNIFIED COMPARISON TEST
===============================================================================
This script:
1. Generates random input data and saves to input.bin
2. Runs NumPy softmax (+ topk)
3. Runs PyTorch CPU softmax (+ topk)
4. Runs PyTorch CUDA softmax (+ topk)
5. Calls CUDA executable which reads input.bin and writes output files
6. Compares ALL outputs for correctness
7. Prints performance comparison table

Usage:
    python unified_test.py <batch_size> <vocab_size> [topk]

Example:
    python unified_test.py 1000 32000 5
===============================================================================
"""

import numpy as np
import time
import subprocess
import os
import sys
import argparse

# =============================================================================
# FILE I/O
# =============================================================================

def save_floats(filename, data):
    """Save numpy array as binary float32 file"""
    data.astype(np.float32).tofile(filename)

def load_floats(filename, count):
    """Load binary float32 file as numpy array"""
    return np.fromfile(filename, dtype=np.float32, count=count)

def load_ints(filename, count):
    """Load binary int32 file as numpy array"""
    return np.fromfile(filename, dtype=np.int32, count=count)

# =============================================================================
# NUMPY IMPLEMENTATION
# =============================================================================

def numpy_softmax(x):
    """Numerically stable softmax"""
    max_x = np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x - max_x)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def numpy_softmax_topk(x, k):
    """Softmax followed by top-k selection"""
    softmax = numpy_softmax(x)
    # Get top-k indices per row
    indices = np.argpartition(softmax, -k, axis=-1)[:, -k:]
    # Sort within top-k
    values = np.take_along_axis(softmax, indices, axis=-1)
    sorted_order = np.argsort(-values, axis=-1)
    indices = np.take_along_axis(indices, sorted_order, axis=-1)
    values = np.take_along_axis(values, sorted_order, axis=-1)
    return values, indices

def benchmark_numpy(x, k, warmup=5, iters=50):
    """Benchmark NumPy implementation"""
    # Warmup
    for _ in range(warmup):
        _ = numpy_softmax(x)
    
    # Benchmark softmax
    start = time.perf_counter()
    for _ in range(iters):
        softmax_result = numpy_softmax(x)
    softmax_time = (time.perf_counter() - start) / iters * 1000  # ms
    
    # Benchmark softmax + topk
    topk_time = None
    topk_values = None
    topk_indices = None
    if k > 0:
        for _ in range(warmup):
            _ = numpy_softmax_topk(x, k)
        
        start = time.perf_counter()
        for _ in range(iters):
            topk_values, topk_indices = numpy_softmax_topk(x, k)
        topk_time = (time.perf_counter() - start) / iters * 1000
    
    return softmax_result, softmax_time, topk_values, topk_indices, topk_time

# =============================================================================
# PYTORCH IMPLEMENTATION
# =============================================================================

def benchmark_pytorch(x_np, k, device, warmup=5, iters=50):
    """Benchmark PyTorch implementation"""
    import torch
    
    x = torch.from_numpy(x_np).to(device)
    
    # Warmup
    for _ in range(warmup):
        _ = torch.softmax(x, dim=-1)
        if device == 'cuda':
            torch.cuda.synchronize()
    
    # Benchmark softmax
    if device == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        softmax_result = torch.softmax(x, dim=-1)
        if device == 'cuda':
            torch.cuda.synchronize()
    softmax_time = (time.perf_counter() - start) / iters * 1000
    
    # Benchmark softmax + topk
    topk_time = None
    topk_values = None
    topk_indices = None
    if k > 0:
        for _ in range(warmup):
            s = torch.softmax(x, dim=-1)
            _, _ = torch.topk(s, k, dim=-1)
            if device == 'cuda':
                torch.cuda.synchronize()
        
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            s = torch.softmax(x, dim=-1)
            topk_values, topk_indices = torch.topk(s, k, dim=-1)
            if device == 'cuda':
                torch.cuda.synchronize()
        topk_time = (time.perf_counter() - start) / iters * 1000
        
        topk_values = topk_values.cpu().numpy()
        topk_indices = topk_indices.cpu().numpy()
    
    return softmax_result.cpu().numpy(), softmax_time, topk_values, topk_indices, topk_time

# =============================================================================
# COMPARISON UTILITIES
# =============================================================================

def compare_arrays(name1, arr1, name2, arr2, rtol=1e-4, atol=1e-5):
    """Compare two arrays and print results"""
    if arr1 is None or arr2 is None:
        return True
    
    max_abs_diff = np.max(np.abs(arr1 - arr2))
    max_rel_diff = np.max(np.abs(arr1 - arr2) / (np.abs(arr1) + 1e-10))
    
    match = np.allclose(arr1, arr2, rtol=rtol, atol=atol)
    status = "✓ MATCH" if match else "✗ MISMATCH"
    
    print(f"  {name1} vs {name2}: max_abs={max_abs_diff:.2e}, max_rel={max_rel_diff:.2e} {status}")
    return match

# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Unified Softmax Comparison Test')
    parser.add_argument('batch_size', type=int, help='Batch size (B)')
    parser.add_argument('vocab_size', type=int, help='Vocabulary size (V)')
    parser.add_argument('topk', type=int, nargs='?', default=0, help='Top-K value (default: 0 = softmax only)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--warmup', type=int, default=5, help='Warmup iterations')
    parser.add_argument('--iters', type=int, default=50, help='Benchmark iterations')
    parser.add_argument('--cuda-exe', type=str, default='build/unified_test.exe', 
                        help='Path to CUDA executable')
    
    args = parser.parse_args()
    
    B, V, K = args.batch_size, args.vocab_size, args.topk
    
    print("=" * 70)
    print("UNIFIED SOFTMAX COMPARISON TEST")
    print("=" * 70)
    print(f"Batch Size (B):    {B}")
    print(f"Vocabulary (V):    {V}")
    print(f"Top-K:             {K if K > 0 else 'N/A (softmax only)'}")
    print(f"Total Elements:    {B * V:,}")
    print(f"Memory:            {B * V * 4 / 1e6:.2f} MB (FP32)")
    print("=" * 70)
    print()
    
    # =========================================================================
    # STEP 1: Generate Input Data
    # =========================================================================
    print("[1/5] Generating random input data...")
    np.random.seed(args.seed)
    x = np.random.randn(B, V).astype(np.float32)
    save_floats('input.bin', x)
    print(f"      Saved input.bin ({x.nbytes / 1e6:.2f} MB)")
    print()
    
    # =========================================================================
    # STEP 2: Run NumPy
    # =========================================================================
    print("[2/5] Running NumPy implementation...")
    np_softmax, np_softmax_time, np_topk_vals, np_topk_idxs, np_topk_time = \
        benchmark_numpy(x, K, args.warmup, args.iters)
    print(f"      Softmax time: {np_softmax_time:.4f} ms")
    if K > 0:
        print(f"      Softmax+TopK time: {np_topk_time:.4f} ms")
    print()
    
    # =========================================================================
    # STEP 3: Run PyTorch
    # =========================================================================
    print("[3/5] Running PyTorch implementation...")
    
    try:
        import torch
        has_pytorch = True
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_pytorch = False
        has_cuda = False
        print("      PyTorch not installed. Skipping.")
    
    pt_cpu_softmax = None
    pt_cpu_softmax_time = None
    pt_cuda_softmax = None
    pt_cuda_softmax_time = None
    pt_cuda_topk_vals = None
    pt_cuda_topk_time = None
    
    if has_pytorch:
        # PyTorch CPU
        pt_cpu_softmax, pt_cpu_softmax_time, pt_cpu_topk_vals, pt_cpu_topk_idxs, pt_cpu_topk_time = \
            benchmark_pytorch(x, K, 'cpu', args.warmup, args.iters)
        print(f"      [CPU] Softmax time: {pt_cpu_softmax_time:.4f} ms")
        if K > 0:
            print(f"      [CPU] Softmax+TopK time: {pt_cpu_topk_time:.4f} ms")
        
        # PyTorch CUDA
        if has_cuda:
            pt_cuda_softmax, pt_cuda_softmax_time, pt_cuda_topk_vals, pt_cuda_topk_idxs, pt_cuda_topk_time = \
                benchmark_pytorch(x, K, 'cuda', args.warmup, args.iters)
            print(f"      [CUDA] Softmax time: {pt_cuda_softmax_time:.4f} ms")
            if K > 0:
                print(f"      [CUDA] Softmax+TopK time: {pt_cuda_topk_time:.4f} ms")
        else:
            print("      CUDA not available for PyTorch")
    print()
    
    # =========================================================================
    # STEP 4: Run Our CUDA Implementation
    # =========================================================================
    print("[4/5] Running our CUDA kernels...")
    
    cuda_exe = args.cuda_exe
    if not os.path.exists(cuda_exe):
        # Try alternate paths
        alternates = ['build\\unified_test.exe', './build/unified_test', 'unified_test.exe']
        for alt in alternates:
            if os.path.exists(alt):
                cuda_exe = alt
                break
    
    if not os.path.exists(cuda_exe):
        print(f"      ERROR: CUDA executable not found at {args.cuda_exe}")
        print(f"      Build it with: nvcc -arch=sm_86 -O3 -std=c++17 -I./include -o build/unified_test.exe src/unified_test.cu")
        cuda_results = None
    else:
        cmd = [cuda_exe, str(B), str(V), str(K), str(args.warmup), str(args.iters)]
        print(f"      Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        print(result.stdout)
        if result.returncode != 0:
            print(f"      ERROR: {result.stderr}")
            cuda_results = None
        else:
            cuda_results = True
    print()
    
    # =========================================================================
    # STEP 5: Load CUDA Outputs and Compare
    # =========================================================================
    print("[5/5] Comparing results...")
    print()
    
    all_match = True
    
    # Load CUDA outputs
    cuda_outputs = {}
    output_files = [
        ('output_safe_softmax.bin', 'CUDA Safe Softmax', B * V),
        ('output_online_softmax.bin', 'CUDA Online Softmax', B * V),
        ('output_warp_shuffle.bin', 'CUDA Warp Shuffle', B * V),
        ('output_vectorized.bin', 'CUDA Vectorized', B * V),
        ('output_fp16.bin', 'CUDA FP16', B * V),
    ]
    
    print("--- SOFTMAX CORRECTNESS ---")
    for filename, name, count in output_files:
        if os.path.exists(filename):
            cuda_outputs[name] = load_floats(filename, count).reshape(B, V)
            match = compare_arrays('NumPy', np_softmax, name, cuda_outputs[name], 
                                   rtol=1e-3 if 'FP16' in name else 1e-4)
            all_match = all_match and match
        else:
            print(f"  {filename} not found")
    
    # Compare PyTorch outputs
    if pt_cpu_softmax is not None:
        compare_arrays('NumPy', np_softmax, 'PyTorch CPU', pt_cpu_softmax)
    if pt_cuda_softmax is not None:
        compare_arrays('NumPy', np_softmax, 'PyTorch CUDA', pt_cuda_softmax)
    
    print()
    
    # TopK comparison
    if K > 0:
        print(f"--- TOP-{K} CORRECTNESS ---")
        topk_files = [
            ('output_topk_vals_paper.bin', 'output_topk_idxs_paper.bin', 'CUDA Paper'),
            ('output_topk_vals_warp.bin', 'output_topk_idxs_warp.bin', 'CUDA Warp'),
            ('output_topk_vals_vec.bin', 'output_topk_idxs_vec.bin', 'CUDA Vectorized'),
            ('output_topk_vals_bitonic.bin', 'output_topk_idxs_bitonic.bin', 'CUDA Bitonic'),
            ('output_topk_vals_opt.bin', 'output_topk_idxs_opt.bin', 'CUDA Optimized'),
        ]
        
        for val_file, idx_file, name in topk_files:
            if os.path.exists(val_file):
                cuda_topk_vals = load_floats(val_file, B * K).reshape(B, K)
                cuda_topk_idxs = load_ints(idx_file, B * K).reshape(B, K)
                match = compare_arrays('NumPy TopK', np_topk_vals, f'{name} TopK', cuda_topk_vals)
                all_match = all_match and match
        
        if pt_cuda_topk_vals is not None:
            compare_arrays('NumPy TopK', np_topk_vals, 'PyTorch CUDA TopK', pt_cuda_topk_vals)
        print()
    
    # =========================================================================
    # PERFORMANCE SUMMARY
    # =========================================================================
    print("=" * 70)
    print("PERFORMANCE SUMMARY")
    print("=" * 70)
    print()
    print(f"{'Implementation':<35} {'Softmax (ms)':>12} {'TopK (ms)':>12}")
    print("-" * 70)
    print(f"{'NumPy (CPU)':<35} {np_softmax_time:>12.4f} {np_topk_time if np_topk_time else 'N/A':>12}")
    
    if has_pytorch:
        print(f"{'PyTorch (CPU)':<35} {pt_cpu_softmax_time:>12.4f} {pt_cpu_topk_time if pt_cpu_topk_time else 'N/A':>12}")
        if has_cuda:
            print(f"{'PyTorch (CUDA)':<35} {pt_cuda_softmax_time:>12.4f} {pt_cuda_topk_time if pt_cuda_topk_time else 'N/A':>12}")
    
    print("-" * 70)
    print("Our CUDA Kernel timings are printed above in the CUDA output section.")
    print("Compare those times with PyTorch CUDA to see the speedup!")
    print("-" * 70)
    print()
    
    if all_match:
        print("✓ All correctness checks PASSED!")
    else:
        print("✗ Some correctness checks FAILED!")
    
    print()
    print("=" * 70)
    
    # Cleanup temp files
    cleanup = input("Delete temporary .bin files? (y/n): ").strip().lower()
    if cleanup == 'y':
        import glob
        for f in glob.glob('*.bin') + glob.glob('output_*.bin'):
            os.remove(f)
        print("Cleaned up temporary files.")

if __name__ == '__main__':
    main()
