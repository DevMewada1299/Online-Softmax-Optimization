"""
NumPy and PyTorch Softmax Benchmarks
Compare against CUDA implementation

Usage:
    python compare_pytorch.py <batch_size> <vocab_size> [topk]

Requirements:
    pip install numpy torch
"""

import numpy as np
import time
import argparse
import sys

def benchmark_numpy_softmax(x, warmup=5, iters=100):
    """NumPy softmax implementation"""
    # Warmup
    for _ in range(warmup):
        max_x = np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(x - max_x)
        result = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    # Benchmark
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        max_x = np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(x - max_x)
        result = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms
    
    return np.mean(times), np.std(times), result


def benchmark_numpy_softmax_topk(x, k, warmup=5, iters=100):
    """NumPy softmax + topk"""
    # Warmup
    for _ in range(warmup):
        max_x = np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(x - max_x)
        softmax = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        topk_indices = np.argpartition(softmax, -k, axis=-1)[:, -k:]
        # Sort within topk
        for i in range(len(softmax)):
            idx = topk_indices[i]
            sorted_idx = idx[np.argsort(softmax[i, idx])[::-1]]
            topk_indices[i] = sorted_idx
    
    # Benchmark
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        max_x = np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(x - max_x)
        softmax = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        topk_indices = np.argpartition(softmax, -k, axis=-1)[:, -k:]
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    return np.mean(times), np.std(times)


def benchmark_pytorch_softmax(x_np, device, warmup=5, iters=100):
    """PyTorch softmax benchmark"""
    import torch
    
    x = torch.from_numpy(x_np).to(device)
    
    # Warmup
    for _ in range(warmup):
        result = torch.softmax(x, dim=-1)
        if device == 'cuda':
            torch.cuda.synchronize()
    
    # Benchmark
    times = []
    for _ in range(iters):
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = torch.softmax(x, dim=-1)
        if device == 'cuda':
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    return np.mean(times), np.std(times), result.cpu().numpy()


def benchmark_pytorch_softmax_topk(x_np, k, device, warmup=5, iters=100):
    """PyTorch softmax + topk benchmark"""
    import torch
    
    x = torch.from_numpy(x_np).to(device)
    
    # Warmup
    for _ in range(warmup):
        softmax = torch.softmax(x, dim=-1)
        values, indices = torch.topk(softmax, k, dim=-1)
        if device == 'cuda':
            torch.cuda.synchronize()
    
    # Benchmark
    times = []
    for _ in range(iters):
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        softmax = torch.softmax(x, dim=-1)
        values, indices = torch.topk(softmax, k, dim=-1)
        if device == 'cuda':
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    return np.mean(times), np.std(times)


def benchmark_pytorch_fused_topk(x_np, k, device, warmup=5, iters=100):
    """PyTorch topk on logits then softmax (more efficient)"""
    import torch
    
    x = torch.from_numpy(x_np).to(device)
    
    # Warmup
    for _ in range(warmup):
        values, indices = torch.topk(x, k, dim=-1)
        softmax_values = torch.softmax(values, dim=-1)
        if device == 'cuda':
            torch.cuda.synchronize()
    
    # Benchmark
    times = []
    for _ in range(iters):
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        values, indices = torch.topk(x, k, dim=-1)
        softmax_values = torch.softmax(values, dim=-1)
        if device == 'cuda':
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)
    
    return np.mean(times), np.std(times)


def main():
    parser = argparse.ArgumentParser(description='NumPy/PyTorch Softmax Benchmark')
    parser.add_argument('batch_size', type=int, help='Batch size')
    parser.add_argument('vocab_size', type=int, help='Vocabulary size')
    parser.add_argument('--topk', type=int, default=0, help='Top-K value (0 for softmax only)')
    parser.add_argument('--warmup', type=int, default=10, help='Warmup iterations')
    parser.add_argument('--iters', type=int, default=100, help='Benchmark iterations')
    parser.add_argument('--fp16', action='store_true', help='Use FP16')
    
    args = parser.parse_args()
    
    B, V = args.batch_size, args.vocab_size
    K = args.topk
    
    print("=" * 60)
    print(f"NUMPY/PYTORCH BENCHMARK: Batch={B}, Vocab={V}")
    print("=" * 60)
    
    # Generate random data
    dtype = np.float16 if args.fp16 else np.float32
    x = np.random.randn(B, V).astype(dtype)
    total_bytes = x.nbytes * 2  # Input + output
    
    print(f"Data type: {dtype}")
    print(f"Memory: {total_bytes / 1e6:.2f} MB")
    print()
    
    # ==================== SOFTMAX BENCHMARKS ====================
    print("-" * 60)
    print("SOFTMAX BENCHMARKS")
    print("-" * 60)
    print(f"{'Implementation':<30} {'Time (ms)':>12} {'BW (GB/s)':>12}")
    print("-" * 60)
    
    # NumPy
    mean_time, std_time, _ = benchmark_numpy_softmax(x, args.warmup, args.iters)
    bw = (total_bytes / 1e9) / (mean_time / 1000)
    print(f"{'NumPy (CPU)':<30} {mean_time:>12.4f} {bw:>12.2f}")
    numpy_time = mean_time
    
    # PyTorch CPU
    try:
        import torch
        mean_time, std_time, _ = benchmark_pytorch_softmax(x, 'cpu', args.warmup, args.iters)
        bw = (total_bytes / 1e9) / (mean_time / 1000)
        speedup = numpy_time / mean_time
        print(f"{'PyTorch (CPU)':<30} {mean_time:>12.4f} {bw:>12.2f}")
        
        # PyTorch CUDA
        if torch.cuda.is_available():
            mean_time, std_time, _ = benchmark_pytorch_softmax(x, 'cuda', args.warmup, args.iters)
            bw = (total_bytes / 1e9) / (mean_time / 1000)
            speedup = numpy_time / mean_time
            print(f"{'PyTorch (CUDA)':<30} {mean_time:>12.4f} {bw:>12.2f}")
            pytorch_cuda_time = mean_time
        else:
            print("CUDA not available for PyTorch")
            pytorch_cuda_time = None
    except ImportError:
        print("PyTorch not installed. Install with: pip install torch")
        pytorch_cuda_time = None
    
    print("-" * 60)
    
    # ==================== TOPK BENCHMARKS ====================
    if K > 0:
        print()
        print("-" * 60)
        print(f"SOFTMAX + TOP-{K} BENCHMARKS")
        print("-" * 60)
        print(f"{'Implementation':<30} {'Time (ms)':>12} {'BW (GB/s)':>12}")
        print("-" * 60)
        
        # NumPy
        mean_time, std_time = benchmark_numpy_softmax_topk(x, K, args.warmup, args.iters)
        bw = (x.nbytes / 1e9) / (mean_time / 1000)
        print(f"{'NumPy (CPU)':<30} {mean_time:>12.4f} {bw:>12.2f}")
        numpy_topk_time = mean_time
        
        try:
            import torch
            # PyTorch CPU
            mean_time, std_time = benchmark_pytorch_softmax_topk(x, K, 'cpu', args.warmup, args.iters)
            bw = (x.nbytes / 1e9) / (mean_time / 1000)
            print(f"{'PyTorch Softmax+TopK (CPU)':<30} {mean_time:>12.4f} {bw:>12.2f}")
            
            if torch.cuda.is_available():
                # PyTorch CUDA - Softmax then TopK
                mean_time, std_time = benchmark_pytorch_softmax_topk(x, K, 'cuda', args.warmup, args.iters)
                bw = (x.nbytes / 1e9) / (mean_time / 1000)
                print(f"{'PyTorch Softmax+TopK (CUDA)':<30} {mean_time:>12.4f} {bw:>12.2f}")
                
                # PyTorch CUDA - TopK then Softmax (more efficient)
                mean_time, std_time = benchmark_pytorch_fused_topk(x, K, 'cuda', args.warmup, args.iters)
                bw = (x.nbytes / 1e9) / (mean_time / 1000)
                print(f"{'PyTorch TopK+Softmax (CUDA)':<30} {mean_time:>12.4f} {bw:>12.2f}")
        except ImportError:
            pass
        
        print("-" * 60)
    
    # ==================== COMPARISON SUMMARY ====================
    print()
    print("=" * 60)
    print("COMPARE WITH YOUR CUDA IMPLEMENTATION")
    print("=" * 60)
    print()
    print("Run your CUDA benchmark with the same parameters:")
    print(f"  build\\custom_test.exe {B} {V}" + (f" {K}" if K > 0 else ""))
    print()
    print("Then compare the times above with your CUDA results.")
    print()
    if pytorch_cuda_time:
        print(f"PyTorch CUDA softmax time: {pytorch_cuda_time:.4f} ms")
        print("Your optimized CUDA kernel should be faster than this!")
    print("=" * 60)


if __name__ == '__main__':
    main()
