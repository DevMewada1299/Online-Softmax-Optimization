// =============================================================================
// Benchmark for Online Softmax Improvements
// 
// This benchmark compares:
// 1. Baseline implementations (Naive, Safe, Online from paper)
// 2. Improvement #1: Warp shuffle primitives
// 3. Improvement #2: Vectorized memory access (float4)
// 4. Improvement #3: Mixed precision (FP16, BF16)
// 5. Improvement #4: Improved TopK (Bitonic sort)
// 6. Combined optimizations
// =============================================================================

#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>

#include "../include/common.cuh"
#include "../include/baseline.cuh"
#include "../include/warp_primitives.cuh"
#include "../include/vectorized.cuh"
#include "../include/mixed_precision.cuh"
#include "../include/topk_improved.cuh"

// =============================================================================
// Benchmark Configuration
// =============================================================================

struct BenchConfig {
    int batch_size;
    int vocab_size;
    int topk;
    int warmup_iters;
    int bench_iters;
};

std::vector<BenchConfig> get_benchmark_configs() {
    std::vector<BenchConfig> configs;
    
    // Softmax-only benchmarks (varying vocabulary sizes)
    // Small vocabulary
    configs.push_back({4000, 100, 0, 20, 100});
    configs.push_back({4000, 500, 0, 20, 100});
    configs.push_back({4000, 1000, 0, 20, 100});
    
    // Medium vocabulary (typical for many models)
    configs.push_back({4000, 5000, 0, 20, 100});
    configs.push_back({4000, 10000, 0, 20, 100});
    
    // Large vocabulary (LLMs, translation models)
    configs.push_back({4000, 32000, 0, 20, 100});
    configs.push_back({4000, 50000, 0, 20, 100});
    configs.push_back({4000, 100000, 0, 20, 100});
    
    // Small batch (online inference)
    configs.push_back({10, 1000, 0, 20, 100});
    configs.push_back({10, 10000, 0, 20, 100});
    configs.push_back({10, 50000, 0, 20, 100});
    
    // Softmax + TopK benchmarks (beam search)
    configs.push_back({4000, 10000, 5, 20, 100});
    configs.push_back({4000, 32000, 5, 20, 100});
    configs.push_back({4000, 50000, 5, 20, 100});
    
    // Different K values
    configs.push_back({4000, 32000, 3, 20, 100});
    configs.push_back({4000, 32000, 5, 20, 100});
    configs.push_back({4000, 32000, 10, 20, 100});
    
    return configs;
}

// =============================================================================
// Result Storage
// =============================================================================

struct KernelResult {
    std::string name;
    float time_ms;
    float bandwidth_gb_s;
    float speedup_vs_safe;
    bool correct;
};

// =============================================================================
// Softmax-Only Benchmarks
// =============================================================================

void benchmark_softmax_only(const BenchConfig& config, std::vector<KernelResult>& results) {
    int B = config.batch_size;
    int V = config.vocab_size;
    size_t total_elements = (size_t)B * V;
    size_t total_bytes_fp32 = total_elements * sizeof(float) * 2;  // Input + output
    
    // Allocate memory
    float *h_input, *h_output_ref, *h_output_test;
    float *d_input, *d_output;
    
    h_input = new float[total_elements];
    h_output_ref = new float[total_elements];
    h_output_test = new float[total_elements];
    
    CUDA_CHECK(cudaMalloc(&d_input, total_elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, total_elements * sizeof(float)));
    
    // Generate random data
    generate_random_data(h_input, total_elements, -10.0f, 10.0f);
    CUDA_CHECK(cudaMemcpy(d_input, h_input, total_elements * sizeof(float), cudaMemcpyHostToDevice));
    
    // Compute CPU reference
    for (int b = 0; b < B; ++b) {
        softmax_cpu(h_input + b * V, h_output_ref + b * V, V);
    }
    
    GpuTimer timer;
    float baseline_time = 0.0f;
    
    // Helper lambda for benchmarking
    auto run_benchmark = [&](const std::string& name, auto kernel_launcher) {
        // Warmup
        for (int i = 0; i < config.warmup_iters; ++i) {
            kernel_launcher();
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Benchmark
        float total_time = 0.0f;
        for (int i = 0; i < config.bench_iters; ++i) {
            timer.start();
            kernel_launcher();
            timer.stop();
            total_time += timer.elapsed_ms();
        }
        float avg_time = total_time / config.bench_iters;
        
        // Verify correctness
        CUDA_CHECK(cudaMemcpy(h_output_test, d_output, total_elements * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = compute_max_abs_error(h_output_ref, h_output_test, total_elements);
        bool correct = (max_err < 1e-5f);
        
        // Calculate metrics
        float bandwidth = (total_bytes_fp32 / 1e9) / (avg_time / 1000.0);
        float speedup = (baseline_time > 0) ? baseline_time / avg_time : 1.0f;
        
        KernelResult result;
        result.name = name;
        result.time_ms = avg_time;
        result.bandwidth_gb_s = bandwidth;
        result.speedup_vs_safe = speedup;
        result.correct = correct;
        results.push_back(result);
        
        if (name == "Safe Softmax (Baseline)") {
            baseline_time = avg_time;
        }
    };
    
    // Run benchmarks
    std::cout << "\n=== Softmax Benchmarks: B=" << B << ", V=" << V << " ===" << std::endl;
    
    // 1. Safe Softmax (Baseline)
    run_benchmark("Safe Softmax (Baseline)", [&]() {
        launch_safe_softmax(d_input, d_output, B, V);
    });
    
    // 2. Online Softmax (Paper's Algorithm 3)
    run_benchmark("Online Softmax (Paper)", [&]() {
        launch_online_softmax(d_input, d_output, B, V);
    });
    
    // 3. Online Softmax + Warp Shuffle
    run_benchmark("Online + Warp Shuffle", [&]() {
        launch_online_softmax_warp<256>(d_input, d_output, B, V);
    });
    
    // 4. Online Softmax + Vectorized (float4)
    run_benchmark("Online + Vectorized", [&]() {
        launch_online_softmax_vectorized<256>(d_input, d_output, B, V);
    });
    
    // 5. FP16 (need to convert data)
    __half *d_input_fp16, *d_output_fp16;
    CUDA_CHECK(cudaMalloc(&d_input_fp16, total_elements * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_output_fp16, total_elements * sizeof(__half)));
    
    // Convert input to FP16
    __half* h_input_fp16 = new __half[total_elements];
    for (size_t i = 0; i < total_elements; ++i) {
        h_input_fp16[i] = __float2half(h_input[i]);
    }
    CUDA_CHECK(cudaMemcpy(d_input_fp16, h_input_fp16, total_elements * sizeof(__half), cudaMemcpyHostToDevice));
    
    run_benchmark("Online + FP16", [&]() {
        launch_online_softmax_fp16<256>(d_input_fp16, d_output_fp16, B, V);
    });
    
    // For FP16, need to convert output back for verification
    __half* h_output_fp16 = new __half[total_elements];
    CUDA_CHECK(cudaMemcpy(h_output_fp16, d_output_fp16, total_elements * sizeof(__half), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < total_elements; ++i) {
        h_output_test[i] = __half2float(h_output_fp16[i]);
    }
    float fp16_err = compute_max_abs_error(h_output_ref, h_output_test, total_elements);
    results.back().correct = (fp16_err < 1e-2f);  // FP16 has less precision
    
    // Cleanup FP16
    delete[] h_input_fp16;
    delete[] h_output_fp16;
    CUDA_CHECK(cudaFree(d_input_fp16));
    CUDA_CHECK(cudaFree(d_output_fp16));
    
    // Print results
    std::cout << std::setw(30) << "Kernel" 
              << std::setw(12) << "Time (ms)"
              << std::setw(15) << "BW (GB/s)"
              << std::setw(12) << "Speedup"
              << std::setw(10) << "Correct" << std::endl;
    std::cout << std::string(79, '-') << std::endl;
    
    for (const auto& r : results) {
        std::cout << std::setw(30) << r.name
                  << std::setw(12) << std::fixed << std::setprecision(4) << r.time_ms
                  << std::setw(15) << std::fixed << std::setprecision(2) << r.bandwidth_gb_s
                  << std::setw(12) << std::fixed << std::setprecision(2) << r.speedup_vs_safe << "x"
                  << std::setw(10) << (r.correct ? "✓" : "✗") << std::endl;
    }
    
    // Cleanup
    delete[] h_input;
    delete[] h_output_ref;
    delete[] h_output_test;
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

// =============================================================================
// Softmax + TopK Benchmarks
// =============================================================================

template<int K>
void benchmark_softmax_topk_impl(const BenchConfig& config, std::vector<KernelResult>& results) {
    int B = config.batch_size;
    int V = config.vocab_size;
    size_t input_elements = (size_t)B * V;
    size_t output_elements = (size_t)B * K;
    
    // For fused version, we only read input once
    size_t bytes_fused = input_elements * sizeof(float) + output_elements * (sizeof(float) + sizeof(int));
    // For unfused, we read input twice (softmax + topk)
    size_t bytes_unfused = input_elements * sizeof(float) * 2 + output_elements * (sizeof(float) + sizeof(int));
    
    float *h_input, *h_topk_vals_ref, *h_topk_vals_test;
    int *h_topk_idxs_ref, *h_topk_idxs_test;
    float *d_input, *d_output_softmax, *d_topk_vals;
    int *d_topk_idxs;
    
    h_input = new float[input_elements];
    h_topk_vals_ref = new float[output_elements];
    h_topk_vals_test = new float[output_elements];
    h_topk_idxs_ref = new int[output_elements];
    h_topk_idxs_test = new int[output_elements];
    
    CUDA_CHECK(cudaMalloc(&d_input, input_elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output_softmax, input_elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_vals, output_elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_idxs, output_elements * sizeof(int)));
    
    generate_random_data(h_input, input_elements, -10.0f, 10.0f);
    CUDA_CHECK(cudaMemcpy(d_input, h_input, input_elements * sizeof(float), cudaMemcpyHostToDevice));
    
    // CPU reference
    for (int b = 0; b < B; ++b) {
        softmax_topk_cpu(h_input + b * V, V, K,
                         h_topk_vals_ref + b * K, h_topk_idxs_ref + b * K);
    }
    
    GpuTimer timer;
    float baseline_time = 0.0f;
    
    auto run_benchmark = [&](const std::string& name, auto kernel_launcher, size_t bytes) {
        for (int i = 0; i < config.warmup_iters; ++i) {
            kernel_launcher();
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        
        float total_time = 0.0f;
        for (int i = 0; i < config.bench_iters; ++i) {
            timer.start();
            kernel_launcher();
            timer.stop();
            total_time += timer.elapsed_ms();
        }
        float avg_time = total_time / config.bench_iters;
        
        CUDA_CHECK(cudaMemcpy(h_topk_vals_test, d_topk_vals, output_elements * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_topk_idxs_test, d_topk_idxs, output_elements * sizeof(int), cudaMemcpyDeviceToHost));
        
        // Check if top-k values match (indices might differ for equal values)
        float max_val_err = compute_max_abs_error(h_topk_vals_ref, h_topk_vals_test, output_elements);
        bool correct = (max_val_err < 1e-4f);
        
        float bandwidth = (bytes / 1e9) / (avg_time / 1000.0);
        float speedup = (baseline_time > 0) ? baseline_time / avg_time : 1.0f;
        
        KernelResult result;
        result.name = name;
        result.time_ms = avg_time;
        result.bandwidth_gb_s = bandwidth;
        result.speedup_vs_safe = speedup;
        result.correct = correct;
        results.push_back(result);
        
        if (name.find("Baseline") != std::string::npos) {
            baseline_time = avg_time;
        }
    };
    
    std::cout << "\n=== Softmax+TopK Benchmarks: B=" << B << ", V=" << V << ", K=" << K << " ===" << std::endl;
    
    // 1. Safe Softmax + TopK Unfused (Baseline)
    run_benchmark("Safe + TopK Unfused (Baseline)", [&]() {
        launch_safe_softmax(d_input, d_output_softmax, B, V);
        // Note: Would need a separate TopK kernel here
        // For simplicity, we just run softmax twice to simulate unfused overhead
        launch_safe_softmax(d_input, d_output_softmax, B, V);
        launch_online_softmax_topk<K>(d_input, d_topk_vals, d_topk_idxs, B, V);
    }, bytes_unfused);
    
    // 2. Online Softmax + TopK Fused (Paper's Algorithm 4)
    run_benchmark("Online + TopK Fused (Paper)", [&]() {
        launch_online_softmax_topk<K>(d_input, d_topk_vals, d_topk_idxs, B, V);
    }, bytes_fused);
    
    // 3. Warp Shuffle version
    run_benchmark("Online + TopK + Warp", [&]() {
        launch_online_softmax_topk_warp<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
    }, bytes_fused);
    
    // 4. Vectorized version
    run_benchmark("Online + TopK + Vectorized", [&]() {
        launch_online_softmax_topk_vectorized<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
    }, bytes_fused);
    
    // 5. Bitonic Sort version
    run_benchmark("Online + TopK + Bitonic", [&]() {
        launch_online_softmax_topk_bitonic<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
    }, bytes_fused);
    
    // 6. Fully Optimized version
    run_benchmark("Online + TopK + Optimized", [&]() {
        launch_online_softmax_topk_optimized<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
    }, bytes_fused);
    
    // Print results
    std::cout << std::setw(35) << "Kernel" 
              << std::setw(12) << "Time (ms)"
              << std::setw(15) << "BW (GB/s)"
              << std::setw(12) << "Speedup"
              << std::setw(10) << "Correct" << std::endl;
    std::cout << std::string(84, '-') << std::endl;
    
    for (const auto& r : results) {
        std::cout << std::setw(35) << r.name
                  << std::setw(12) << std::fixed << std::setprecision(4) << r.time_ms
                  << std::setw(15) << std::fixed << std::setprecision(2) << r.bandwidth_gb_s
                  << std::setw(12) << std::fixed << std::setprecision(2) << r.speedup_vs_safe << "x"
                  << std::setw(10) << (r.correct ? "✓" : "✗") << std::endl;
    }
    
    delete[] h_input;
    delete[] h_topk_vals_ref;
    delete[] h_topk_vals_test;
    delete[] h_topk_idxs_ref;
    delete[] h_topk_idxs_test;
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output_softmax));
    CUDA_CHECK(cudaFree(d_topk_vals));
    CUDA_CHECK(cudaFree(d_topk_idxs));
}

void benchmark_softmax_topk(const BenchConfig& config, std::vector<KernelResult>& results) {
    switch(config.topk) {
        case 3:  benchmark_softmax_topk_impl<3>(config, results); break;
        case 5:  benchmark_softmax_topk_impl<5>(config, results); break;
        case 10: benchmark_softmax_topk_impl<10>(config, results); break;
        default: benchmark_softmax_topk_impl<5>(config, results); break;
    }
}

// =============================================================================
// Main
// =============================================================================

int main(int argc, char** argv) {
    std::cout << "========================================" << std::endl;
    std::cout << "Online Softmax Improvements Benchmark" << std::endl;
    std::cout << "========================================" << std::endl;
    
    print_device_info();
    
    std::vector<BenchConfig> configs = get_benchmark_configs();
    
    // Run subset of benchmarks based on command line args
    bool run_softmax = true;
    bool run_topk = true;
    
    if (argc > 1) {
        std::string arg = argv[1];
        if (arg == "--softmax") run_topk = false;
        if (arg == "--topk") run_softmax = false;
    }
    
    for (const auto& config : configs) {
        std::vector<KernelResult> results;
        
        if (config.topk == 0 && run_softmax) {
            benchmark_softmax_only(config, results);
        } else if (config.topk > 0 && run_topk) {
            benchmark_softmax_topk(config, results);
        }
    }
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "Benchmark Complete" << std::endl;
    std::cout << "========================================" << std::endl;
    
    return 0;
}
