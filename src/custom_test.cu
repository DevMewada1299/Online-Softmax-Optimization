// =============================================================================
// Custom Input Tester
// Usage: custom_test.exe <batch_size> <vocab_size> [topk]
// =============================================================================

#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <cstdio>

#include "../include/common.cuh"
#include "../include/baseline.cuh"
#include "../include/warp_primitives.cuh"
#include "../include/vectorized.cuh"
#include "../include/mixed_precision.cuh"
#include "../include/topk_improved.cuh"

void run_softmax_benchmark(int B, int V, int warmup, int iters) {
    size_t total_elements = (size_t)B * V;
    size_t total_bytes = total_elements * sizeof(float) * 2;  // Input + output
    
    // Allocate
    float *h_input = new float[total_elements];
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, total_elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, total_elements * sizeof(float)));
    
    // Generate random data
    generate_random_data(h_input, total_elements, -10.0f, 10.0f);
    CUDA_CHECK(cudaMemcpy(d_input, h_input, total_elements * sizeof(float), cudaMemcpyHostToDevice));
    
    GpuTimer timer;
    
    printf("\n");
    printf("============================================================\n");
    printf("SOFTMAX BENCHMARK: Batch=%d, Vocab=%d\n", B, V);
    printf("Total elements: %zu, Memory: %.2f MB\n", total_elements, total_bytes / 1e6);
    printf("============================================================\n");
    printf("%-30s %12s %12s %10s\n", "Kernel", "Time (ms)", "BW (GB/s)", "Speedup");
    printf("------------------------------------------------------------\n");
    
    float baseline_time = 0.0f;
    
    auto benchmark = [&](const char* name, auto launcher) {
        // Warmup
        for (int i = 0; i < warmup; ++i) launcher();
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Benchmark
        float total_time = 0.0f;
        for (int i = 0; i < iters; ++i) {
            timer.start();
            launcher();
            timer.stop();
            total_time += timer.elapsed_ms();
        }
        float avg_time = total_time / iters;
        float bandwidth = (total_bytes / 1e9) / (avg_time / 1000.0);
        float speedup = (baseline_time > 0) ? baseline_time / avg_time : 1.0f;
        
        if (baseline_time == 0.0f) baseline_time = avg_time;
        
        printf("%-30s %12.4f %12.2f %9.2fx\n", name, avg_time, bandwidth, speedup);
    };
    
    // Run benchmarks
    benchmark("Safe Softmax (Baseline)", [&]() {
        launch_safe_softmax(d_input, d_output, B, V);
    });
    
    benchmark("Online Softmax (Paper)", [&]() {
        launch_online_softmax(d_input, d_output, B, V);
    });
    
    benchmark("Online + Warp Shuffle", [&]() {
        launch_online_softmax_warp<256>(d_input, d_output, B, V);
    });
    
    benchmark("Online + Vectorized", [&]() {
        launch_online_softmax_vectorized<256>(d_input, d_output, B, V);
    });
    
    // FP16 benchmark
    __half *d_input_fp16, *d_output_fp16;
    CUDA_CHECK(cudaMalloc(&d_input_fp16, total_elements * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_output_fp16, total_elements * sizeof(__half)));
    
    __half* h_input_fp16 = new __half[total_elements];
    for (size_t i = 0; i < total_elements; ++i) {
        h_input_fp16[i] = __float2half(h_input[i]);
    }
    CUDA_CHECK(cudaMemcpy(d_input_fp16, h_input_fp16, total_elements * sizeof(__half), cudaMemcpyHostToDevice));
    
    benchmark("Online + FP16 (2x BW)", [&]() {
        launch_online_softmax_fp16<256>(d_input_fp16, d_output_fp16, B, V);
    });
    
    printf("============================================================\n");
    
    // Cleanup
    delete[] h_input;
    delete[] h_input_fp16;
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_input_fp16));
    CUDA_CHECK(cudaFree(d_output_fp16));
}

template<int K>
void run_topk_benchmark_impl(int B, int V, int warmup, int iters) {
    size_t input_elements = (size_t)B * V;
    size_t output_elements = (size_t)B * K;
    size_t input_bytes = input_elements * sizeof(float);
    
    float *h_input = new float[input_elements];
    float *d_input, *d_topk_vals;
    int *d_topk_idxs;
    
    CUDA_CHECK(cudaMalloc(&d_input, input_elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_vals, output_elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_idxs, output_elements * sizeof(int)));
    
    generate_random_data(h_input, input_elements, -10.0f, 10.0f);
    CUDA_CHECK(cudaMemcpy(d_input, h_input, input_elements * sizeof(float), cudaMemcpyHostToDevice));
    
    GpuTimer timer;
    
    printf("\n");
    printf("============================================================\n");
    printf("SOFTMAX+TOPK BENCHMARK: Batch=%d, Vocab=%d, K=%d\n", B, V, K);
    printf("============================================================\n");
    printf("%-35s %12s %12s %10s\n", "Kernel", "Time (ms)", "BW (GB/s)", "Speedup");
    printf("-------------------------------------------------------------\n");
    
    float baseline_time = 0.0f;
    
    auto benchmark = [&](const char* name, auto launcher) {
        for (int i = 0; i < warmup; ++i) launcher();
        CUDA_CHECK(cudaDeviceSynchronize());
        
        float total_time = 0.0f;
        for (int i = 0; i < iters; ++i) {
            timer.start();
            launcher();
            timer.stop();
            total_time += timer.elapsed_ms();
        }
        float avg_time = total_time / iters;
        float bandwidth = (input_bytes / 1e9) / (avg_time / 1000.0);
        float speedup = (baseline_time > 0) ? baseline_time / avg_time : 1.0f;
        
        if (baseline_time == 0.0f) baseline_time = avg_time;
        
        printf("%-35s %12.4f %12.2f %9.2fx\n", name, avg_time, bandwidth, speedup);
    };
    
    benchmark("Online + TopK (Paper)", [&]() {
        launch_online_softmax_topk<K>(d_input, d_topk_vals, d_topk_idxs, B, V);
    });
    
    benchmark("Online + TopK + Warp", [&]() {
        launch_online_softmax_topk_warp<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
    });
    
    benchmark("Online + TopK + Vectorized", [&]() {
        launch_online_softmax_topk_vectorized<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
    });
    
    benchmark("Online + TopK + Bitonic", [&]() {
        launch_online_softmax_topk_bitonic<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
    });
    
    benchmark("Online + TopK + Optimized", [&]() {
        launch_online_softmax_topk_optimized<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
    });
    
    printf("============================================================\n");
    
    delete[] h_input;
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_topk_vals));
    CUDA_CHECK(cudaFree(d_topk_idxs));
}

void run_topk_benchmark(int B, int V, int K, int warmup, int iters) {
    switch(K) {
        case 1:  run_topk_benchmark_impl<1>(B, V, warmup, iters); break;
        case 3:  run_topk_benchmark_impl<3>(B, V, warmup, iters); break;
        case 5:  run_topk_benchmark_impl<5>(B, V, warmup, iters); break;
        case 10: run_topk_benchmark_impl<10>(B, V, warmup, iters); break;
        default:
            printf("K=%d not supported. Use K=1,3,5,10\n", K);
            break;
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Usage: %s <batch_size> <vocab_size> [topk] [warmup] [iters]\n", argv[0]);
        printf("\nExamples:\n");
        printf("  %s 1000 32000           # Softmax only, B=1000, V=32000\n", argv[0]);
        printf("  %s 1000 32000 5         # Softmax+TopK, K=5\n", argv[0]);
        printf("  %s 1000 32000 5 20 100  # Custom warmup/iterations\n", argv[0]);
        printf("\nCommon configurations:\n");
        printf("  GPT-2:    %s 512 50257\n", argv[0]);
        printf("  LLaMA:    %s 512 32000\n", argv[0]);
        printf("  BERT:     %s 512 30522\n", argv[0]);
        return 1;
    }
    
    int B = atoi(argv[1]);
    int V = atoi(argv[2]);
    int K = (argc > 3) ? atoi(argv[3]) : 0;
    int warmup = (argc > 4) ? atoi(argv[4]) : 20;
    int iters = (argc > 5) ? atoi(argv[5]) : 100;
    
    print_device_info();
    
    // Run softmax benchmark
    run_softmax_benchmark(B, V, warmup, iters);
    
    // Run TopK benchmark if K specified
    if (K > 0) {
        run_topk_benchmark(B, V, K, warmup, iters);
    }
    
    return 0;
}
