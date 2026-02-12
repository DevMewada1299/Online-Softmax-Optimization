#ifndef COMMON_CUH
#define COMMON_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cfloat>
#include <chrono>
#include <vector>
#include <algorithm>
#include <random>

// =============================================================================
// Error Checking Macros
// =============================================================================

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_LAST()                                                      \
    do {                                                                       \
        cudaError_t err = cudaGetLastError();                                  \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// =============================================================================
// Constants
// =============================================================================

constexpr int WARP_SIZE = 32;
constexpr int MAX_BLOCK_SIZE = 1024;
constexpr int DEFAULT_BLOCK_SIZE = 256;

// =============================================================================
// GPU Timer Class using CUDA Events
// =============================================================================

class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    
    void start(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(start_, stream));
    }
    
    void stop(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(stop_, stream));
    }
    
    float elapsed_ms() {
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }
    
private:
    cudaEvent_t start_, stop_;
};

// =============================================================================
// Benchmarking Utilities
// =============================================================================

struct BenchmarkResult {
    float avg_time_ms;
    float min_time_ms;
    float max_time_ms;
    float std_dev_ms;
    float bandwidth_gb_s;
    float throughput_elements_per_sec;
};

template<typename KernelFunc, typename... Args>
BenchmarkResult benchmark_kernel(
    KernelFunc kernel,
    dim3 grid, dim3 block, size_t shared_mem,
    int warmup_iters, int bench_iters,
    size_t total_bytes, size_t total_elements,
    Args... args
) {
    GpuTimer timer;
    
    // Warmup
    for (int i = 0; i < warmup_iters; ++i) {
        kernel<<<grid, block, shared_mem>>>(args...);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Benchmark
    std::vector<float> times(bench_iters);
    for (int i = 0; i < bench_iters; ++i) {
        timer.start();
        kernel<<<grid, block, shared_mem>>>(args...);
        timer.stop();
        times[i] = timer.elapsed_ms();
    }
    
    // Compute statistics
    float sum = 0.0f, min_t = FLT_MAX, max_t = 0.0f;
    for (float t : times) {
        sum += t;
        min_t = std::min(min_t, t);
        max_t = std::max(max_t, t);
    }
    float avg = sum / bench_iters;
    
    float var_sum = 0.0f;
    for (float t : times) {
        var_sum += (t - avg) * (t - avg);
    }
    float std_dev = std::sqrt(var_sum / bench_iters);
    
    BenchmarkResult result;
    result.avg_time_ms = avg;
    result.min_time_ms = min_t;
    result.max_time_ms = max_t;
    result.std_dev_ms = std_dev;
    result.bandwidth_gb_s = (total_bytes / 1e9) / (avg / 1000.0);
    result.throughput_elements_per_sec = total_elements / (avg / 1000.0);
    
    return result;
}

// =============================================================================
// Data Generation Utilities
// =============================================================================

inline void generate_random_data(float* data, size_t n, float min_val = -10.0f, float max_val = 10.0f) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(min_val, max_val);
    
    for (size_t i = 0; i < n; ++i) {
        data[i] = dist(gen);
    }
}

inline void generate_random_data_half(__half* data, size_t n, float min_val = -10.0f, float max_val = 10.0f) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(min_val, max_val);
    
    for (size_t i = 0; i < n; ++i) {
        data[i] = __float2half(dist(gen));
    }
}

// =============================================================================
// Verification Utilities
// =============================================================================

inline float compute_max_abs_error(const float* a, const float* b, size_t n) {
    float max_err = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        max_err = std::max(max_err, std::abs(a[i] - b[i]));
    }
    return max_err;
}

inline float compute_relative_error(const float* ref, const float* test, size_t n) {
    float max_rel_err = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float abs_ref = std::abs(ref[i]);
        if (abs_ref > 1e-7f) {
            float rel_err = std::abs(ref[i] - test[i]) / abs_ref;
            max_rel_err = std::max(max_rel_err, rel_err);
        }
    }
    return max_rel_err;
}

// CPU reference implementation for verification
inline void softmax_cpu(const float* input, float* output, int V) {
    // Find max
    float max_val = input[0];
    for (int i = 1; i < V; ++i) {
        max_val = std::max(max_val, input[i]);
    }
    
    // Compute exp and sum
    float sum = 0.0f;
    for (int i = 0; i < V; ++i) {
        output[i] = std::exp(input[i] - max_val);
        sum += output[i];
    }
    
    // Normalize
    for (int i = 0; i < V; ++i) {
        output[i] /= sum;
    }
}

// CPU reference for softmax + topk
inline void softmax_topk_cpu(const float* input, int V, int K,
                              float* topk_values, int* topk_indices) {
    // First compute softmax
    std::vector<float> softmax_out(V);
    softmax_cpu(input, softmax_out.data(), V);
    
    // Then find top-k
    std::vector<std::pair<float, int>> pairs(V);
    for (int i = 0; i < V; ++i) {
        pairs[i] = {softmax_out[i], i};
    }
    std::partial_sort(pairs.begin(), pairs.begin() + K, pairs.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    
    for (int i = 0; i < K; ++i) {
        topk_values[i] = pairs[i].first;
        topk_indices[i] = pairs[i].second;
    }
}

// =============================================================================
// Device Query Utilities
// =============================================================================

inline void print_device_info() {
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    printf("=== Device Info ===\n");
    printf("Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("SMs: %d\n", prop.multiProcessorCount);
    printf("Max Threads/Block: %d\n", prop.maxThreadsPerBlock);
    printf("Max Threads/SM: %d\n", prop.maxThreadsPerMultiProcessor);
    printf("Shared Memory/Block: %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("Shared Memory/SM: %zu KB\n", prop.sharedMemPerMultiprocessor / 1024);
    printf("L2 Cache: %d KB\n", prop.l2CacheSize / 1024);
    printf("Memory Bus Width: %d bits\n", prop.memoryBusWidth);
    printf("===================\n\n");
}

#endif // COMMON_CUH
