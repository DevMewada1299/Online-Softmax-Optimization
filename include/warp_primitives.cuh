#ifndef WARP_PRIMITIVES_CUH
#define WARP_PRIMITIVES_CUH

#include "common.cuh"

// =============================================================================
// IMPROVEMENT #1: Warp-Level Shuffle Primitives
// 
// The original paper used CUB for reductions, which internally uses shared 
// memory. Modern GPUs have warp shuffle instructions that enable direct
// register-to-register communication within a warp, avoiding shared memory
// entirely for intra-warp operations.
//
// Benefits:
// - No shared memory bank conflicts
// - No synchronization needed within a warp
// - Lower latency than shared memory access
// - Frees up shared memory for other uses
// =============================================================================

// =============================================================================
// Basic Warp Reductions
// =============================================================================

// Warp-level max reduction using shuffle down
__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;  // Result is valid only in lane 0
}

// Warp-level sum reduction using shuffle down
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;  // Result is valid only in lane 0
}

// Broadcast value from lane 0 to all lanes in warp
__device__ __forceinline__ float warp_broadcast(float val, int src_lane = 0) {
    return __shfl_sync(0xffffffff, val, src_lane);
}

// =============================================================================
// Online Softmax Pair Reduction
// This is the key operation from the paper: reducing (max, sum) pairs
// while maintaining the online property
// =============================================================================

struct OnlineSoftmaxPair {
    float m;  // Running max
    float d;  // Running sum of exp(x_i - m)
};

// Combine two online softmax pairs
__device__ __forceinline__ OnlineSoftmaxPair combine_pairs(
    OnlineSoftmaxPair a, OnlineSoftmaxPair b
) {
    float new_max = fmaxf(a.m, b.m);
    float new_sum = a.d * expf(a.m - new_max) + b.d * expf(b.m - new_max);
    return {new_max, new_sum};
}

// Warp-level reduction for online softmax pairs
__device__ __forceinline__ OnlineSoftmaxPair warp_reduce_online_pair(
    OnlineSoftmaxPair pair
) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other_m = __shfl_down_sync(0xffffffff, pair.m, offset);
        float other_d = __shfl_down_sync(0xffffffff, pair.d, offset);
        
        float new_max = fmaxf(pair.m, other_m);
        pair.d = pair.d * expf(pair.m - new_max) + other_d * expf(other_m - new_max);
        pair.m = new_max;
    }
    return pair;  // Valid in lane 0
}

// Broadcast pair from lane 0
__device__ __forceinline__ OnlineSoftmaxPair warp_broadcast_pair(
    OnlineSoftmaxPair pair, int src_lane = 0
) {
    pair.m = __shfl_sync(0xffffffff, pair.m, src_lane);
    pair.d = __shfl_sync(0xffffffff, pair.d, src_lane);
    return pair;
}

// =============================================================================
// Block-Level Reductions Using Warp Primitives
// Combines warp shuffle (intra-warp) with minimal shared memory (inter-warp)
// =============================================================================

// Block reduce max: warp shuffle + shared memory for warp results only
template<int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_max(float val) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0, "Block size must be multiple of warp size");
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    
    __shared__ float warp_maxes[NUM_WARPS];
    
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    
    // Intra-warp reduction (no shared memory needed)
    float warp_max = warp_reduce_max(val);
    
    // Write warp results to shared memory
    if (lane == 0) {
        warp_maxes[warp_id] = warp_max;
    }
    __syncthreads();
    
    // Final reduction in first warp
    float final_max = -FLT_MAX;
    if (warp_id == 0 && lane < NUM_WARPS) {
        final_max = warp_maxes[lane];
    }
    
    if (warp_id == 0) {
        final_max = warp_reduce_max(final_max);
    }
    
    // Broadcast to all threads
    if (lane == 0 && warp_id == 0) {
        warp_maxes[0] = final_max;
    }
    __syncthreads();
    
    return warp_maxes[0];
}

// Block reduce sum
template<int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_sum(float val) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0, "Block size must be multiple of warp size");
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    
    __shared__ float warp_sums[NUM_WARPS];
    
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    
    float warp_sum = warp_reduce_sum(val);
    
    if (lane == 0) {
        warp_sums[warp_id] = warp_sum;
    }
    __syncthreads();
    
    float final_sum = 0.0f;
    if (warp_id == 0 && lane < NUM_WARPS) {
        final_sum = warp_sums[lane];
    }
    
    if (warp_id == 0) {
        final_sum = warp_reduce_sum(final_sum);
    }
    
    if (lane == 0 && warp_id == 0) {
        warp_sums[0] = final_sum;
    }
    __syncthreads();
    
    return warp_sums[0];
}

// Block reduce online softmax pair
template<int BLOCK_SIZE>
__device__ __forceinline__ OnlineSoftmaxPair block_reduce_online_pair(
    OnlineSoftmaxPair pair
) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0, "Block size must be multiple of warp size");
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    
    __shared__ float warp_maxes[NUM_WARPS];
    __shared__ float warp_sums[NUM_WARPS];
    
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    
    // Intra-warp reduction
    OnlineSoftmaxPair warp_result = warp_reduce_online_pair(pair);
    
    // Write warp results
    if (lane == 0) {
        warp_maxes[warp_id] = warp_result.m;
        warp_sums[warp_id] = warp_result.d;
    }
    __syncthreads();
    
    // Final reduction in first warp
    OnlineSoftmaxPair final_pair = {-FLT_MAX, 0.0f};
    if (warp_id == 0 && lane < NUM_WARPS) {
        final_pair.m = warp_maxes[lane];
        final_pair.d = warp_sums[lane];
    }
    
    if (warp_id == 0) {
        final_pair = warp_reduce_online_pair(final_pair);
    }
    
    // Broadcast result
    if (lane == 0 && warp_id == 0) {
        warp_maxes[0] = final_pair.m;
        warp_sums[0] = final_pair.d;
    }
    __syncthreads();
    
    return {warp_maxes[0], warp_sums[0]};
}

// =============================================================================
// Online Softmax Kernel Using Warp Primitives
// =============================================================================

template<int BLOCK_SIZE = 256>
__global__ void online_softmax_warp_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int V
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    const float* x = input + bid * V;
    float* y = output + bid * V;
    
    // Thread-local online accumulation
    OnlineSoftmaxPair local_pair = {-FLT_MAX, 0.0f};
    
    for (int i = tid; i < V; i += BLOCK_SIZE) {
        float xi = x[i];
        float new_max = fmaxf(local_pair.m, xi);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(xi - new_max);
        local_pair.m = new_max;
    }
    
    // Block reduction using warp primitives
    OnlineSoftmaxPair global_pair = block_reduce_online_pair<BLOCK_SIZE>(local_pair);
    
    // Write output
    float m = global_pair.m;
    float d = global_pair.d;
    
    for (int i = tid; i < V; i += BLOCK_SIZE) {
        y[i] = expf(x[i] - m) / d;
    }
}

// =============================================================================
// Online Softmax + TopK with Warp Primitives
// =============================================================================

template<int K, int BLOCK_SIZE = 256>
__global__ void online_softmax_topk_warp_kernel(
    const float* __restrict__ input,
    float* __restrict__ topk_values,
    int* __restrict__ topk_indices,
    int V
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warp_id = tid / WARP_SIZE;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    
    const float* x = input + bid * V;
    float* out_vals = topk_values + bid * K;
    int* out_idxs = topk_indices + bid * K;
    
    // Thread-local state
    OnlineSoftmaxPair local_pair = {-FLT_MAX, 0.0f};
    
    // Thread-local top-k buffer
    float local_topk_vals[K + 1];
    int local_topk_idxs[K + 1];
    
    #pragma unroll
    for (int i = 0; i <= K; ++i) {
        local_topk_vals[i] = -FLT_MAX;
        local_topk_idxs[i] = -1;
    }
    
    // Single pass: online normalizer + top-k tracking
    for (int i = tid; i < V; i += BLOCK_SIZE) {
        float xi = x[i];
        
        // Update online pair
        float new_max = fmaxf(local_pair.m, xi);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(xi - new_max);
        local_pair.m = new_max;
        
        // Update local top-k
        if (xi > local_topk_vals[K - 1]) {
            local_topk_vals[K] = xi;
            local_topk_idxs[K] = i;
            
            #pragma unroll
            for (int j = K - 1; j >= 0; --j) {
                if (local_topk_vals[j] < local_topk_vals[j + 1]) {
                    float tmp_v = local_topk_vals[j];
                    int tmp_i = local_topk_idxs[j];
                    local_topk_vals[j] = local_topk_vals[j + 1];
                    local_topk_idxs[j] = local_topk_idxs[j + 1];
                    local_topk_vals[j + 1] = tmp_v;
                    local_topk_idxs[j + 1] = tmp_i;
                } else {
                    break;
                }
            }
        }
    }
    
    // Block reduction for online pair using warp primitives
    OnlineSoftmaxPair global_pair = block_reduce_online_pair<BLOCK_SIZE>(local_pair);
    
    // Merge top-k across block
    __shared__ float s_topk_vals[NUM_WARPS * K];
    __shared__ int s_topk_idxs[NUM_WARPS * K];
    
    // First, warp-level merge (each warp reduces its threads' top-k)
    // For simplicity, we use shared memory for the full block merge
    __shared__ float block_topk_vals[BLOCK_SIZE * K];
    __shared__ int block_topk_idxs[BLOCK_SIZE * K];
    
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        block_topk_vals[tid * K + i] = local_topk_vals[i];
        block_topk_idxs[tid * K + i] = local_topk_idxs[i];
    }
    __syncthreads();
    
    // Tree reduction for top-k (same as baseline, but now we have better normalizer)
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float merged_vals[2 * K];
            int merged_idxs[2 * K];
            
            #pragma unroll
            for (int i = 0; i < K; ++i) {
                merged_vals[i] = block_topk_vals[tid * K + i];
                merged_idxs[i] = block_topk_idxs[tid * K + i];
                merged_vals[K + i] = block_topk_vals[(tid + stride) * K + i];
                merged_idxs[K + i] = block_topk_idxs[(tid + stride) * K + i];
            }
            
            // Selection sort top K from 2K
            for (int i = 0; i < K; ++i) {
                int max_idx = i;
                for (int j = i + 1; j < 2 * K; ++j) {
                    if (merged_vals[j] > merged_vals[max_idx]) {
                        max_idx = j;
                    }
                }
                if (max_idx != i) {
                    float tmp_v = merged_vals[i];
                    int tmp_i = merged_idxs[i];
                    merged_vals[i] = merged_vals[max_idx];
                    merged_idxs[i] = merged_idxs[max_idx];
                    merged_vals[max_idx] = tmp_v;
                    merged_idxs[max_idx] = tmp_i;
                }
            }
            
            #pragma unroll
            for (int i = 0; i < K; ++i) {
                block_topk_vals[tid * K + i] = merged_vals[i];
                block_topk_idxs[tid * K + i] = merged_idxs[i];
            }
        }
        __syncthreads();
    }
    
    // Write final results
    if (tid < K) {
        float logit = block_topk_vals[tid];
        out_vals[tid] = expf(logit - global_pair.m) / global_pair.d;
        out_idxs[tid] = block_topk_idxs[tid];
    }
}

// =============================================================================
// Launch Wrappers
// =============================================================================

template<int BLOCK_SIZE = 256>
inline void launch_online_softmax_warp(
    const float* input, float* output,
    int batch_size, int V, cudaStream_t stream = 0
) {
    dim3 grid(batch_size);
    dim3 block(BLOCK_SIZE);
    online_softmax_warp_kernel<BLOCK_SIZE><<<grid, block, 0, stream>>>(input, output, V);
}

template<int K, int BLOCK_SIZE = 256>
inline void launch_online_softmax_topk_warp(
    const float* input, float* topk_values, int* topk_indices,
    int batch_size, int V, cudaStream_t stream = 0
) {
    dim3 grid(batch_size);
    dim3 block(BLOCK_SIZE);
    online_softmax_topk_warp_kernel<K, BLOCK_SIZE><<<grid, block, 0, stream>>>(
        input, topk_values, topk_indices, V);
}

#endif // WARP_PRIMITIVES_CUH
