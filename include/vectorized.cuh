#ifndef VECTORIZED_CUH
#define VECTORIZED_CUH

#include "common.cuh"
#include "warp_primitives.cuh"

// =============================================================================
// IMPROVEMENT #2: Vectorized Memory Access
//
// The original paper loads one float at a time. Using float4 (128-bit loads)
// provides several benefits:
// - 4x fewer memory transactions
// - Better memory coalescing
// - Higher bandwidth utilization
// - Better L2 cache line usage (32B float4 aligns with cache lines)
//
// On RTX 3060 with 360 GB/s bandwidth, this is crucial for memory-bound kernels.
// =============================================================================

// =============================================================================
// Helper Functions for float4 Operations
// =============================================================================

// Convert float4 to array for easier processing
__device__ __forceinline__ void float4_to_array(float4 v, float* arr) {
    arr[0] = v.x;
    arr[1] = v.y;
    arr[2] = v.z;
    arr[3] = v.w;
}

// Process 4 values for online softmax update
__device__ __forceinline__ OnlineSoftmaxPair process_float4(
    float4 vals, OnlineSoftmaxPair current
) {
    float m = current.m;
    float d = current.d;
    
    // Process x
    float new_max = fmaxf(m, vals.x);
    d = d * expf(m - new_max) + expf(vals.x - new_max);
    m = new_max;
    
    // Process y
    new_max = fmaxf(m, vals.y);
    d = d * expf(m - new_max) + expf(vals.y - new_max);
    m = new_max;
    
    // Process z
    new_max = fmaxf(m, vals.z);
    d = d * expf(m - new_max) + expf(vals.z - new_max);
    m = new_max;
    
    // Process w
    new_max = fmaxf(m, vals.w);
    d = d * expf(m - new_max) + expf(vals.w - new_max);
    m = new_max;
    
    return {m, d};
}

// Compute softmax output for float4
__device__ __forceinline__ float4 softmax_float4(float4 input, float m, float d) {
    float inv_d = 1.0f / d;
    return make_float4(
        expf(input.x - m) * inv_d,
        expf(input.y - m) * inv_d,
        expf(input.z - m) * inv_d,
        expf(input.w - m) * inv_d
    );
}

// =============================================================================
// Vectorized Online Softmax Kernel
// Uses float4 loads/stores for memory bandwidth optimization
// =============================================================================

template<int BLOCK_SIZE = 256>
__global__ void online_softmax_vectorized_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int V
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    
    const float* x = input + bid * V;
    float* y = output + bid * V;
    
    // Reinterpret as float4 pointers for vectorized access
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* y4 = reinterpret_cast<float4*>(y);
    
    int V4 = V / 4;          // Number of float4 elements
    int V_remainder = V % 4;  // Elements that don't fit in float4
    
    OnlineSoftmaxPair local_pair = {-FLT_MAX, 0.0f};
    
    // Pass 1: Vectorized online accumulation
    for (int i = tid; i < V4; i += BLOCK_SIZE) {
        float4 vals = x4[i];
        local_pair = process_float4(vals, local_pair);
    }
    
    // Handle remainder elements (not aligned to float4)
    int remainder_start = V4 * 4;
    if (tid < V_remainder) {
        float xi = x[remainder_start + tid];
        float new_max = fmaxf(local_pair.m, xi);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(xi - new_max);
        local_pair.m = new_max;
    }
    
    // Block reduction using warp primitives
    OnlineSoftmaxPair global_pair = block_reduce_online_pair<BLOCK_SIZE>(local_pair);
    
    float m = global_pair.m;
    float d = global_pair.d;
    
    // Pass 2: Vectorized output computation
    for (int i = tid; i < V4; i += BLOCK_SIZE) {
        float4 vals = x4[i];
        y4[i] = softmax_float4(vals, m, d);
    }
    
    // Handle remainder
    if (tid < V_remainder) {
        int idx = remainder_start + tid;
        y[idx] = expf(x[idx] - m) / d;
    }
}

// =============================================================================
// Vectorized Online Softmax + TopK
// =============================================================================

template<int K>
__device__ __forceinline__ void update_topk_from_float4(
    float4 vals, int base_idx,
    float* topk_vals, int* topk_idxs
) {
    float arr[4] = {vals.x, vals.y, vals.z, vals.w};
    
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float val = arr[i];
        int idx = base_idx + i;
        
        if (val > topk_vals[K - 1]) {
            topk_vals[K] = val;
            topk_idxs[K] = idx;
            
            #pragma unroll
            for (int j = K - 1; j >= 0; --j) {
                if (topk_vals[j] < topk_vals[j + 1]) {
                    float tmp_v = topk_vals[j];
                    int tmp_i = topk_idxs[j];
                    topk_vals[j] = topk_vals[j + 1];
                    topk_idxs[j] = topk_idxs[j + 1];
                    topk_vals[j + 1] = tmp_v;
                    topk_idxs[j + 1] = tmp_i;
                } else {
                    break;
                }
            }
        }
    }
}

template<int K, int BLOCK_SIZE = 256>
__global__ void online_softmax_topk_vectorized_kernel(
    const float* __restrict__ input,
    float* __restrict__ topk_values,
    int* __restrict__ topk_indices,
    int V
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    
    const float* x = input + bid * V;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float* out_vals = topk_values + bid * K;
    int* out_idxs = topk_indices + bid * K;
    
    int V4 = V / 4;
    int V_remainder = V % 4;
    
    OnlineSoftmaxPair local_pair = {-FLT_MAX, 0.0f};
    
    float local_topk_vals[K + 1];
    int local_topk_idxs[K + 1];
    
    #pragma unroll
    for (int i = 0; i <= K; ++i) {
        local_topk_vals[i] = -FLT_MAX;
        local_topk_idxs[i] = -1;
    }
    
    // Vectorized pass
    for (int i = tid; i < V4; i += BLOCK_SIZE) {
        float4 vals = x4[i];
        
        // Update online pair
        local_pair = process_float4(vals, local_pair);
        
        // Update top-k
        update_topk_from_float4<K>(vals, i * 4, local_topk_vals, local_topk_idxs);
    }
    
    // Handle remainder
    int remainder_start = V4 * 4;
    for (int i = tid; i < V_remainder; i += BLOCK_SIZE) {
        int idx = remainder_start + i;
        float xi = x[idx];
        
        float new_max = fmaxf(local_pair.m, xi);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(xi - new_max);
        local_pair.m = new_max;
        
        if (xi > local_topk_vals[K - 1]) {
            local_topk_vals[K] = xi;
            local_topk_idxs[K] = idx;
            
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
    
    // Block reduction for online pair
    OnlineSoftmaxPair global_pair = block_reduce_online_pair<BLOCK_SIZE>(local_pair);
    
    // Merge top-k across block (same as warp primitives version)
    __shared__ float block_topk_vals[BLOCK_SIZE * K];
    __shared__ int block_topk_idxs[BLOCK_SIZE * K];
    
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        block_topk_vals[tid * K + i] = local_topk_vals[i];
        block_topk_idxs[tid * K + i] = local_topk_idxs[i];
    }
    __syncthreads();
    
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
inline void launch_online_softmax_vectorized(
    const float* input, float* output,
    int batch_size, int V, cudaStream_t stream = 0
) {
    dim3 grid(batch_size);
    dim3 block(BLOCK_SIZE);
    online_softmax_vectorized_kernel<BLOCK_SIZE><<<grid, block, 0, stream>>>(
        input, output, V);
}

template<int K, int BLOCK_SIZE = 256>
inline void launch_online_softmax_topk_vectorized(
    const float* input, float* topk_values, int* topk_indices,
    int batch_size, int V, cudaStream_t stream = 0
) {
    dim3 grid(batch_size);
    dim3 block(BLOCK_SIZE);
    online_softmax_topk_vectorized_kernel<K, BLOCK_SIZE><<<grid, block, 0, stream>>>(
        input, topk_values, topk_indices, V);
}

#endif // VECTORIZED_CUH
