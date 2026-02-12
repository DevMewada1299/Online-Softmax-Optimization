#ifndef TOPK_IMPROVED_CUH
#define TOPK_IMPROVED_CUH

#include "common.cuh"
#include "warp_primitives.cuh"

// =============================================================================
// IMPROVEMENT #4: Improved TopK Algorithms
//
// The original paper uses insertion sort for top-k maintenance, which has
// O(K) complexity per element. This degrades performance for K > 15.
//
// Improvements:
// 1. Bitonic Sort Network: Parallel-friendly, good for K ≤ 32
// 2. Warp-level TopK: Use warp shuffle for efficient merging
// 3. Threshold-based pruning: Skip elements below current Kth best
//
// Bitonic sort has O(log²K) parallel comparisons, much better than O(K) 
// insertion sort when K is larger.
// =============================================================================

// =============================================================================
// Bitonic Sort Network Primitives
// =============================================================================

// Bitonic compare-and-swap in descending order
__device__ __forceinline__ void bitonic_cas_desc(
    float& val_a, int& idx_a,
    float& val_b, int& idx_b,
    bool dir  // true = descending, false = ascending
) {
    bool swap = dir ? (val_a < val_b) : (val_a > val_b);
    if (swap) {
        float tmp_v = val_a;
        int tmp_i = idx_a;
        val_a = val_b;
        idx_a = idx_b;
        val_b = tmp_v;
        idx_b = tmp_i;
    }
}

// Bitonic merge for a sequence (used after bitonic sort steps)
template<int N>
__device__ __forceinline__ void bitonic_merge_desc(
    float* vals, int* idxs
) {
    #pragma unroll
    for (int size = N / 2; size > 0; size /= 2) {
        #pragma unroll
        for (int i = 0; i < N; i += 2 * size) {
            #pragma unroll
            for (int j = 0; j < size; ++j) {
                bitonic_cas_desc(vals[i + j], idxs[i + j],
                                 vals[i + j + size], idxs[i + j + size], true);
            }
        }
    }
}

// Full bitonic sort for small arrays (in descending order)
template<int N>
__device__ __forceinline__ void bitonic_sort_desc(
    float* vals, int* idxs
) {
    // Build bitonic sequence and merge
    #pragma unroll
    for (int size = 2; size <= N; size *= 2) {
        // Bitonic merge networks
        #pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2) {
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                int partner = i ^ stride;
                if (partner > i) {
                    // Determine sort direction based on position in bitonic sequence
                    bool dir = ((i / size) % 2 == 0);  // Alternating direction
                    bitonic_cas_desc(vals[i], idxs[i], vals[partner], idxs[partner], dir);
                }
            }
        }
    }
}

// Specialized bitonic sort for power-of-2 sizes commonly used in TopK
template<> __device__ __forceinline__ void bitonic_sort_desc<2>(float* v, int* i) {
    bitonic_cas_desc(v[0], i[0], v[1], i[1], true);
}

template<> __device__ __forceinline__ void bitonic_sort_desc<4>(float* v, int* i) {
    // Step 1: Sort pairs
    bitonic_cas_desc(v[0], i[0], v[1], i[1], true);
    bitonic_cas_desc(v[2], i[2], v[3], i[3], false);  // Opposite direction for bitonic
    // Step 2: Merge
    bitonic_cas_desc(v[0], i[0], v[2], i[2], true);
    bitonic_cas_desc(v[1], i[1], v[3], i[3], true);
    bitonic_cas_desc(v[0], i[0], v[1], i[1], true);
    bitonic_cas_desc(v[2], i[2], v[3], i[3], true);
}

template<> __device__ __forceinline__ void bitonic_sort_desc<8>(float* v, int* i) {
    // Full bitonic network for 8 elements
    // Stage 1: Sort pairs
    bitonic_cas_desc(v[0], i[0], v[1], i[1], true);
    bitonic_cas_desc(v[2], i[2], v[3], i[3], false);
    bitonic_cas_desc(v[4], i[4], v[5], i[5], true);
    bitonic_cas_desc(v[6], i[6], v[7], i[7], false);
    
    // Stage 2: Merge 4s
    bitonic_cas_desc(v[0], i[0], v[2], i[2], true);
    bitonic_cas_desc(v[1], i[1], v[3], i[3], true);
    bitonic_cas_desc(v[4], i[4], v[6], i[6], false);
    bitonic_cas_desc(v[5], i[5], v[7], i[7], false);
    
    bitonic_cas_desc(v[0], i[0], v[1], i[1], true);
    bitonic_cas_desc(v[2], i[2], v[3], i[3], true);
    bitonic_cas_desc(v[4], i[4], v[5], i[5], false);
    bitonic_cas_desc(v[6], i[6], v[7], i[7], false);
    
    // Stage 3: Merge 8s
    bitonic_cas_desc(v[0], i[0], v[4], i[4], true);
    bitonic_cas_desc(v[1], i[1], v[5], i[5], true);
    bitonic_cas_desc(v[2], i[2], v[6], i[6], true);
    bitonic_cas_desc(v[3], i[3], v[7], i[7], true);
    
    bitonic_cas_desc(v[0], i[0], v[2], i[2], true);
    bitonic_cas_desc(v[1], i[1], v[3], i[3], true);
    bitonic_cas_desc(v[4], i[4], v[6], i[6], true);
    bitonic_cas_desc(v[5], i[5], v[7], i[7], true);
    
    bitonic_cas_desc(v[0], i[0], v[1], i[1], true);
    bitonic_cas_desc(v[2], i[2], v[3], i[3], true);
    bitonic_cas_desc(v[4], i[4], v[5], i[5], true);
    bitonic_cas_desc(v[6], i[6], v[7], i[7], true);
}

// =============================================================================
// Improved TopK Merge: Merge two sorted top-K lists
// Uses bitonic merge instead of selection sort
// =============================================================================

template<int K>
__device__ __forceinline__ void merge_topk_bitonic(
    float* a_vals, int* a_idxs,  // First sorted top-K (will hold result)
    float* b_vals, int* b_idxs   // Second sorted top-K
) {
    // Combine into 2K array
    float combined_vals[2 * K];
    int combined_idxs[2 * K];
    
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        combined_vals[i] = a_vals[i];
        combined_idxs[i] = a_idxs[i];
        combined_vals[K + i] = b_vals[i];
        combined_idxs[K + i] = b_idxs[i];
    }
    
    // Bitonic sort the combined array
    bitonic_sort_desc<2 * K>(combined_vals, combined_idxs);
    
    // Take top K
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        a_vals[i] = combined_vals[i];
        a_idxs[i] = combined_idxs[i];
    }
}

// Specialized for common K values
template<>
__device__ __forceinline__ void merge_topk_bitonic<4>(
    float* a_vals, int* a_idxs,
    float* b_vals, int* b_idxs
) {
    float combined_vals[8];
    int combined_idxs[8];
    
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        combined_vals[i] = a_vals[i];
        combined_idxs[i] = a_idxs[i];
        combined_vals[4 + i] = b_vals[i];
        combined_idxs[4 + i] = b_idxs[i];
    }
    
    bitonic_sort_desc<8>(combined_vals, combined_idxs);
    
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a_vals[i] = combined_vals[i];
        a_idxs[i] = combined_idxs[i];
    }
}

// =============================================================================
// Threshold-based TopK: Skip elements below current Kth best
// =============================================================================

template<int K>
__device__ __forceinline__ void insert_topk_threshold(
    float value, int index,
    float* topk_vals, int* topk_idxs,
    float& threshold  // Current Kth best value (updated if changed)
) {
    if (value > threshold) {
        // Binary search for insertion position
        int pos = K;
        #pragma unroll
        for (int i = 0; i < K; ++i) {
            if (value > topk_vals[i]) {
                pos = i;
                break;
            }
        }
        
        // Shift elements
        if (pos < K) {
            #pragma unroll
            for (int i = K - 1; i > pos; --i) {
                topk_vals[i] = topk_vals[i - 1];
                topk_idxs[i] = topk_idxs[i - 1];
            }
            topk_vals[pos] = value;
            topk_idxs[pos] = index;
            
            // Update threshold
            threshold = topk_vals[K - 1];
        }
    }
}

// =============================================================================
// Warp-Level TopK Reduction
// Uses warp shuffle for efficient merging within a warp
// =============================================================================

template<int K>
__device__ __forceinline__ void warp_reduce_topk(
    float* vals, int* idxs  // Thread's local top-K
) {
    // Each thread has K values, we need to merge across warp
    // Use shuffle to exchange data between thread pairs
    
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        float other_vals[K];
        int other_idxs[K];
        
        #pragma unroll
        for (int i = 0; i < K; ++i) {
            other_vals[i] = __shfl_down_sync(0xffffffff, vals[i], offset);
            other_idxs[i] = __shfl_down_sync(0xffffffff, idxs[i], offset);
        }
        
        // Merge with received values
        merge_topk_bitonic<K>(vals, idxs, other_vals, other_idxs);
    }
}

// =============================================================================
// Improved Online Softmax + TopK Kernel with Bitonic Sort
// =============================================================================

template<int K, int BLOCK_SIZE = 256>
__global__ void online_softmax_topk_bitonic_kernel(
    const float* __restrict__ input,
    float* __restrict__ topk_values,
    int* __restrict__ topk_indices,
    int V
) {
    static_assert(K <= 16, "Bitonic TopK optimized for K <= 16");
    
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warp_id = tid / WARP_SIZE;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    
    const float* x = input + bid * V;
    float* out_vals = topk_values + bid * K;
    int* out_idxs = topk_indices + bid * K;
    
    OnlineSoftmaxPair local_pair = {-FLT_MAX, 0.0f};
    
    // Thread-local top-k with threshold
    float local_topk_vals[K];
    int local_topk_idxs[K];
    float threshold = -FLT_MAX;
    
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        local_topk_vals[i] = -FLT_MAX;
        local_topk_idxs[i] = -1;
    }
    
    // Single pass: online normalizer + top-k with threshold pruning
    for (int i = tid; i < V; i += BLOCK_SIZE) {
        float xi = x[i];
        
        // Update online pair
        float new_max = fmaxf(local_pair.m, xi);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(xi - new_max);
        local_pair.m = new_max;
        
        // Update local top-k with threshold
        insert_topk_threshold<K>(xi, i, local_topk_vals, local_topk_idxs, threshold);
    }
    
    // Block reduction for online pair
    OnlineSoftmaxPair global_pair = block_reduce_online_pair<BLOCK_SIZE>(local_pair);
    
    // Warp-level top-k reduction
    warp_reduce_topk<K>(local_topk_vals, local_topk_idxs);
    
    // Store warp results in shared memory
    __shared__ float warp_topk_vals[NUM_WARPS * K];
    __shared__ int warp_topk_idxs[NUM_WARPS * K];
    
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < K; ++i) {
            warp_topk_vals[warp_id * K + i] = local_topk_vals[i];
            warp_topk_idxs[warp_id * K + i] = local_topk_idxs[i];
        }
    }
    __syncthreads();
    
    // Final reduction across warps (done by first warp)
    if (warp_id == 0 && lane < NUM_WARPS) {
        float final_vals[K];
        int final_idxs[K];
        
        #pragma unroll
        for (int i = 0; i < K; ++i) {
            final_vals[i] = warp_topk_vals[lane * K + i];
            final_idxs[i] = warp_topk_idxs[lane * K + i];
        }
        
        // Reduce across the first warp (each lane has one warp's top-k)
        warp_reduce_topk<K>(final_vals, final_idxs);
        
        // Lane 0 has the final result
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < K; ++i) {
                warp_topk_vals[i] = final_vals[i];
                warp_topk_idxs[i] = final_idxs[i];
            }
        }
    }
    __syncthreads();
    
    // Write final output
    if (tid < K) {
        float logit = warp_topk_vals[tid];
        out_vals[tid] = expf(logit - global_pair.m) / global_pair.d;
        out_idxs[tid] = warp_topk_idxs[tid];
    }
}

// =============================================================================
// Combined: Vectorized + Mixed Precision + Bitonic TopK
// The "best of all improvements" kernel
// =============================================================================

template<int K, int BLOCK_SIZE = 256>
__global__ void online_softmax_topk_optimized_kernel(
    const float* __restrict__ input,  // Can also make FP16 version
    float* __restrict__ topk_values,
    int* __restrict__ topk_indices,
    int V
) {
    static_assert(K <= 16, "Optimized for K <= 16");
    
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warp_id = tid / WARP_SIZE;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    
    const float* x = input + bid * V;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float* out_vals = topk_values + bid * K;
    int* out_idxs = topk_indices + bid * K;
    
    int V4 = V / 4;
    int V_remainder = V % 4;
    
    OnlineSoftmaxPair local_pair = {-FLT_MAX, 0.0f};
    
    float local_topk_vals[K];
    int local_topk_idxs[K];
    float threshold = -FLT_MAX;
    
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        local_topk_vals[i] = -FLT_MAX;
        local_topk_idxs[i] = -1;
    }
    
    // Vectorized pass with float4
    for (int i = tid; i < V4; i += BLOCK_SIZE) {
        float4 vals = x4[i];
        int base_idx = i * 4;
        
        // Process all 4 values for online pair
        float arr[4] = {vals.x, vals.y, vals.z, vals.w};
        
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float xi = arr[j];
            
            float new_max = fmaxf(local_pair.m, xi);
            local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(xi - new_max);
            local_pair.m = new_max;
            
            insert_topk_threshold<K>(xi, base_idx + j, local_topk_vals, local_topk_idxs, threshold);
        }
    }
    
    // Handle remainder
    int remainder_start = V4 * 4;
    for (int i = tid; i < V_remainder; i += BLOCK_SIZE) {
        int idx = remainder_start + i;
        float xi = x[idx];
        
        float new_max = fmaxf(local_pair.m, xi);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(xi - new_max);
        local_pair.m = new_max;
        
        insert_topk_threshold<K>(xi, idx, local_topk_vals, local_topk_idxs, threshold);
    }
    
    // Block reduction for online pair
    OnlineSoftmaxPair global_pair = block_reduce_online_pair<BLOCK_SIZE>(local_pair);
    
    // Warp-level top-k reduction
    warp_reduce_topk<K>(local_topk_vals, local_topk_idxs);
    
    __shared__ float warp_topk_vals[NUM_WARPS * K];
    __shared__ int warp_topk_idxs[NUM_WARPS * K];
    
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < K; ++i) {
            warp_topk_vals[warp_id * K + i] = local_topk_vals[i];
            warp_topk_idxs[warp_id * K + i] = local_topk_idxs[i];
        }
    }
    __syncthreads();
    
    if (warp_id == 0 && lane < NUM_WARPS) {
        float final_vals[K];
        int final_idxs[K];
        
        #pragma unroll
        for (int i = 0; i < K; ++i) {
            final_vals[i] = warp_topk_vals[lane * K + i];
            final_idxs[i] = warp_topk_idxs[lane * K + i];
        }
        
        warp_reduce_topk<K>(final_vals, final_idxs);
        
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < K; ++i) {
                warp_topk_vals[i] = final_vals[i];
                warp_topk_idxs[i] = final_idxs[i];
            }
        }
    }
    __syncthreads();
    
    if (tid < K) {
        float logit = warp_topk_vals[tid];
        out_vals[tid] = expf(logit - global_pair.m) / global_pair.d;
        out_idxs[tid] = warp_topk_idxs[tid];
    }
}

// =============================================================================
// Launch Wrappers
// =============================================================================

template<int K, int BLOCK_SIZE = 256>
inline void launch_online_softmax_topk_bitonic(
    const float* input, float* topk_values, int* topk_indices,
    int batch_size, int V, cudaStream_t stream = 0
) {
    dim3 grid(batch_size);
    dim3 block(BLOCK_SIZE);
    online_softmax_topk_bitonic_kernel<K, BLOCK_SIZE><<<grid, block, 0, stream>>>(
        input, topk_values, topk_indices, V);
}

template<int K, int BLOCK_SIZE = 256>
inline void launch_online_softmax_topk_optimized(
    const float* input, float* topk_values, int* topk_indices,
    int batch_size, int V, cudaStream_t stream = 0
) {
    dim3 grid(batch_size);
    dim3 block(BLOCK_SIZE);
    online_softmax_topk_optimized_kernel<K, BLOCK_SIZE><<<grid, block, 0, stream>>>(
        input, topk_values, topk_indices, V);
}

#endif // TOPK_IMPROVED_CUH
