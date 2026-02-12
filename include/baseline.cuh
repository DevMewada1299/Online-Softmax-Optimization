#ifndef BASELINE_CUH
#define BASELINE_CUH

#include "common.cuh"

// =============================================================================
// Baseline implementations without CUB dependency (CUDA 13.0 compatible)
// =============================================================================

// =============================================================================
// Shared Memory Reduction Helpers
// =============================================================================

template<int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_max_shared(float val) {
    __shared__ float shared[BLOCK_SIZE];
    int tid = threadIdx.x;
    
    shared[tid] = val;
    __syncthreads();
    
    // Tree reduction
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        }
        __syncthreads();
    }
    
    return shared[0];
}

template<int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_sum_shared(float val) {
    __shared__ float shared[BLOCK_SIZE];
    int tid = threadIdx.x;
    
    shared[tid] = val;
    __syncthreads();
    
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    
    return shared[0];
}

// =============================================================================
// Algorithm 1: Naive Softmax (UNSAFE - for reference only)
// Memory accesses: 3 per element (2 loads + 1 store)
// Passes: 2
// =============================================================================

__global__ void naive_softmax_kernel(const float* __restrict__ input,
                                      float* __restrict__ output,
                                      int V) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    const float* x = input + bid * V;
    float* y = output + bid * V;
    
    // Pass 1: Compute sum of exp(x_i) - WARNING: Can overflow!
    float local_sum = 0.0f;
    for (int i = tid; i < V; i += blockDim.x) {
        local_sum += expf(x[i]);
    }
    
    float d = block_reduce_sum_shared<DEFAULT_BLOCK_SIZE>(local_sum);
    
    // Pass 2: Compute output
    for (int i = tid; i < V; i += blockDim.x) {
        y[i] = expf(x[i]) / d;
    }
}

// =============================================================================
// Algorithm 2: Safe Softmax (Standard implementation in DL frameworks)
// Memory accesses: 4 per element (3 loads + 1 store)
// Passes: 3
// =============================================================================

__global__ void safe_softmax_kernel(const float* __restrict__ input,
                                     float* __restrict__ output,
                                     int V) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    const float* x = input + bid * V;
    float* y = output + bid * V;
    
    // Pass 1: Find maximum
    float local_max = -FLT_MAX;
    for (int i = tid; i < V; i += blockDim.x) {
        local_max = fmaxf(local_max, x[i]);
    }
    
    float m = block_reduce_max_shared<DEFAULT_BLOCK_SIZE>(local_max);
    
    // Pass 2: Compute sum of exp(x_i - max)
    float local_sum = 0.0f;
    for (int i = tid; i < V; i += blockDim.x) {
        local_sum += expf(x[i] - m);
    }
    
    float d = block_reduce_sum_shared<DEFAULT_BLOCK_SIZE>(local_sum);
    
    // Pass 3: Compute output
    for (int i = tid; i < V; i += blockDim.x) {
        y[i] = expf(x[i] - m) / d;
    }
}

// =============================================================================
// Algorithm 3: Online Softmax (Paper's contribution)
// Memory accesses: 3 per element (2 loads + 1 store)
// Passes: 2
// Key insight: Compute max and normalizer in single pass
// =============================================================================

__global__ void online_softmax_kernel(const float* __restrict__ input,
                                       float* __restrict__ output,
                                       int V) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    const float* x = input + bid * V;
    float* y = output + bid * V;
    
    // Each thread maintains local (m, d) pair
    float local_max = -FLT_MAX;
    float local_sum = 0.0f;
    
    // Pass 1: Online computation of max and normalizer
    for (int i = tid; i < V; i += blockDim.x) {
        float xi = x[i];
        float old_max = local_max;
        local_max = fmaxf(local_max, xi);
        // Adjust running sum to new max and add new value
        local_sum = local_sum * expf(old_max - local_max) + expf(xi - local_max);
    }
    
    // Block reduction for (max, sum) pair
    __shared__ float s_max[DEFAULT_BLOCK_SIZE];
    __shared__ float s_sum[DEFAULT_BLOCK_SIZE];
    
    s_max[tid] = local_max;
    s_sum[tid] = local_sum;
    __syncthreads();
    
    // Tree reduction maintaining online property
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float m1 = s_max[tid];
            float d1 = s_sum[tid];
            float m2 = s_max[tid + stride];
            float d2 = s_sum[tid + stride];
            
            float new_max = fmaxf(m1, m2);
            float new_sum = d1 * expf(m1 - new_max) + d2 * expf(m2 - new_max);
            
            s_max[tid] = new_max;
            s_sum[tid] = new_sum;
        }
        __syncthreads();
    }
    
    float m = s_max[0];
    float d = s_sum[0];
    
    // Pass 2: Compute output
    for (int i = tid; i < V; i += blockDim.x) {
        y[i] = expf(x[i] - m) / d;
    }
}

// =============================================================================
// Algorithm 4: Online Softmax + TopK Fused (Paper's Algorithm 4)
// Memory accesses: 1 per element (single load for normalizer + topk)
// This is the major win for beam search inference
// =============================================================================

template<int K>
__device__ void insert_topk(float value, int index, 
                            float* topk_vals, int* topk_idxs) {
    // Insertion sort to maintain top-k in descending order
    // The K+1 position is temporary for new values
    if (value > topk_vals[K-1]) {
        topk_vals[K] = value;
        topk_idxs[K] = index;
        
        // Bubble up
        #pragma unroll
        for (int i = K - 1; i >= 0; --i) {
            if (topk_vals[i] < topk_vals[i + 1]) {
                // Swap
                float tmp_v = topk_vals[i];
                int tmp_i = topk_idxs[i];
                topk_vals[i] = topk_vals[i + 1];
                topk_idxs[i] = topk_idxs[i + 1];
                topk_vals[i + 1] = tmp_v;
                topk_idxs[i + 1] = tmp_i;
            } else {
                break;
            }
        }
    }
}

template<int K>
__global__ void online_softmax_topk_kernel(
    const float* __restrict__ input,
    float* __restrict__ topk_values,
    int* __restrict__ topk_indices,
    int V
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    const float* x = input + bid * V;
    float* out_vals = topk_values + bid * K;
    int* out_idxs = topk_indices + bid * K;
    
    // Thread-local state
    float local_max = -FLT_MAX;
    float local_sum = 0.0f;
    
    // Thread-local top-k buffer (K+1 for insertion)
    float local_topk_vals[K + 1];
    int local_topk_idxs[K + 1];
    
    #pragma unroll
    for (int i = 0; i <= K; ++i) {
        local_topk_vals[i] = -FLT_MAX;
        local_topk_idxs[i] = -1;
    }
    
    // Single pass: compute online normalizer AND track top-k
    for (int i = tid; i < V; i += blockDim.x) {
        float xi = x[i];
        
        // Update online normalizer
        float old_max = local_max;
        local_max = fmaxf(local_max, xi);
        local_sum = local_sum * expf(old_max - local_max) + expf(xi - local_max);
        
        // Update top-k (on raw logits, will convert to probs later)
        insert_topk<K>(xi, i, local_topk_vals, local_topk_idxs);
    }
    
    // Block reduction for (max, sum)
    __shared__ float s_max[DEFAULT_BLOCK_SIZE];
    __shared__ float s_sum[DEFAULT_BLOCK_SIZE];
    
    s_max[tid] = local_max;
    s_sum[tid] = local_sum;
    __syncthreads();
    
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float m1 = s_max[tid], d1 = s_sum[tid];
            float m2 = s_max[tid + stride], d2 = s_sum[tid + stride];
            
            float new_max = fmaxf(m1, m2);
            s_max[tid] = new_max;
            s_sum[tid] = d1 * expf(m1 - new_max) + d2 * expf(m2 - new_max);
        }
        __syncthreads();
    }
    
    float global_max = s_max[0];
    float global_sum = s_sum[0];
    
    // Now we need to merge thread-local top-k results
    // Store all thread results in shared memory and do parallel merge
    __shared__ float s_topk_vals[DEFAULT_BLOCK_SIZE * K];
    __shared__ int s_topk_idxs[DEFAULT_BLOCK_SIZE * K];
    
    // Each thread writes its local top-k
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        s_topk_vals[tid * K + i] = local_topk_vals[i];
        s_topk_idxs[tid * K + i] = local_topk_idxs[i];
    }
    __syncthreads();
    
    // Tree reduction for top-k merge
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            // Merge top-k from tid and tid+stride
            float merged_vals[2 * K];
            int merged_idxs[2 * K];
            
            #pragma unroll
            for (int i = 0; i < K; ++i) {
                merged_vals[i] = s_topk_vals[tid * K + i];
                merged_idxs[i] = s_topk_idxs[tid * K + i];
                merged_vals[K + i] = s_topk_vals[(tid + stride) * K + i];
                merged_idxs[K + i] = s_topk_idxs[(tid + stride) * K + i];
            }
            
            // Simple selection of top K from 2K elements
            // Using insertion sort since K is small
            for (int i = 0; i < K; ++i) {
                int max_idx = i;
                for (int j = i + 1; j < 2 * K; ++j) {
                    if (merged_vals[j] > merged_vals[max_idx]) {
                        max_idx = j;
                    }
                }
                // Swap
                float tmp_v = merged_vals[i];
                int tmp_i = merged_idxs[i];
                merged_vals[i] = merged_vals[max_idx];
                merged_idxs[i] = merged_idxs[max_idx];
                merged_vals[max_idx] = tmp_v;
                merged_idxs[max_idx] = tmp_i;
            }
            
            #pragma unroll
            for (int i = 0; i < K; ++i) {
                s_topk_vals[tid * K + i] = merged_vals[i];
                s_topk_idxs[tid * K + i] = merged_idxs[i];
            }
        }
        __syncthreads();
    }
    
    // Thread 0 writes final results, converting logits to probabilities
    if (tid < K) {
        float logit = s_topk_vals[tid];
        out_vals[tid] = expf(logit - global_max) / global_sum;
        out_idxs[tid] = s_topk_idxs[tid];
    }
}

// =============================================================================
// Wrapper functions for easy calling
// =============================================================================

inline void launch_naive_softmax(const float* input, float* output, 
                                  int batch_size, int V, cudaStream_t stream = 0) {
    dim3 grid(batch_size);
    dim3 block(DEFAULT_BLOCK_SIZE);
    naive_softmax_kernel<<<grid, block, 0, stream>>>(input, output, V);
}

inline void launch_safe_softmax(const float* input, float* output,
                                 int batch_size, int V, cudaStream_t stream = 0) {
    dim3 grid(batch_size);
    dim3 block(DEFAULT_BLOCK_SIZE);
    safe_softmax_kernel<<<grid, block, 0, stream>>>(input, output, V);
}

inline void launch_online_softmax(const float* input, float* output,
                                   int batch_size, int V, cudaStream_t stream = 0) {
    dim3 grid(batch_size);
    dim3 block(DEFAULT_BLOCK_SIZE);
    online_softmax_kernel<<<grid, block, 0, stream>>>(input, output, V);
}

template<int K>
inline void launch_online_softmax_topk(const float* input, 
                                        float* topk_values, int* topk_indices,
                                        int batch_size, int V, cudaStream_t stream = 0) {
    dim3 grid(batch_size);
    dim3 block(DEFAULT_BLOCK_SIZE);
    online_softmax_topk_kernel<K><<<grid, block, 0, stream>>>(
        input, topk_values, topk_indices, V);
}

#endif // BASELINE_CUH
