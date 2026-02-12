#ifndef MIXED_PRECISION_CUH
#define MIXED_PRECISION_CUH

#include "common.cuh"
#include "warp_primitives.cuh"

// =============================================================================
// IMPROVEMENT #3: Mixed Precision (FP16/BF16)
//
// The original paper only used FP32. Using half precision provides:
// - 2x memory bandwidth (16-bit vs 32-bit per element)
// - 2x more data per cache line
// - Potential for half2 vectorized operations (process 2 elements at once)
//
// Challenges:
// - FP16 max value is 65504, can overflow without max subtraction
// - Need FP32 accumulation for numerical stability in reductions
// - BF16 has same range as FP32 but less precision
//
// Strategy:
// - Load/Store in FP16/BF16
// - Convert to FP32 for computation
// - Accumulate max and sum in FP32
// - Convert back for storage
// =============================================================================

// =============================================================================
// FP16 Online Softmax
// =============================================================================

template<int BLOCK_SIZE = 256>
__global__ void online_softmax_fp16_kernel(
    const __half* __restrict__ input,
    __half* __restrict__ output,
    int V
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    
    const __half* x = input + bid * V;
    __half* y = output + bid * V;
    
    // Accumulate in FP32 for stability
    OnlineSoftmaxPair local_pair = {-FLT_MAX, 0.0f};
    
    // Use half2 for vectorized loads (2 FP16 values at once)
    const half2* x2 = reinterpret_cast<const half2*>(x);
    int V2 = V / 2;
    int V_remainder = V % 2;
    
    // Vectorized pass with half2
    for (int i = tid; i < V2; i += BLOCK_SIZE) {
        half2 vals = x2[i];
        
        // Convert to FP32 for computation
        float v0 = __half2float(vals.x);
        float v1 = __half2float(vals.y);
        
        // Process first value
        float new_max = fmaxf(local_pair.m, v0);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(v0 - new_max);
        local_pair.m = new_max;
        
        // Process second value
        new_max = fmaxf(local_pair.m, v1);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(v1 - new_max);
        local_pair.m = new_max;
    }
    
    // Handle remainder
    if (V_remainder > 0 && tid == 0) {
        float xi = __half2float(x[V2 * 2]);
        float new_max = fmaxf(local_pair.m, xi);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(xi - new_max);
        local_pair.m = new_max;
    }
    
    // Block reduction in FP32
    OnlineSoftmaxPair global_pair = block_reduce_online_pair<BLOCK_SIZE>(local_pair);
    
    float m = global_pair.m;
    float d = global_pair.d;
    float inv_d = 1.0f / d;
    
    // Output pass with half2
    half2* y2 = reinterpret_cast<half2*>(y);
    
    for (int i = tid; i < V2; i += BLOCK_SIZE) {
        half2 vals = x2[i];
        float v0 = __half2float(vals.x);
        float v1 = __half2float(vals.y);
        
        float out0 = expf(v0 - m) * inv_d;
        float out1 = expf(v1 - m) * inv_d;
        
        y2[i] = make_half2(__float2half(out0), __float2half(out1));
    }
    
    // Handle remainder
    if (V_remainder > 0 && tid == 0) {
        float xi = __half2float(x[V2 * 2]);
        y[V2 * 2] = __float2half(expf(xi - m) * inv_d);
    }
}

// =============================================================================
// FP16 with FP32 Output (for compatibility with FP32 downstream operations)
// =============================================================================

template<int BLOCK_SIZE = 256>
__global__ void online_softmax_fp16_in_fp32_out_kernel(
    const __half* __restrict__ input,
    float* __restrict__ output,
    int V
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    
    const __half* x = input + bid * V;
    float* y = output + bid * V;
    
    OnlineSoftmaxPair local_pair = {-FLT_MAX, 0.0f};
    
    const half2* x2 = reinterpret_cast<const half2*>(x);
    int V2 = V / 2;
    int V_remainder = V % 2;
    
    for (int i = tid; i < V2; i += BLOCK_SIZE) {
        half2 vals = x2[i];
        float v0 = __half2float(vals.x);
        float v1 = __half2float(vals.y);
        
        float new_max = fmaxf(local_pair.m, v0);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(v0 - new_max);
        local_pair.m = new_max;
        
        new_max = fmaxf(local_pair.m, v1);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(v1 - new_max);
        local_pair.m = new_max;
    }
    
    if (V_remainder > 0 && tid == 0) {
        float xi = __half2float(x[V2 * 2]);
        float new_max = fmaxf(local_pair.m, xi);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(xi - new_max);
        local_pair.m = new_max;
    }
    
    OnlineSoftmaxPair global_pair = block_reduce_online_pair<BLOCK_SIZE>(local_pair);
    
    float m = global_pair.m;
    float inv_d = 1.0f / global_pair.d;
    
    // Output in FP32
    for (int i = tid; i < V2; i += BLOCK_SIZE) {
        half2 vals = x2[i];
        float v0 = __half2float(vals.x);
        float v1 = __half2float(vals.y);
        
        y[i * 2] = expf(v0 - m) * inv_d;
        y[i * 2 + 1] = expf(v1 - m) * inv_d;
    }
    
    if (V_remainder > 0 && tid == 0) {
        float xi = __half2float(x[V2 * 2]);
        y[V2 * 2] = expf(xi - m) * inv_d;
    }
}

// =============================================================================
// BF16 Online Softmax (Better dynamic range than FP16)
// =============================================================================

template<int BLOCK_SIZE = 256>
__global__ void online_softmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ input,
    __nv_bfloat16* __restrict__ output,
    int V
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    
    const __nv_bfloat16* x = input + bid * V;
    __nv_bfloat16* y = output + bid * V;
    
    OnlineSoftmaxPair local_pair = {-FLT_MAX, 0.0f};
    
    // BF16 vectorized with nv_bfloat162
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
    int V2 = V / 2;
    int V_remainder = V % 2;
    
    for (int i = tid; i < V2; i += BLOCK_SIZE) {
        __nv_bfloat162 vals = x2[i];
        
        float v0 = __bfloat162float(vals.x);
        float v1 = __bfloat162float(vals.y);
        
        float new_max = fmaxf(local_pair.m, v0);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(v0 - new_max);
        local_pair.m = new_max;
        
        new_max = fmaxf(local_pair.m, v1);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(v1 - new_max);
        local_pair.m = new_max;
    }
    
    if (V_remainder > 0 && tid == 0) {
        float xi = __bfloat162float(x[V2 * 2]);
        float new_max = fmaxf(local_pair.m, xi);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(xi - new_max);
        local_pair.m = new_max;
    }
    
    OnlineSoftmaxPair global_pair = block_reduce_online_pair<BLOCK_SIZE>(local_pair);
    
    float m = global_pair.m;
    float inv_d = 1.0f / global_pair.d;
    
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(y);
    
    for (int i = tid; i < V2; i += BLOCK_SIZE) {
        __nv_bfloat162 vals = x2[i];
        float v0 = __bfloat162float(vals.x);
        float v1 = __bfloat162float(vals.y);
        
        float out0 = expf(v0 - m) * inv_d;
        float out1 = expf(v1 - m) * inv_d;
        
        y2[i] = make_bfloat162(__float2bfloat16(out0), __float2bfloat16(out1));
    }
    
    if (V_remainder > 0 && tid == 0) {
        float xi = __bfloat162float(x[V2 * 2]);
        y[V2 * 2] = __float2bfloat16(expf(xi - m) * inv_d);
    }
}

// =============================================================================
// FP16 Online Softmax + TopK
// =============================================================================

template<int K, int BLOCK_SIZE = 256>
__global__ void online_softmax_topk_fp16_kernel(
    const __half* __restrict__ input,
    float* __restrict__ topk_values,  // Output as FP32 for precision
    int* __restrict__ topk_indices,
    int V
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    
    const __half* x = input + bid * V;
    float* out_vals = topk_values + bid * K;
    int* out_idxs = topk_indices + bid * K;
    
    OnlineSoftmaxPair local_pair = {-FLT_MAX, 0.0f};
    
    float local_topk_vals[K + 1];
    int local_topk_idxs[K + 1];
    
    #pragma unroll
    for (int i = 0; i <= K; ++i) {
        local_topk_vals[i] = -FLT_MAX;
        local_topk_idxs[i] = -1;
    }
    
    // Use half2 for vectorized loads
    const half2* x2 = reinterpret_cast<const half2*>(x);
    int V2 = V / 2;
    int V_remainder = V % 2;
    
    for (int i = tid; i < V2; i += BLOCK_SIZE) {
        half2 vals = x2[i];
        float v0 = __half2float(vals.x);
        float v1 = __half2float(vals.y);
        
        // Update online pair
        float new_max = fmaxf(local_pair.m, v0);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(v0 - new_max);
        local_pair.m = new_max;
        
        new_max = fmaxf(local_pair.m, v1);
        local_pair.d = local_pair.d * expf(local_pair.m - new_max) + expf(v1 - new_max);
        local_pair.m = new_max;
        
        // Update top-k for both values
        int idx0 = i * 2;
        int idx1 = i * 2 + 1;
        
        // Process v0
        if (v0 > local_topk_vals[K - 1]) {
            local_topk_vals[K] = v0;
            local_topk_idxs[K] = idx0;
            
            #pragma unroll
            for (int j = K - 1; j >= 0; --j) {
                if (local_topk_vals[j] < local_topk_vals[j + 1]) {
                    float tmp_v = local_topk_vals[j];
                    int tmp_i = local_topk_idxs[j];
                    local_topk_vals[j] = local_topk_vals[j + 1];
                    local_topk_idxs[j] = local_topk_idxs[j + 1];
                    local_topk_vals[j + 1] = tmp_v;
                    local_topk_idxs[j + 1] = tmp_i;
                } else break;
            }
        }
        
        // Process v1
        if (v1 > local_topk_vals[K - 1]) {
            local_topk_vals[K] = v1;
            local_topk_idxs[K] = idx1;
            
            #pragma unroll
            for (int j = K - 1; j >= 0; --j) {
                if (local_topk_vals[j] < local_topk_vals[j + 1]) {
                    float tmp_v = local_topk_vals[j];
                    int tmp_i = local_topk_idxs[j];
                    local_topk_vals[j] = local_topk_vals[j + 1];
                    local_topk_idxs[j] = local_topk_idxs[j + 1];
                    local_topk_vals[j + 1] = tmp_v;
                    local_topk_idxs[j + 1] = tmp_i;
                } else break;
            }
        }
    }
    
    // Handle remainder
    if (V_remainder > 0 && tid == 0) {
        int idx = V2 * 2;
        float xi = __half2float(x[idx]);
        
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
                } else break;
            }
        }
    }
    
    // Block reduction
    OnlineSoftmaxPair global_pair = block_reduce_online_pair<BLOCK_SIZE>(local_pair);
    
    // Merge top-k across block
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
    
    // Output in FP32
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
inline void launch_online_softmax_fp16(
    const __half* input, __half* output,
    int batch_size, int V, cudaStream_t stream = 0
) {
    dim3 grid(batch_size);
    dim3 block(BLOCK_SIZE);
    online_softmax_fp16_kernel<BLOCK_SIZE><<<grid, block, 0, stream>>>(
        input, output, V);
}

template<int BLOCK_SIZE = 256>
inline void launch_online_softmax_fp16_in_fp32_out(
    const __half* input, float* output,
    int batch_size, int V, cudaStream_t stream = 0
) {
    dim3 grid(batch_size);
    dim3 block(BLOCK_SIZE);
    online_softmax_fp16_in_fp32_out_kernel<BLOCK_SIZE><<<grid, block, 0, stream>>>(
        input, output, V);
}

template<int BLOCK_SIZE = 256>
inline void launch_online_softmax_bf16(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    int batch_size, int V, cudaStream_t stream = 0
) {
    dim3 grid(batch_size);
    dim3 block(BLOCK_SIZE);
    online_softmax_bf16_kernel<BLOCK_SIZE><<<grid, block, 0, stream>>>(
        input, output, V);
}

template<int K, int BLOCK_SIZE = 256>
inline void launch_online_softmax_topk_fp16(
    const __half* input, float* topk_values, int* topk_indices,
    int batch_size, int V, cudaStream_t stream = 0
) {
    dim3 grid(batch_size);
    dim3 block(BLOCK_SIZE);
    online_softmax_topk_fp16_kernel<K, BLOCK_SIZE><<<grid, block, 0, stream>>>(
        input, topk_values, topk_indices, V);
}

#endif // MIXED_PRECISION_CUH
