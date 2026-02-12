// =============================================================================
// Correctness Tests for Online Softmax Improvements
// 
// Verifies all kernel implementations against CPU reference
// =============================================================================

#include <iostream>
#include <iomanip>
#include <cmath>
#include <cassert>
#include <string>
#include <sstream>
#include <cstdio>

#include "../include/common.cuh"
#include "../include/baseline.cuh"
#include "../include/warp_primitives.cuh"
#include "../include/vectorized.cuh"
#include "../include/mixed_precision.cuh"
#include "../include/topk_improved.cuh"

// =============================================================================
// Test Utilities
// =============================================================================

struct TestResult {
    std::string name;
    float max_abs_error;
    float max_rel_error;
    bool passed;
};

void print_test_result(const TestResult& r) {
    std::cout << std::setw(40) << r.name
              << std::setw(15) << std::scientific << std::setprecision(3) << r.max_abs_error
              << std::setw(15) << std::scientific << std::setprecision(3) << r.max_rel_error
              << std::setw(10) << (r.passed ? "✓ PASS" : "✗ FAIL") << std::endl;
}

// =============================================================================
// Softmax Correctness Tests
// =============================================================================

void test_softmax_kernels() {
    std::cout << "\n=== Testing Softmax Kernels ===" << std::endl;
    std::cout << std::setw(40) << "Kernel"
              << std::setw(15) << "Max Abs Err"
              << std::setw(15) << "Max Rel Err"
              << std::setw(10) << "Status" << std::endl;
    std::cout << std::string(80, '-') << std::endl;
    
    std::vector<int> vocab_sizes = {128, 1000, 4096, 10000, 32768};
    std::vector<int> batch_sizes = {1, 16, 128};
    
    float fp32_threshold = 1e-5f;
    float fp16_threshold = 1e-2f;
    
    for (int B : batch_sizes) {
        for (int V : vocab_sizes) {
            size_t total_elements = (size_t)B * V;
            
            // Allocate host memory
            float* h_input = new float[total_elements];
            float* h_output_ref = new float[total_elements];
            float* h_output_test = new float[total_elements];
            
            // Generate random data
            generate_random_data(h_input, total_elements, -10.0f, 10.0f);
            
            // Compute CPU reference
            for (int b = 0; b < B; ++b) {
                softmax_cpu(h_input + b * V, h_output_ref + b * V, V);
            }
            
            // Allocate device memory
            float *d_input, *d_output;
            CUDA_CHECK(cudaMalloc(&d_input, total_elements * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_output, total_elements * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_input, h_input, total_elements * sizeof(float), cudaMemcpyHostToDevice));
            
            char config_buf[64];
            sprintf(config_buf, "B=%d,V=%d", B, V);
            std::string config_str = config_buf;
            
            // Test Safe Softmax
            {
                launch_safe_softmax(d_input, d_output, B, V);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_output_test, d_output, total_elements * sizeof(float), cudaMemcpyDeviceToHost));
                
                float abs_err = compute_max_abs_error(h_output_ref, h_output_test, total_elements);
                float rel_err = compute_relative_error(h_output_ref, h_output_test, total_elements);
                
                TestResult r;
                r.name = "Safe Softmax [" + config_str + "]";
                r.max_abs_error = abs_err;
                r.max_rel_error = rel_err;
                r.passed = (abs_err < fp32_threshold);
                print_test_result(r);
            }
            
            // Test Online Softmax (Paper)
            {
                launch_online_softmax(d_input, d_output, B, V);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_output_test, d_output, total_elements * sizeof(float), cudaMemcpyDeviceToHost));
                
                float abs_err = compute_max_abs_error(h_output_ref, h_output_test, total_elements);
                float rel_err = compute_relative_error(h_output_ref, h_output_test, total_elements);
                
                TestResult r;
                r.name = "Online Softmax [" + config_str + "]";
                r.max_abs_error = abs_err;
                r.max_rel_error = rel_err;
                r.passed = (abs_err < fp32_threshold);
                print_test_result(r);
            }
            
            // Test Warp Shuffle version
            {
                launch_online_softmax_warp<256>(d_input, d_output, B, V);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_output_test, d_output, total_elements * sizeof(float), cudaMemcpyDeviceToHost));
                
                float abs_err = compute_max_abs_error(h_output_ref, h_output_test, total_elements);
                float rel_err = compute_relative_error(h_output_ref, h_output_test, total_elements);
                
                TestResult r;
                r.name = "Warp Shuffle [" + config_str + "]";
                r.max_abs_error = abs_err;
                r.max_rel_error = rel_err;
                r.passed = (abs_err < fp32_threshold);
                print_test_result(r);
            }
            
            // Test Vectorized version
            {
                launch_online_softmax_vectorized<256>(d_input, d_output, B, V);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_output_test, d_output, total_elements * sizeof(float), cudaMemcpyDeviceToHost));
                
                float abs_err = compute_max_abs_error(h_output_ref, h_output_test, total_elements);
                float rel_err = compute_relative_error(h_output_ref, h_output_test, total_elements);
                
                TestResult r;
                r.name = "Vectorized [" + config_str + "]";
                r.max_abs_error = abs_err;
                r.max_rel_error = rel_err;
                r.passed = (abs_err < fp32_threshold);
                print_test_result(r);
            }
            
            // Test FP16 version
            {
                __half *d_input_fp16, *d_output_fp16;
                CUDA_CHECK(cudaMalloc(&d_input_fp16, total_elements * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&d_output_fp16, total_elements * sizeof(__half)));
                
                __half* h_input_fp16 = new __half[total_elements];
                __half* h_output_fp16 = new __half[total_elements];
                
                for (size_t i = 0; i < total_elements; ++i) {
                    h_input_fp16[i] = __float2half(h_input[i]);
                }
                CUDA_CHECK(cudaMemcpy(d_input_fp16, h_input_fp16, total_elements * sizeof(__half), cudaMemcpyHostToDevice));
                
                launch_online_softmax_fp16<256>(d_input_fp16, d_output_fp16, B, V);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_output_fp16, d_output_fp16, total_elements * sizeof(__half), cudaMemcpyDeviceToHost));
                
                for (size_t i = 0; i < total_elements; ++i) {
                    h_output_test[i] = __half2float(h_output_fp16[i]);
                }
                
                float abs_err = compute_max_abs_error(h_output_ref, h_output_test, total_elements);
                float rel_err = compute_relative_error(h_output_ref, h_output_test, total_elements);
                
                TestResult r;
                r.name = "FP16 [" + config_str + "]";
                r.max_abs_error = abs_err;
                r.max_rel_error = rel_err;
                r.passed = (abs_err < fp16_threshold);
                print_test_result(r);
                
                delete[] h_input_fp16;
                delete[] h_output_fp16;
                CUDA_CHECK(cudaFree(d_input_fp16));
                CUDA_CHECK(cudaFree(d_output_fp16));
            }
            
            // Cleanup
            delete[] h_input;
            delete[] h_output_ref;
            delete[] h_output_test;
            CUDA_CHECK(cudaFree(d_input));
            CUDA_CHECK(cudaFree(d_output));
        }
    }
}

// =============================================================================
// Softmax + TopK Correctness Tests
// =============================================================================

template<int K>
void test_softmax_topk_impl() {
    std::cout << "\n=== Testing Softmax+TopK Kernels (K=" << K << ") ===" << std::endl;
    std::cout << std::setw(40) << "Kernel"
              << std::setw(15) << "Max Val Err"
              << std::setw(15) << "Idx Match %"
              << std::setw(10) << "Status" << std::endl;
    std::cout << std::string(80, '-') << std::endl;
    
    std::vector<int> vocab_sizes = {256, 1000, 4096, 10000};
    std::vector<int> batch_sizes = {1, 16, 64};
    
    float threshold = 1e-4f;
    
    for (int B : batch_sizes) {
        for (int V : vocab_sizes) {
            size_t input_elements = (size_t)B * V;
            size_t output_elements = (size_t)B * K;
            
            float* h_input = new float[input_elements];
            float* h_topk_vals_ref = new float[output_elements];
            float* h_topk_vals_test = new float[output_elements];
            int* h_topk_idxs_ref = new int[output_elements];
            int* h_topk_idxs_test = new int[output_elements];
            
            generate_random_data(h_input, input_elements, -10.0f, 10.0f);
            
            // CPU reference
            for (int b = 0; b < B; ++b) {
                softmax_topk_cpu(h_input + b * V, V, K,
                                 h_topk_vals_ref + b * K, h_topk_idxs_ref + b * K);
            }
            
            float *d_input, *d_topk_vals;
            int *d_topk_idxs;
            CUDA_CHECK(cudaMalloc(&d_input, input_elements * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_vals, output_elements * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_idxs, output_elements * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(d_input, h_input, input_elements * sizeof(float), cudaMemcpyHostToDevice));
            
            char config_buf[64];
            sprintf(config_buf, "B=%d,V=%d", B, V);
            std::string config_str = config_buf;
            
            auto test_kernel = [&](const std::string& name, auto launcher) {
                launcher();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_topk_vals_test, d_topk_vals, output_elements * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_topk_idxs_test, d_topk_idxs, output_elements * sizeof(int), cudaMemcpyDeviceToHost));
                
                float max_val_err = compute_max_abs_error(h_topk_vals_ref, h_topk_vals_test, output_elements);
                
                // Count index matches
                int idx_matches = 0;
                for (size_t i = 0; i < output_elements; ++i) {
                    if (h_topk_idxs_ref[i] == h_topk_idxs_test[i]) {
                        idx_matches++;
                    }
                }
                float idx_match_pct = 100.0f * idx_matches / output_elements;
                
                TestResult r;
                r.name = name + " [" + config_str + "]";
                r.max_abs_error = max_val_err;
                r.max_rel_error = idx_match_pct;  // Reusing field for idx match %
                r.passed = (max_val_err < threshold) && (idx_match_pct > 90.0f);
                
                std::cout << std::setw(40) << r.name
                          << std::setw(15) << std::scientific << std::setprecision(3) << max_val_err
                          << std::setw(15) << std::fixed << std::setprecision(1) << idx_match_pct << "%"
                          << std::setw(10) << (r.passed ? "✓ PASS" : "✗ FAIL") << std::endl;
            };
            
            // Test different implementations
            test_kernel("Baseline TopK", [&]() {
                launch_online_softmax_topk<K>(d_input, d_topk_vals, d_topk_idxs, B, V);
            });
            
            test_kernel("Warp TopK", [&]() {
                launch_online_softmax_topk_warp<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
            });
            
            test_kernel("Vectorized TopK", [&]() {
                launch_online_softmax_topk_vectorized<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
            });
            
            test_kernel("Bitonic TopK", [&]() {
                launch_online_softmax_topk_bitonic<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
            });
            
            test_kernel("Optimized TopK", [&]() {
                launch_online_softmax_topk_optimized<K, 256>(d_input, d_topk_vals, d_topk_idxs, B, V);
            });
            
            delete[] h_input;
            delete[] h_topk_vals_ref;
            delete[] h_topk_vals_test;
            delete[] h_topk_idxs_ref;
            delete[] h_topk_idxs_test;
            CUDA_CHECK(cudaFree(d_input));
            CUDA_CHECK(cudaFree(d_topk_vals));
            CUDA_CHECK(cudaFree(d_topk_idxs));
        }
    }
}

void test_softmax_topk_kernels() {
    test_softmax_topk_impl<3>();
    test_softmax_topk_impl<5>();
    test_softmax_topk_impl<10>();
}

// =============================================================================
// Edge Case Tests
// =============================================================================

void test_edge_cases() {
    std::cout << "\n=== Testing Edge Cases ===" << std::endl;
    
    // Test 1: Very small vocabulary
    {
        int B = 1, V = 4;
        float h_input[] = {1.0f, 2.0f, 3.0f, 4.0f};
        float h_output_ref[4], h_output_test[4];
        
        softmax_cpu(h_input, h_output_ref, V);
        
        float *d_input, *d_output;
        CUDA_CHECK(cudaMalloc(&d_input, V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output, V * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_input, h_input, V * sizeof(float), cudaMemcpyHostToDevice));
        
        launch_online_softmax_warp<256>(d_input, d_output, B, V);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_output_test, d_output, V * sizeof(float), cudaMemcpyDeviceToHost));
        
        float err = compute_max_abs_error(h_output_ref, h_output_test, V);
        std::cout << "Small vocab (V=4): max error = " << err << " " 
                  << (err < 1e-5f ? "✓ PASS" : "✗ FAIL") << std::endl;
        
        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));
    }
    
    // Test 2: Large values (near overflow)
    {
        int B = 1, V = 100;
        float* h_input = new float[V];
        float* h_output_ref = new float[V];
        float* h_output_test = new float[V];
        
        for (int i = 0; i < V; ++i) {
            h_input[i] = 80.0f + i * 0.1f;  // Large values
        }
        
        softmax_cpu(h_input, h_output_ref, V);
        
        float *d_input, *d_output;
        CUDA_CHECK(cudaMalloc(&d_input, V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output, V * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_input, h_input, V * sizeof(float), cudaMemcpyHostToDevice));
        
        launch_online_softmax_warp<256>(d_input, d_output, B, V);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_output_test, d_output, V * sizeof(float), cudaMemcpyDeviceToHost));
        
        float err = compute_max_abs_error(h_output_ref, h_output_test, V);
        std::cout << "Large values: max error = " << err << " "
                  << (err < 1e-5f ? "✓ PASS" : "✗ FAIL") << std::endl;
        
        delete[] h_input;
        delete[] h_output_ref;
        delete[] h_output_test;
        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));
    }
    
    // Test 3: Non-power-of-2 vocabulary size
    {
        int B = 1, V = 12345;
        float* h_input = new float[V];
        float* h_output_ref = new float[V];
        float* h_output_test = new float[V];
        
        generate_random_data(h_input, V);
        softmax_cpu(h_input, h_output_ref, V);
        
        float *d_input, *d_output;
        CUDA_CHECK(cudaMalloc(&d_input, V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output, V * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_input, h_input, V * sizeof(float), cudaMemcpyHostToDevice));
        
        launch_online_softmax_vectorized<256>(d_input, d_output, B, V);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_output_test, d_output, V * sizeof(float), cudaMemcpyDeviceToHost));
        
        float err = compute_max_abs_error(h_output_ref, h_output_test, V);
        std::cout << "Non-power-of-2 (V=12345): max error = " << err << " "
                  << (err < 1e-5f ? "✓ PASS" : "✗ FAIL") << std::endl;
        
        delete[] h_input;
        delete[] h_output_ref;
        delete[] h_output_test;
        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));
    }
    
    // Test 4: All same values
    {
        int B = 1, V = 1000;
        float* h_input = new float[V];
        float* h_output_ref = new float[V];
        float* h_output_test = new float[V];
        
        for (int i = 0; i < V; ++i) {
            h_input[i] = 5.0f;  // All same
        }
        
        softmax_cpu(h_input, h_output_ref, V);
        
        float *d_input, *d_output;
        CUDA_CHECK(cudaMalloc(&d_input, V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output, V * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_input, h_input, V * sizeof(float), cudaMemcpyHostToDevice));
        
        launch_online_softmax_warp<256>(d_input, d_output, B, V);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_output_test, d_output, V * sizeof(float), cudaMemcpyDeviceToHost));
        
        float err = compute_max_abs_error(h_output_ref, h_output_test, V);
        float expected = 1.0f / V;
        bool uniform = true;
        for (int i = 0; i < V; ++i) {
            if (std::abs(h_output_test[i] - expected) > 1e-5f) {
                uniform = false;
                break;
            }
        }
        std::cout << "Uniform input: max error = " << err << " "
                  << ((err < 1e-5f && uniform) ? "✓ PASS" : "✗ FAIL") << std::endl;
        
        delete[] h_input;
        delete[] h_output_ref;
        delete[] h_output_test;
        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));
    }
}

// =============================================================================
// Main
// =============================================================================

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "Online Softmax Correctness Tests" << std::endl;
    std::cout << "========================================" << std::endl;
    
    print_device_info();
    
    test_softmax_kernels();
    test_softmax_topk_kernels();
    test_edge_cases();
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "All Tests Complete" << std::endl;
    std::cout << "========================================" << std::endl;
    
    return 0;
}
