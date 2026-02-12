# =============================================================================
# Makefile for Online Softmax Improvements
# Target: RTX 3060 (SM 86, Compute Capability 8.6)
# =============================================================================

# Compiler
NVCC = nvcc

# Architecture flags for RTX 3060
ARCH_FLAGS = -arch=sm_86 -gencode=arch=compute_86,code=sm_86

# Optimization flags
OPT_FLAGS = -O3 -use_fast_math --expt-relaxed-constexpr -std=c++17

# Warning flags
WARN_FLAGS = -Xcompiler -Wall

# Include paths
INC_FLAGS = -I./include

# All compiler flags
NVCC_FLAGS = $(ARCH_FLAGS) $(OPT_FLAGS) $(WARN_FLAGS) $(INC_FLAGS)

# Debug flags (use with `make DEBUG=1`)
ifdef DEBUG
    NVCC_FLAGS += -G -g -DDEBUG
endif

# Directories
SRC_DIR = src
TEST_DIR = tests
BUILD_DIR = build
RESULTS_DIR = results

# Source files
BENCHMARK_SRC = $(SRC_DIR)/benchmark.cu
CORRECTNESS_SRC = $(TEST_DIR)/correctness.cu

# Output binaries
BENCHMARK_BIN = $(BUILD_DIR)/benchmark
CORRECTNESS_BIN = $(BUILD_DIR)/correctness

# Header dependencies
HEADERS = $(wildcard include/*.cuh)

# =============================================================================
# Targets
# =============================================================================

.PHONY: all clean benchmark test run_benchmark run_test dirs

all: dirs $(BENCHMARK_BIN) $(CORRECTNESS_BIN)

# Create directories (Windows compatible)
dirs:
ifeq ($(OS),Windows_NT)
	@if not exist $(BUILD_DIR) mkdir $(BUILD_DIR)
	@if not exist $(RESULTS_DIR) mkdir $(RESULTS_DIR)
else
	@mkdir -p $(BUILD_DIR) $(RESULTS_DIR)
endif

# Build benchmark
$(BENCHMARK_BIN): $(BENCHMARK_SRC) $(HEADERS)
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

# Build correctness tests
$(CORRECTNESS_BIN): $(CORRECTNESS_SRC) $(HEADERS)
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

# Convenience targets
benchmark: dirs $(BENCHMARK_BIN)

test: dirs $(CORRECTNESS_BIN)

# Run targets
run_benchmark: $(BENCHMARK_BIN)
	./$(BENCHMARK_BIN)

run_test: $(CORRECTNESS_BIN)
	./$(CORRECTNESS_BIN)

run_benchmark_softmax: $(BENCHMARK_BIN)
	./$(BENCHMARK_BIN) --softmax

run_benchmark_topk: $(BENCHMARK_BIN)
	./$(BENCHMARK_BIN) --topk

# Profiling with Nsight Compute (requires sudo on some systems)
profile: $(BENCHMARK_BIN)
	ncu --set full -o $(RESULTS_DIR)/profile ./$(BENCHMARK_BIN) --softmax

# Clean (Windows compatible)
clean:
ifeq ($(OS),Windows_NT)
	if exist $(BUILD_DIR) rmdir /s /q $(BUILD_DIR)
	if exist $(RESULTS_DIR) rmdir /s /q $(RESULTS_DIR)
else
	rm -rf $(BUILD_DIR) $(RESULTS_DIR)
endif

# Help
help:
	@echo "Available targets:"
	@echo "  all            - Build everything"
	@echo "  benchmark      - Build benchmark only"
	@echo "  test           - Build correctness tests only"
	@echo "  run_benchmark  - Run full benchmark suite"
	@echo "  run_test       - Run correctness tests"
	@echo "  profile        - Profile with Nsight Compute"
	@echo "  clean          - Remove build artifacts"
	@echo ""
	@echo "Options:"
	@echo "  DEBUG=1        - Build with debug symbols"
