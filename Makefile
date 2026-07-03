# =============================================================================
# Makefile -- Barnes-Hut Hybrid N-Body Simulation
# Target: Google Colab (Tesla T4 by default; override ARCH for other GPUs)
#
# Usage:
#   make                 build ./bin/barnes_hut
#   make ARCH=sm_80      build for an A100/L4 Colab instance instead of T4
#   make clean
#   make run             build then run with the sample input
# =============================================================================

CXX       := g++
NVCC      := nvcc

# sm_75 = Tesla T4 (Colab's default GPU). Override on the command line,
# e.g. `make ARCH=sm_80`, if you land on a different Colab GPU (A100/L4).
ARCH      ?= sm_75

CXXFLAGS  := -std=c++17 -O3 -Wall -Wextra -fopenmp
NVCCFLAGS := -std=c++17 -O3 -Xcompiler "-fopenmp -Wall" -gencode arch=compute_$(subst sm_,,$(ARCH)),code=$(ARCH)
LDFLAGS   := -fopenmp -lcudart

BIN       := bin/barnes_hut
BUILD_DIR := build

CPP_SRCS  := main.cpp octree.cpp simulation.cpp
CU_SRCS   := cuda_kernels.cu

CPP_OBJS  := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(CPP_SRCS))
CU_OBJS   := $(patsubst %.cu,$(BUILD_DIR)/%.o,$(CU_SRCS))

.PHONY: all clean run validate

all: $(BIN)

$(BIN): $(CPP_OBJS) $(CU_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

run: all
	./$(BIN) --input data/input_1000.txt --output output.txt --steps 100

validate: all
	./$(BIN) --input data/input_1000.txt --validate

clean:
	rm -rf $(BUILD_DIR) bin output.txt
