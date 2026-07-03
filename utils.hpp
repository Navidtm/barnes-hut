// =============================================================================
// utils.hpp
//
// Small, dependency-free helper macros and inline functions shared by the
// CPU (OpenMP) and GPU (CUDA) code. Deliberately minimal: no classes, no
// RAII wrappers -- just a couple of macros and free functions.
// =============================================================================
#ifndef UTILS_HPP
#define UTILS_HPP

#include <chrono>
#include <cstdio>
#include <cmath>

// -----------------------------------------------------------------------------
// CUDA_CHECK(call)
//
// Wraps a CUDA runtime API call, checks the returned cudaError_t, and prints
// a clear error message + aborts the program if the call failed. Every
// single CUDA API call in this project should be wrapped with this macro --
// silently ignoring CUDA errors is a common source of very confusing bugs.
//
// Deliberately NOT guarded by __CUDACC__: this project calls CUDA runtime
// API functions (cudaMalloc, cudaMemcpy, ...) directly from simulation.cpp,
// a plain .cpp file compiled by the host compiler (g++), not nvcc -- so
// __CUDACC__ is never defined there. Because this is a macro (pure text
// substitution), its body is only actually compiled at each point it is
// *invoked*; any .cpp/.cu file that uses CUDA_CHECK simply needs to
// #include <cuda_runtime.h> itself before invoking it (both
// simulation.cpp and cuda_kernels.cu already do).
// -----------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t _err = (call);                                           \
        if (_err != cudaSuccess) {                                           \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", __FILE__,       \
                         __LINE__, cudaGetErrorString(_err));                \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

// -----------------------------------------------------------------------------
// Simple scoped-style timing helpers (macros instead of a Timer class to
// keep this header trivial). Usage:
//
//   TIMER_START(build);
//   buildOctree(...);
//   TIMER_END(build, "tree build");
//
// Prints elapsed time in milliseconds to stderr.
// -----------------------------------------------------------------------------
#define TIMER_START(name) \
    auto _t_start_##name = std::chrono::high_resolution_clock::now()

#define TIMER_END(name, label)                                               \
    do {                                                                     \
        auto _t_end_##name = std::chrono::high_resolution_clock::now();      \
        double _ms = std::chrono::duration<double, std::milli>(              \
                         _t_end_##name - _t_start_##name)                    \
                         .count();                                           \
        std::fprintf(stderr, "[TIME] %-20s %8.3f ms\n", label, _ms);         \
    } while (0)

// -----------------------------------------------------------------------------
// Tiny math helpers usable from both host and device code.
// -----------------------------------------------------------------------------
#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

// Euclidean distance between two points, with a softening term added
// (in quadrature) to avoid singularities when two bodies get very close.
// Used identically by the CPU brute-force reference and the GPU kernel so
// that both compute forces with the exact same numerical formula.
HOST_DEVICE inline float softenedDistance(float dx, float dy, float dz,
                                           float softening) {
    return std::sqrt(dx * dx + dy * dy + dz * dz + softening * softening);
}

#endif // UTILS_HPP
