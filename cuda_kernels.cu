// =============================================================================
// cuda_kernels.cu
//
// Device kernels for Barnes-Hut force evaluation and leapfrog-style
// integration, plus their host-side launch wrappers (declared in
// cuda_kernels.cuh). This is the only CUDA-specific translation unit in
// the project; everything else is plain, portable C++17 compiled by g++.
// =============================================================================
#include "cuda_kernels.cuh"
#include "utils.hpp"
#include <cuda_runtime.h>

// Gravitational constant. Set to 1.0 (standard convention for N-body demo
// / teaching simulations, where units are chosen so G=1 rather than using
// physical SI units) -- keeps the input format simple (just mass, position,
// velocity) without requiring the student to pick a consistent unit system.
__device__ constexpr float G = 1.0f;

// Fixed-size per-thread traversal stack. 64 entries is far more than the
// maximum tree depth ever reached in practice (MAX_DEPTH in octree.cpp is
// 40, and each stack entry corresponds to one push of a node the MAC test
// rejected) -- generous headroom without wasting much register/local
// memory per thread.
#define MAX_STACK 64

// -----------------------------------------------------------------------------
// computeForcesKernel
//
// One thread per body. Iterative depth-first traversal of the flattened
// octree using a local array as an explicit stack (no recursion on the
// device -- recursion is avoidable here and iterative traversal keeps
// register usage predictable). See cuda_kernels.cuh for the full
// algorithm description.
// -----------------------------------------------------------------------------
__global__ void computeForcesKernel(
    const float* __restrict__ nodeCx, const float* __restrict__ nodeCy,
    const float* __restrict__ nodeCz, const float* __restrict__ nodeHalfWidth,
    const float* __restrict__ nodeComX, const float* __restrict__ nodeComY,
    const float* __restrict__ nodeComZ, const float* __restrict__ nodeMass,
    const int* __restrict__ nodeChildren, const unsigned char* __restrict__ nodeIsLeaf,
    const int* __restrict__ nodeBodyIndex, int numNodes,
    const float* __restrict__ posX, const float* __restrict__ posY,
    const float* __restrict__ posZ, const float* __restrict__ mass, int numBodies,
    float theta, float softening, float* __restrict__ accX,
    float* __restrict__ accY, float* __restrict__ accZ) {

    (void)numNodes; // only used for bounds documentation, not needed at runtime

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < numBodies;
         i += blockDim.x * gridDim.x) {

        const float px = posX[i];
        const float py = posY[i];
        const float pz = posZ[i];

        float ax = 0.0f, ay = 0.0f, az = 0.0f;

        int stack[MAX_STACK];
        int sp = 0;
        stack[sp++] = 0; // start traversal at the root (node index 0)

        while (sp > 0) {
            int nodeIdx = stack[--sp];

            float dx = nodeComX[nodeIdx] - px;
            float dy = nodeComY[nodeIdx] - py;
            float dz = nodeComZ[nodeIdx] - pz;
            float dist = softenedDistance(dx, dy, dz, softening);

            bool isLeaf = nodeIsLeaf[nodeIdx] != 0;
            int bIdx = nodeBodyIndex[nodeIdx];

            // Skip a leaf that represents this very body (no self-force).
            if (isLeaf && bIdx == i) continue;

            float size = 2.0f * nodeHalfWidth[nodeIdx];

            // Barnes-Hut multipole acceptance criterion: treat the node as
            // a single mass point if it is either a leaf (nothing to
            // subdivide further) or "far enough" (size / dist < theta).
            if (isLeaf || (size / dist) < theta) {
                float invDist3 = 1.0f / (dist * dist * dist);
                float f = G * nodeMass[nodeIdx] * invDist3;
                ax += f * dx;
                ay += f * dy;
                az += f * dz;
            } else {
                // Internal node rejected by the MAC test: push its
                // (up to 8) children for further traversal.
                const int* children = nodeChildren + nodeIdx * 8;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int childIdx = children[c];
                    if (childIdx != -1 && sp < MAX_STACK) {
                        stack[sp++] = childIdx;
                    }
                }
            }
        }

        accX[i] = ax;
        accY[i] = ay;
        accZ[i] = az;
    }
}

// -----------------------------------------------------------------------------
// integrateKernel -- see cuda_kernels.cuh for algorithm description.
// -----------------------------------------------------------------------------
__global__ void integrateKernel(float* __restrict__ posX, float* __restrict__ posY,
                                 float* __restrict__ posZ, float* __restrict__ velX,
                                 float* __restrict__ velY, float* __restrict__ velZ,
                                 const float* __restrict__ accX,
                                 const float* __restrict__ accY,
                                 const float* __restrict__ accZ, int numBodies,
                                 float dt) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < numBodies;
         i += blockDim.x * gridDim.x) {
        velX[i] += accX[i] * dt;
        velY[i] += accY[i] * dt;
        velZ[i] += accZ[i] * dt;

        posX[i] += velX[i] * dt;
        posY[i] += velY[i] * dt;
        posZ[i] += velZ[i] * dt;
    }
}

// -----------------------------------------------------------------------------
// Launch configuration shared by both kernels: 256 threads/block (multiple
// of the 32-thread warp size; a reasonable default for a T4 without
// per-project auto-tuning), grid sized to cover all bodies with a
// grid-stride loop as a safety net for very large n.
// -----------------------------------------------------------------------------
namespace {
constexpr int BLOCK_SIZE = 256;
inline int gridSizeFor(int n) { return (n + BLOCK_SIZE - 1) / BLOCK_SIZE; }
} // namespace

void launchForceKernel(const float* d_nodeCx, const float* d_nodeCy,
                        const float* d_nodeCz, const float* d_nodeHalfWidth,
                        const float* d_nodeComX, const float* d_nodeComY,
                        const float* d_nodeComZ, const float* d_nodeMass,
                        const int* d_nodeChildren, const unsigned char* d_nodeIsLeaf,
                        const int* d_nodeBodyIndex, int numNodes,
                        const float* d_posX, const float* d_posY,
                        const float* d_posZ, const float* d_mass, int numBodies,
                        float theta, float softening, float* d_accX,
                        float* d_accY, float* d_accZ) {
    int grid = gridSizeFor(numBodies);
    computeForcesKernel<<<grid, BLOCK_SIZE>>>(
        d_nodeCx, d_nodeCy, d_nodeCz, d_nodeHalfWidth, d_nodeComX, d_nodeComY,
        d_nodeComZ, d_nodeMass, d_nodeChildren, d_nodeIsLeaf, d_nodeBodyIndex,
        numNodes, d_posX, d_posY, d_posZ, d_mass, numBodies, theta, softening,
        d_accX, d_accY, d_accZ);
    CUDA_CHECK(cudaGetLastError());
}

void launchIntegrationKernel(float* d_posX, float* d_posY, float* d_posZ,
                              float* d_velX, float* d_velY, float* d_velZ,
                              const float* d_accX, const float* d_accY,
                              const float* d_accZ, int numBodies, float dt) {
    int grid = gridSizeFor(numBodies);
    integrateKernel<<<grid, BLOCK_SIZE>>>(d_posX, d_posY, d_posZ, d_velX, d_velY,
                                           d_velZ, d_accX, d_accY, d_accZ,
                                           numBodies, dt);
    CUDA_CHECK(cudaGetLastError());
}
