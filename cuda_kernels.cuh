// =============================================================================
// cuda_kernels.cuh
//
// Host-callable wrappers around the two CUDA kernels used per simulation
// step. These declarations are plain C++ (no CUDA-specific types), so this
// header can be included from simulation.cpp, which is compiled by g++,
// not nvcc -- the actual kernels stay private to cuda_kernels.cu.
// =============================================================================
#ifndef CUDA_KERNELS_CUH
#define CUDA_KERNELS_CUH

// -----------------------------------------------------------------------------
// launchForceKernel
//
// Purpose:    Compute Barnes-Hut approximate gravitational acceleration for
//             every body, using the flattened octree already resident on
//             the device.
// Algorithm:  One CUDA thread per body. Each thread walks the octree from
//             the root using an iterative, per-thread stack of node
//             indices (no recursion on the device): a node is accepted as
//             a single mass point if size/distance < theta (Barnes-Hut
//             multipole acceptance criterion); otherwise its children are
//             pushed onto the stack. Leaf nodes contribute a direct,
//             softened pairwise force.
// Complexity: O(log numNodes) per body on average -> O(n log n) total.
// Thread mapping: idx = blockIdx.x * blockDim.x + threadIdx.x, one thread
//             per body, grid-stride loop if numBodies > total threads.
// Memory:     All tree/body arrays are device pointers, SoA layout, passed
//             as const restrict-qualified pointers inside the .cu file so
//             the compiler can use the read-only data cache.
// Inputs:     Device pointers to the flattened tree (node*) and body
//             positions/masses (pos*, mass), numNodes, numBodies, theta,
//             softening.
// Outputs:    Device pointers accX/accY/accZ, overwritten with this
//             step's accelerations.
// -----------------------------------------------------------------------------
void launchForceKernel(const float* d_nodeCx, const float* d_nodeCy,
                        const float* d_nodeCz, const float* d_nodeHalfWidth,
                        const float* d_nodeComX, const float* d_nodeComY,
                        const float* d_nodeComZ, const float* d_nodeMass,
                        const int* d_nodeChildren, const unsigned char* d_nodeIsLeaf,
                        const int* d_nodeBodyIndex, int numNodes,
                        const float* d_posX, const float* d_posY,
                        const float* d_posZ, const float* d_mass, int numBodies,
                        float theta, float softening, float* d_accX,
                        float* d_accY, float* d_accZ);

// -----------------------------------------------------------------------------
// launchIntegrationKernel
//
// Purpose:    Advance every body's velocity and position by one timestep,
//             given the accelerations produced by launchForceKernel.
// Algorithm:  Symplectic (semi-implicit) Euler: v += a * dt; x += v * dt.
//             Chosen over full leapfrog KDK for implementation simplicity
//             (single force evaluation per step, no half-step velocity
//             bookkeeping across steps) while still being symplectic --
//             i.e. it does not systematically leak or gain energy over
//             long runs the way plain (explicit) Euler would.
// Complexity: O(1) per body -> O(n) total.
// Thread mapping: one thread per body, fully independent, no divergence.
// Memory:     Fully coalesced SoA read/write, no branching.
// Inputs:     Device pointers accX/Y/Z (from the force kernel), dt,
//             numBodies.
// Outputs:    Device pointers posX/Y/Z and velX/Y/Z updated in place.
// -----------------------------------------------------------------------------
void launchIntegrationKernel(float* d_posX, float* d_posY, float* d_posZ,
                              float* d_velX, float* d_velY, float* d_velZ,
                              const float* d_accX, const float* d_accY,
                              const float* d_accZ, int numBodies, float dt);

#endif // CUDA_KERNELS_CUH
