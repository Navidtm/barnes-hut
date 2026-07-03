// =============================================================================
// simulation.cpp -- see simulation.hpp for full documentation.
//
// Owns the persistent GPU device buffers and pinned host staging buffers as
// plain pointers inside small local structs (no RAII wrapper classes, per
// the "keep it minimal" project constraint) -- allocated once per
// simulation run and reused every step, so the per-step pipeline performs
// zero cudaMalloc/cudaFree calls.
// =============================================================================
#include "simulation.hpp"
#include "cuda_kernels.cuh"
#include "utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <omp.h>
#include <cuda_runtime.h>

namespace {

// -----------------------------------------------------------------------------
// Persistent device buffers, sized once at startup for the run's fixed
// body count and the worst-case node count (8 * numBodies, see
// octree.hpp). Plain pointers, allocated/freed by the two functions below
// -- deliberately not a class, since their lifetime is just "for the
// duration of runSimulation()".
// -----------------------------------------------------------------------------
struct GpuBuffers {
    float *posX = nullptr, *posY = nullptr, *posZ = nullptr, *mass = nullptr;
    float *velX = nullptr, *velY = nullptr, *velZ = nullptr;
    float *accX = nullptr, *accY = nullptr, *accZ = nullptr;

    float *nodeCx = nullptr, *nodeCy = nullptr, *nodeCz = nullptr, *nodeHalfWidth = nullptr;
    float *nodeComX = nullptr, *nodeComY = nullptr, *nodeComZ = nullptr, *nodeMass = nullptr;
    int *nodeChildren = nullptr, *nodeBodyIndex = nullptr;
    unsigned char *nodeIsLeaf = nullptr;
};

// Pinned (page-locked) host staging buffers -- required for fast
// cudaMemcpy transfers (2-3x pageable memory bandwidth on typical PCIe
// links, including Colab's T4 instances). Reused every step, never
// reallocated mid-run.
struct HostStaging {
    float *posX = nullptr, *posY = nullptr, *posZ = nullptr, *mass = nullptr;
    float *velX = nullptr, *velY = nullptr, *velZ = nullptr;

    float *nodeCx = nullptr, *nodeCy = nullptr, *nodeCz = nullptr, *nodeHalfWidth = nullptr;
    float *nodeComX = nullptr, *nodeComY = nullptr, *nodeComZ = nullptr, *nodeMass = nullptr;
    int *nodeChildren = nullptr, *nodeBodyIndex = nullptr;
    unsigned char *nodeIsLeaf = nullptr;
};

void allocateGpuBuffers(GpuBuffers& g, int maxBodies, int maxNodes) {
    CUDA_CHECK(cudaMalloc(&g.posX, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.posY, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.posZ, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.mass, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.velX, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.velY, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.velZ, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.accX, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.accY, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.accZ, maxBodies * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&g.nodeCx, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.nodeCy, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.nodeCz, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.nodeHalfWidth, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.nodeComX, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.nodeComY, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.nodeComZ, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.nodeMass, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.nodeChildren, maxNodes * 8 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g.nodeBodyIndex, maxNodes * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g.nodeIsLeaf, maxNodes * sizeof(unsigned char)));
}

void freeGpuBuffers(GpuBuffers& g) {
    cudaFree(g.posX); cudaFree(g.posY); cudaFree(g.posZ); cudaFree(g.mass);
    cudaFree(g.velX); cudaFree(g.velY); cudaFree(g.velZ);
    cudaFree(g.accX); cudaFree(g.accY); cudaFree(g.accZ);
    cudaFree(g.nodeCx); cudaFree(g.nodeCy); cudaFree(g.nodeCz); cudaFree(g.nodeHalfWidth);
    cudaFree(g.nodeComX); cudaFree(g.nodeComY); cudaFree(g.nodeComZ); cudaFree(g.nodeMass);
    cudaFree(g.nodeChildren); cudaFree(g.nodeBodyIndex); cudaFree(g.nodeIsLeaf);
}

void allocateHostStaging(HostStaging& h, int maxBodies, int maxNodes) {
    CUDA_CHECK(cudaMallocHost(&h.posX, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.posY, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.posZ, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.mass, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.velX, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.velY, maxBodies * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.velZ, maxBodies * sizeof(float)));

    CUDA_CHECK(cudaMallocHost(&h.nodeCx, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.nodeCy, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.nodeCz, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.nodeHalfWidth, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.nodeComX, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.nodeComY, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.nodeComZ, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.nodeMass, maxNodes * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h.nodeChildren, maxNodes * 8 * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&h.nodeBodyIndex, maxNodes * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&h.nodeIsLeaf, maxNodes * sizeof(unsigned char)));
}

void freeHostStaging(HostStaging& h) {
    cudaFreeHost(h.posX); cudaFreeHost(h.posY); cudaFreeHost(h.posZ); cudaFreeHost(h.mass);
    cudaFreeHost(h.velX); cudaFreeHost(h.velY); cudaFreeHost(h.velZ);
    cudaFreeHost(h.nodeCx); cudaFreeHost(h.nodeCy); cudaFreeHost(h.nodeCz); cudaFreeHost(h.nodeHalfWidth);
    cudaFreeHost(h.nodeComX); cudaFreeHost(h.nodeComY); cudaFreeHost(h.nodeComZ); cudaFreeHost(h.nodeMass);
    cudaFreeHost(h.nodeChildren); cudaFreeHost(h.nodeBodyIndex); cudaFreeHost(h.nodeIsLeaf);
}

// Body struct-of-arrays extraction: needed because the GPU kernels require
// coalesced SoA float arrays, while bodies are kept as an AoS
// std::vector<Body> on the host for readability (see octree.hpp).
void extractBodySoA(const std::vector<Body>& bodies, HostStaging& h) {
    const int n = static_cast<int>(bodies.size());
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        h.posX[i] = bodies[i].x; h.posY[i] = bodies[i].y; h.posZ[i] = bodies[i].z;
        h.velX[i] = bodies[i].vx; h.velY[i] = bodies[i].vy; h.velZ[i] = bodies[i].vz;
        h.mass[i] = bodies[i].mass;
    }
}

// Flatten the (already index-based) octree node vector into SoA arrays
// ready for upload. No separate "flatten" module/class -- just a loop.
void flattenNodesSoA(const std::vector<OctreeNode>& nodes, HostStaging& h) {
    const int m = static_cast<int>(nodes.size());
#pragma omp parallel for schedule(static)
    for (int i = 0; i < m; ++i) {
        const OctreeNode& nd = nodes[i];
        h.nodeCx[i] = nd.cx; h.nodeCy[i] = nd.cy; h.nodeCz[i] = nd.cz;
        h.nodeHalfWidth[i] = nd.halfWidth;
        h.nodeComX[i] = nd.comX; h.nodeComY[i] = nd.comY; h.nodeComZ[i] = nd.comZ;
        h.nodeMass[i] = nd.mass;
        h.nodeIsLeaf[i] = nd.isLeaf ? 1 : 0;
        h.nodeBodyIndex[i] = nd.bodyIndex;
        for (int c = 0; c < 8; ++c) h.nodeChildren[i * 8 + c] = nd.children[c];
    }
}

void uploadPositionsMassAndTree(GpuBuffers& g, HostStaging& h, int n, int m) {
    CUDA_CHECK(cudaMemcpy(g.posX, h.posX, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.posY, h.posY, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.posZ, h.posZ, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.mass, h.mass, n * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(g.nodeCx, h.nodeCx, m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeCy, h.nodeCy, m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeCz, h.nodeCz, m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeHalfWidth, h.nodeHalfWidth, m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeComX, h.nodeComX, m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeComY, h.nodeComY, m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeComZ, h.nodeComZ, m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeMass, h.nodeMass, m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeChildren, h.nodeChildren, m * 8 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeBodyIndex, h.nodeBodyIndex, m * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeIsLeaf, h.nodeIsLeaf, m * sizeof(unsigned char), cudaMemcpyHostToDevice));
}

void uploadVelocities(GpuBuffers& g, HostStaging& h, int n) {
    CUDA_CHECK(cudaMemcpy(g.velX, h.velX, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.velY, h.velY, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.velZ, h.velZ, n * sizeof(float), cudaMemcpyHostToDevice));
}

// After the integration kernel runs, positions and velocities live on the
// device; pull them back into `bodies` because the *next* step's octree
// build happens on the CPU and needs current positions.
void downloadPositionsVelocities(GpuBuffers& g, HostStaging& h, int n,
                                  std::vector<Body>& bodies) {
    CUDA_CHECK(cudaMemcpy(h.posX, g.posX, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h.posY, g.posY, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h.posZ, g.posZ, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h.velX, g.velX, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h.velY, g.velY, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h.velZ, g.velZ, n * sizeof(float), cudaMemcpyDeviceToHost));

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        bodies[i].x = h.posX[i]; bodies[i].y = h.posY[i]; bodies[i].z = h.posZ[i];
        bodies[i].vx = h.velX[i]; bodies[i].vy = h.velY[i]; bodies[i].vz = h.velZ[i];
    }
}

void writeSnapshot(std::ofstream& out, int step, const std::vector<Body>& bodies) {
    out << "# step " << step << " n=" << bodies.size() << "\n";
    for (const Body& b : bodies) {
        out << b.x << ' ' << b.y << ' ' << b.z << ' ' << b.vx << ' ' << b.vy
            << ' ' << b.vz << ' ' << b.mass << '\n';
    }
}

} // namespace

// -----------------------------------------------------------------------------
// runSimulation -- see simulation.hpp.
// -----------------------------------------------------------------------------
void runSimulation(std::vector<Body>& bodies, const SimParams& params,
                    const std::string& outputPath) {
    const int n = static_cast<int>(bodies.size());
    if (n == 0) {
        std::fprintf(stderr, "[ERROR] runSimulation called with 0 bodies.\n");
        return;
    }
    // Worst-case node count for a 3D Barnes-Hut tree (see octree.hpp);
    // small floor added for tiny n so allocations are never zero-sized.
    const int maxNodes = std::max(8 * n, 16);

    GpuBuffers g;
    HostStaging h;
    allocateGpuBuffers(g, n, maxNodes);
    allocateHostStaging(h, n, maxNodes);

    std::vector<OctreeNode> nodes;
    nodes.reserve(maxNodes);

    std::ofstream out(outputPath);
    if (!out) {
        std::fprintf(stderr, "[ERROR] Could not open output file: %s\n",
                     outputPath.c_str());
        freeHostStaging(h);
        freeGpuBuffers(g);
        std::exit(EXIT_FAILURE);
    }

    for (int step = 0; step < params.numSteps; ++step) {
        TIMER_START(step);

        // ---- CPU: build octree for the current positions (OpenMP inside) ----
        float cx, cy, cz, hw;
        computeBoundingBox(bodies, cx, cy, cz, hw);
        buildOctree(bodies, nodes, cx, cy, cz, hw);
        computeCenterOfMass(nodes);

        // ---- Upload tree + current state to the GPU ----
        extractBodySoA(bodies, h);
        flattenNodesSoA(nodes, h);
        uploadPositionsMassAndTree(g, h, n, static_cast<int>(nodes.size()));
        uploadVelocities(g, h, n);

        // ---- GPU: force + integration (exactly two kernel launches) ----
        launchForceKernel(g.nodeCx, g.nodeCy, g.nodeCz, g.nodeHalfWidth,
                           g.nodeComX, g.nodeComY, g.nodeComZ, g.nodeMass,
                           g.nodeChildren, g.nodeIsLeaf, g.nodeBodyIndex,
                           static_cast<int>(nodes.size()), g.posX, g.posY,
                           g.posZ, g.mass, n, params.theta, params.softening,
                           g.accX, g.accY, g.accZ);
        launchIntegrationKernel(g.posX, g.posY, g.posZ, g.velX, g.velY, g.velZ,
                                 g.accX, g.accY, g.accZ, n, params.dt);
        CUDA_CHECK(cudaDeviceSynchronize());

        // ---- Bring updated state back for next step's CPU tree build ----
        downloadPositionsVelocities(g, h, n, bodies);

        if (params.outputEveryNSteps > 0 && step % params.outputEveryNSteps == 0) {
            writeSnapshot(out, step, bodies);
        }

        TIMER_END(step, "step");
        resetTree(nodes);
    }

    writeSnapshot(out, params.numSteps, bodies); // final state
    out.close();

    freeHostStaging(h);
    freeGpuBuffers(g);
}

// -----------------------------------------------------------------------------
// bruteForceAccelerations -- see simulation.hpp.
// -----------------------------------------------------------------------------
void bruteForceAccelerations(const std::vector<Body>& bodies, float softening,
                              std::vector<float>& accX, std::vector<float>& accY,
                              std::vector<float>& accZ) {
    const int n = static_cast<int>(bodies.size());
    accX.assign(n, 0.0f);
    accY.assign(n, 0.0f);
    accZ.assign(n, 0.0f);

    constexpr float G = 1.0f; // matches cuda_kernels.cu's convention

#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n; ++i) {
        float ax = 0.0f, ay = 0.0f, az = 0.0f;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float dx = bodies[j].x - bodies[i].x;
            float dy = bodies[j].y - bodies[i].y;
            float dz = bodies[j].z - bodies[i].z;
            float dist = softenedDistance(dx, dy, dz, softening);
            float invDist3 = 1.0f / (dist * dist * dist);
            float f = G * bodies[j].mass * invDist3;
            ax += f * dx; ay += f * dy; az += f * dz;
        }
        accX[i] = ax; accY[i] = ay; accZ[i] = az;
    }
}

// -----------------------------------------------------------------------------
// validateAccuracy -- see simulation.hpp.
// -----------------------------------------------------------------------------
void validateAccuracy(const std::vector<Body>& bodies, const SimParams& params,
                       float& outAvgRelError, float& outMaxRelError) {
    const int n = static_cast<int>(bodies.size());
    const int maxNodes = std::max(8 * n, 16);

    GpuBuffers g;
    HostStaging h;
    allocateGpuBuffers(g, n, maxNodes);
    allocateHostStaging(h, n, maxNodes);

    std::vector<OctreeNode> nodes;
    nodes.reserve(maxNodes);

    float cx, cy, cz, hw;
    computeBoundingBox(bodies, cx, cy, cz, hw);
    buildOctree(bodies, nodes, cx, cy, cz, hw);
    computeCenterOfMass(nodes);

    extractBodySoA(bodies, h);
    flattenNodesSoA(nodes, h);
    uploadPositionsMassAndTree(g, h, n, static_cast<int>(nodes.size()));

    launchForceKernel(g.nodeCx, g.nodeCy, g.nodeCz, g.nodeHalfWidth, g.nodeComX,
                       g.nodeComY, g.nodeComZ, g.nodeMass, g.nodeChildren,
                       g.nodeIsLeaf, g.nodeBodyIndex, static_cast<int>(nodes.size()),
                       g.posX, g.posY, g.posZ, g.mass, n, params.theta,
                       params.softening, g.accX, g.accY, g.accZ);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> bhAx(n), bhAy(n), bhAz(n);
    CUDA_CHECK(cudaMemcpy(bhAx.data(), g.accX, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bhAy.data(), g.accY, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bhAz.data(), g.accZ, n * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> bfAx, bfAy, bfAz;
    bruteForceAccelerations(bodies, params.softening, bfAx, bfAy, bfAz);

    double sumRelError = 0.0;
    float maxRelError = 0.0f;
    constexpr float EPS = 1e-8f; // floor to avoid divide-by-near-zero

    for (int i = 0; i < n; ++i) {
        float bfMag = std::sqrt(bfAx[i] * bfAx[i] + bfAy[i] * bfAy[i] + bfAz[i] * bfAz[i]);
        float dAx = bhAx[i] - bfAx[i];
        float dAy = bhAy[i] - bfAy[i];
        float dAz = bhAz[i] - bfAz[i];
        float errMag = std::sqrt(dAx * dAx + dAy * dAy + dAz * dAz);
        float relError = errMag / std::max(bfMag, EPS);
        sumRelError += relError;
        maxRelError = std::max(maxRelError, relError);
    }

    outAvgRelError = static_cast<float>(sumRelError / std::max(n, 1));
    outMaxRelError = maxRelError;

    freeHostStaging(h);
    freeGpuBuffers(g);
}
