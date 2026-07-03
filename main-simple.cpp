// =============================================================================
// main.cpp -- Barnes-Hut Hybrid N-Body Simulation (CPU/OpenMP + GPU/CUDA)
//
// Everything except the two GPU kernels lives in this one file: data
// structs, octree build (OpenMP), the simulation loop, a brute-force
// O(n^2) accuracy check, and the CLI. The GPU kernels are in
// cuda_kernels.cu; the two launch functions it exposes are declared as
// plain `extern` functions near the top of this file, so no separate
// header is needed.
//
// Hybrid split:
//   CPU (OpenMP) -- octree build: bounding box, insertion, center-of-mass
//   GPU (CUDA)   -- force calculation (tree traversal) + integration
// Insertion is sequential/data-dependent by nature, so it stays on the
// CPU; force + integration are embarrassingly parallel per body, so they
// run on the GPU, which is where the O(n log n) dominant cost lives.
// =============================================================================
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>
#include <cuda_runtime.h>

// -----------------------------------------------------------------------------
// CUDA_CHECK: wrap every CUDA API call, abort with a clear message on
// failure. TIME(): quick millisecond timer for per-step profiling.
// -----------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t _e = (call);                                             \
        if (_e != cudaSuccess) {                                             \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", __FILE__,       \
                         __LINE__, cudaGetErrorString(_e));                  \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                    \
    } while (0)

static double nowMs() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}

// -----------------------------------------------------------------------------
// GPU kernel entry points, defined in cuda_kernels.cu. Declared here so
// this file can call them without a separate header.
// -----------------------------------------------------------------------------
void launchForceKernel(const float* nodeCx, const float* nodeCy, const float* nodeCz,
                        const float* nodeHalfWidth, const float* nodeComX,
                        const float* nodeComY, const float* nodeComZ,
                        const float* nodeMass, const int* nodeChildren,
                        const unsigned char* nodeIsLeaf, const int* nodeBodyIndex,
                        const float* posX, const float* posY, const float* posZ,
                        int numBodies, float theta, float softening, float* accX,
                        float* accY, float* accZ);

void launchIntegrationKernel(float* posX, float* posY, float* posZ, float* velX,
                              float* velY, float* velZ, const float* accX,
                              const float* accY, const float* accZ, int numBodies,
                              float dt);

// =============================================================================
// Data structures
// =============================================================================

// One simulated particle.
struct Body {
    float x, y, z;
    float vx, vy, vz;
    float mass;
};

// One Barnes-Hut octree node. children[] holds indices into the shared
// node array (not pointers), so the whole array can be uploaded to the
// GPU as-is. Leaves store their own mass/COM directly (set at insertion
// time), so aggregation only needs to combine internal nodes bottom-up.
struct OctreeNode {
    float cx, cy, cz, halfWidth;
    float comX, comY, comZ, mass;
    int children[8];
    int bodyIndex; // valid only if isLeaf and holding exactly one body
    bool isLeaf;
};

// All tunable simulation constants in one place.
//   theta     : Barnes-Hut opening angle. 0.5 is the classic Barnes & Hut
//               default -- ~1% average relative force error in practice
//               (see --validate), smaller = more accurate but slower.
//   dt        : integration timestep, small relative to the system's
//               dynamical timescale so the integrator stays stable.
//   softening : Plummer-style softening added in quadrature to distance,
//               to avoid force singularities at close encounters.
struct SimParams {
    float theta = 0.5f;
    float dt = 0.001f;
    float softening = 0.05f;
    int numSteps = 100;
    int outputEvery = 10;
};

// Gravitational constant. Set to 1 (standard convention for teaching
// N-body demos, units chosen so G=1) so the input format only needs
// mass/position/velocity, no physical unit system.
static constexpr float G = 1.0f;
static constexpr int MAX_DEPTH = 40; // guards against pathological/duplicate positions

static inline float softenedDistance(float dx, float dy, float dz, float soft) {
    return std::sqrt(dx * dx + dy * dy + dz * dz + soft * soft);
}

// =============================================================================
// Octree build (CPU, OpenMP)
// =============================================================================

// OpenMP min/max reduction -> a cubic bounding region containing every body.
static void computeBoundingBox(const std::vector<Body>& bodies, float& cx,
                                float& cy, float& cz, float& halfWidth) {
    float minX = FLT_MAX, minY = FLT_MAX, minZ = FLT_MAX;
    float maxX = -FLT_MAX, maxY = -FLT_MAX, maxZ = -FLT_MAX;
    const int n = (int)bodies.size();
#pragma omp parallel for schedule(static) reduction(min:minX,minY,minZ) reduction(max:maxX,maxY,maxZ)
    for (int i = 0; i < n; ++i) {
        const Body& b = bodies[i];
        minX = std::min(minX, b.x); maxX = std::max(maxX, b.x);
        minY = std::min(minY, b.y); maxY = std::max(maxY, b.y);
        minZ = std::min(minZ, b.z); maxZ = std::max(maxZ, b.z);
    }
    cx = 0.5f * (minX + maxX);
    cy = 0.5f * (minY + maxY);
    cz = 0.5f * (minZ + maxZ);
    float extent = std::max({maxX - minX, maxY - minY, maxZ - minZ});
    halfWidth = std::max(0.5f * extent * 1.01f, 1e-3f); // margin + floor
}

static int createNode(std::vector<OctreeNode>& nodes, float cx, float cy, float cz, float hw) {
    if (nodes.size() == nodes.capacity()) {
        std::fprintf(stderr, "[FATAL] Octree node pool exhausted (capacity=%zu).\n", nodes.capacity());
        std::exit(EXIT_FAILURE);
    }
    OctreeNode nd{};
    nd.cx = cx; nd.cy = cy; nd.cz = cz; nd.halfWidth = hw;
    nd.comX = nd.comY = nd.comZ = nd.mass = 0.0f;
    for (int i = 0; i < 8; ++i) nd.children[i] = -1;
    nd.bodyIndex = -1;
    nd.isLeaf = true;
    nodes.push_back(nd);
    return (int)nodes.size() - 1;
}

static inline int octantOf(const OctreeNode& nd, const Body& b) {
    int idx = 0;
    if (b.x > nd.cx) idx |= 1;
    if (b.y > nd.cy) idx |= 2;
    if (b.z > nd.cz) idx |= 4;
    return idx;
}

static inline void childBounds(const OctreeNode& parent, int octant, float& cx,
                                float& cy, float& cz, float& hw) {
    hw = parent.halfWidth * 0.5f;
    cx = parent.cx + ((octant & 1) ? hw : -hw);
    cy = parent.cy + ((octant & 2) ? hw : -hw);
    cz = parent.cz + ((octant & 4) ? hw : -hw);
}

// Sequential insertion (tree build is data-dependent, so this deliberately
// stays single-threaded). `nodes` must already be reserve()'d to its
// worst-case capacity (8 * numBodies) so push_back never reallocates and
// indices/references stay valid across recursive calls.
static void insertBody(std::vector<OctreeNode>& nodes, int nodeIdx,
                        const std::vector<Body>& bodies, int bodyIdx, int depth) {
    if (depth >= MAX_DEPTH) return; // pathological near-duplicate positions

    if (nodes[nodeIdx].isLeaf) {
        if (nodes[nodeIdx].bodyIndex == -1) {
            OctreeNode& nd = nodes[nodeIdx];
            nd.bodyIndex = bodyIdx;
            nd.mass = bodies[bodyIdx].mass;
            nd.comX = bodies[bodyIdx].x;
            nd.comY = bodies[bodyIdx].y;
            nd.comZ = bodies[bodyIdx].z;
            return;
        }
        // Occupied leaf: push the existing body down, then fall through
        // to insert the new body as an internal-node case below.
        int existing = nodes[nodeIdx].bodyIndex;
        nodes[nodeIdx].bodyIndex = -1;
        nodes[nodeIdx].isLeaf = false;
        nodes[nodeIdx].mass = 0.0f;

        int oct = octantOf(nodes[nodeIdx], bodies[existing]);
        float cx, cy, cz, hw;
        childBounds(nodes[nodeIdx], oct, cx, cy, cz, hw);
        int childIdx = createNode(nodes, cx, cy, cz, hw);
        nodes[nodeIdx].children[oct] = childIdx;
        insertBody(nodes, childIdx, bodies, existing, depth + 1);
    }

    int oct = octantOf(nodes[nodeIdx], bodies[bodyIdx]);
    int childIdx = nodes[nodeIdx].children[oct];
    if (childIdx == -1) {
        float cx, cy, cz, hw;
        childBounds(nodes[nodeIdx], oct, cx, cy, cz, hw);
        childIdx = createNode(nodes, cx, cy, cz, hw);
        nodes[nodeIdx].children[oct] = childIdx;
    }
    insertBody(nodes, childIdx, bodies, bodyIdx, depth + 1);
}

static void buildOctree(const std::vector<Body>& bodies, std::vector<OctreeNode>& nodes,
                         float rootCx, float rootCy, float rootCz, float rootHw) {
    nodes.clear();
    createNode(nodes, rootCx, rootCy, rootCz, rootHw); // root = index 0
    for (int i = 0; i < (int)bodies.size(); ++i) insertBody(nodes, 0, bodies, i, 0);
}

// Post-order bottom-up mass/COM aggregation. Leaves already carry correct
// values (set during insertion); this only combines internal nodes.
// Accumulates in double to avoid precision loss summing many small masses
// into a large aggregate -- the one deliberate exception to float-only.
static void aggregate(std::vector<OctreeNode>& nodes, int idx) {
    if (nodes[idx].isLeaf) return;
    for (int c = 0; c < 8; ++c)
        if (nodes[idx].children[c] != -1) aggregate(nodes, nodes[idx].children[c]);

    double sm = 0, sx = 0, sy = 0, sz = 0;
    for (int c = 0; c < 8; ++c) {
        int ci = nodes[idx].children[c];
        if (ci == -1) continue;
        const OctreeNode& ch = nodes[ci];
        sm += ch.mass;
        sx += (double)ch.mass * ch.comX;
        sy += (double)ch.mass * ch.comY;
        sz += (double)ch.mass * ch.comZ;
    }
    nodes[idx].mass = (float)sm;
    if (sm > 0) {
        nodes[idx].comX = (float)(sx / sm);
        nodes[idx].comY = (float)(sy / sm);
        nodes[idx].comZ = (float)(sz / sm);
    }
}

// Parallel over the root's (up to 8) top-level subtrees -- independent,
// so this gives real OpenMP parallelism without a task-spawning framework.
static void computeCenterOfMass(std::vector<OctreeNode>& nodes) {
    if (nodes.empty() || nodes[0].isLeaf) return;
#pragma omp parallel
    {
#pragma omp single
        {
            for (int c = 0; c < 8; ++c) {
                int ci = nodes[0].children[c];
                if (ci == -1) continue;
#pragma omp task firstprivate(ci)
                aggregate(nodes, ci);
            }
#pragma omp taskwait
        }
    }
    double sm = 0, sx = 0, sy = 0, sz = 0;
    for (int c = 0; c < 8; ++c) {
        int ci = nodes[0].children[c];
        if (ci == -1) continue;
        const OctreeNode& ch = nodes[ci];
        sm += ch.mass;
        sx += (double)ch.mass * ch.comX;
        sy += (double)ch.mass * ch.comY;
        sz += (double)ch.mass * ch.comZ;
    }
    nodes[0].mass = (float)sm;
    if (sm > 0) {
        nodes[0].comX = (float)(sx / sm);
        nodes[0].comY = (float)(sy / sm);
        nodes[0].comZ = (float)(sz / sm);
    }
}

// =============================================================================
// Brute-force O(n^2) reference (validation only, never used in the main loop)
// =============================================================================
static void bruteForceAccelerations(const std::vector<Body>& bodies, float softening,
                                     std::vector<float>& ax, std::vector<float>& ay,
                                     std::vector<float>& az) {
    const int n = (int)bodies.size();
    ax.assign(n, 0.f); ay.assign(n, 0.f); az.assign(n, 0.f);
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n; ++i) {
        float axi = 0, ayi = 0, azi = 0;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float dx = bodies[j].x - bodies[i].x;
            float dy = bodies[j].y - bodies[i].y;
            float dz = bodies[j].z - bodies[i].z;
            float dist = softenedDistance(dx, dy, dz, softening);
            float f = G * bodies[j].mass / (dist * dist * dist);
            axi += f * dx; ayi += f * dy; azi += f * dz;
        }
        ax[i] = axi; ay[i] = ayi; az[i] = azi;
    }
}

// =============================================================================
// GPU buffers -- allocated once per run, plain pointers (no wrapper class)
// =============================================================================
struct GpuBuffers {
    float *posX, *posY, *posZ, *mass;
    float *velX, *velY, *velZ;
    float *accX, *accY, *accZ;
    float *nodeCx, *nodeCy, *nodeCz, *nodeHalfWidth;
    float *nodeComX, *nodeComY, *nodeComZ, *nodeMass;
    int *nodeChildren, *nodeBodyIndex;
    unsigned char* nodeIsLeaf;
};

static void allocGpu(GpuBuffers& g, int maxBodies, int maxNodes) {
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

static void freeGpu(GpuBuffers& g) {
    cudaFree(g.posX); cudaFree(g.posY); cudaFree(g.posZ); cudaFree(g.mass);
    cudaFree(g.velX); cudaFree(g.velY); cudaFree(g.velZ);
    cudaFree(g.accX); cudaFree(g.accY); cudaFree(g.accZ);
    cudaFree(g.nodeCx); cudaFree(g.nodeCy); cudaFree(g.nodeCz); cudaFree(g.nodeHalfWidth);
    cudaFree(g.nodeComX); cudaFree(g.nodeComY); cudaFree(g.nodeComZ); cudaFree(g.nodeMass);
    cudaFree(g.nodeChildren); cudaFree(g.nodeBodyIndex); cudaFree(g.nodeIsLeaf);
}

// Pinned host staging buffers (fast cudaMemcpy) -- plain pointers, freed
// via cudaFreeHost. A tiny helper struct + malloc/free pair only.
struct HostStaging {
    std::vector<float> posX, posY, posZ, mass, velX, velY, velZ;
    std::vector<float> nodeCx, nodeCy, nodeCz, nodeHalfWidth, nodeComX, nodeComY, nodeComZ, nodeMass;
    std::vector<int> nodeChildren, nodeBodyIndex;
    std::vector<unsigned char> nodeIsLeaf;
};
// Note: kept as plain std::vector (pageable) rather than cudaMallocHost
// pinned buffers, trading a little transfer bandwidth for much simpler
// code -- a deliberate simplicity/performance tradeoff for this project's
// scope. Bump to cudaMallocHost here first if profiling ever shows H2D/D2H
// transfer time dominating a step.

static void extractBodySoA(const std::vector<Body>& bodies, HostStaging& h) {
    const int n = (int)bodies.size();
    h.posX.resize(n); h.posY.resize(n); h.posZ.resize(n); h.mass.resize(n);
    h.velX.resize(n); h.velY.resize(n); h.velZ.resize(n);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        h.posX[i] = bodies[i].x; h.posY[i] = bodies[i].y; h.posZ[i] = bodies[i].z;
        h.velX[i] = bodies[i].vx; h.velY[i] = bodies[i].vy; h.velZ[i] = bodies[i].vz;
        h.mass[i] = bodies[i].mass;
    }
}

static void flattenNodesSoA(const std::vector<OctreeNode>& nodes, HostStaging& h) {
    const int m = (int)nodes.size();
    h.nodeCx.resize(m); h.nodeCy.resize(m); h.nodeCz.resize(m); h.nodeHalfWidth.resize(m);
    h.nodeComX.resize(m); h.nodeComY.resize(m); h.nodeComZ.resize(m); h.nodeMass.resize(m);
    h.nodeIsLeaf.resize(m); h.nodeBodyIndex.resize(m); h.nodeChildren.resize(m * 8);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < m; ++i) {
        const OctreeNode& nd = nodes[i];
        h.nodeCx[i] = nd.cx; h.nodeCy[i] = nd.cy; h.nodeCz[i] = nd.cz; h.nodeHalfWidth[i] = nd.halfWidth;
        h.nodeComX[i] = nd.comX; h.nodeComY[i] = nd.comY; h.nodeComZ[i] = nd.comZ; h.nodeMass[i] = nd.mass;
        h.nodeIsLeaf[i] = nd.isLeaf ? 1 : 0;
        h.nodeBodyIndex[i] = nd.bodyIndex;
        for (int c = 0; c < 8; ++c) h.nodeChildren[i * 8 + c] = nd.children[c];
    }
}

static void uploadAll(GpuBuffers& g, HostStaging& h, int n, int m) {
    CUDA_CHECK(cudaMemcpy(g.posX, h.posX.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.posY, h.posY.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.posZ, h.posZ.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.mass, h.mass.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.velX, h.velX.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.velY, h.velY.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.velZ, h.velZ.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeCx, h.nodeCx.data(), m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeCy, h.nodeCy.data(), m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeCz, h.nodeCz.data(), m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeHalfWidth, h.nodeHalfWidth.data(), m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeComX, h.nodeComX.data(), m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeComY, h.nodeComY.data(), m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeComZ, h.nodeComZ.data(), m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeMass, h.nodeMass.data(), m * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeChildren, h.nodeChildren.data(), m * 8 * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeBodyIndex, h.nodeBodyIndex.data(), m * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.nodeIsLeaf, h.nodeIsLeaf.data(), m * sizeof(unsigned char), cudaMemcpyHostToDevice));
}

static void downloadState(GpuBuffers& g, HostStaging& h, int n, std::vector<Body>& bodies) {
    CUDA_CHECK(cudaMemcpy(h.posX.data(), g.posX, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h.posY.data(), g.posY, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h.posZ.data(), g.posZ, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h.velX.data(), g.velX, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h.velY.data(), g.velY, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h.velZ.data(), g.velZ, n * sizeof(float), cudaMemcpyDeviceToHost));
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        bodies[i].x = h.posX[i]; bodies[i].y = h.posY[i]; bodies[i].z = h.posZ[i];
        bodies[i].vx = h.velX[i]; bodies[i].vy = h.velY[i]; bodies[i].vz = h.velZ[i];
    }
}

// =============================================================================
// Simulation loop
// =============================================================================
static void writeSnapshot(std::ofstream& out, int step, const std::vector<Body>& bodies) {
    out << "# step " << step << " n=" << bodies.size() << "\n";
    for (const Body& b : bodies)
        out << b.x << ' ' << b.y << ' ' << b.z << ' ' << b.vx << ' ' << b.vy << ' '
            << b.vz << ' ' << b.mass << '\n';
}

// Per step: CPU builds the octree (bounding box -> insertion -> COM, all
// OpenMP), then the GPU does force computation (tree traversal) and
// integration -- exactly two kernel launches per step. Integration is
// symplectic (semi-implicit) Euler: v += a*dt; x += v*dt -- simpler than
// full leapfrog KDK (no half-step velocity bookkeeping across steps),
// while still symplectic (no systematic long-term energy drift).
static void runSimulation(std::vector<Body>& bodies, const SimParams& p,
                           const std::string& outputPath) {
    const int n = (int)bodies.size();
    const int maxNodes = std::max(8 * n, 16);

    GpuBuffers g; allocGpu(g, n, maxNodes);
    HostStaging h;
    std::vector<OctreeNode> nodes;
    nodes.reserve(maxNodes);

    std::ofstream out(outputPath);
    if (!out) { std::fprintf(stderr, "[ERROR] cannot open %s\n", outputPath.c_str()); std::exit(EXIT_FAILURE); }

    for (int step = 0; step < p.numSteps; ++step) {
        double t0 = nowMs();

        float cx, cy, cz, hw;
        computeBoundingBox(bodies, cx, cy, cz, hw);
        buildOctree(bodies, nodes, cx, cy, cz, hw);
        computeCenterOfMass(nodes);

        extractBodySoA(bodies, h);
        flattenNodesSoA(nodes, h);
        uploadAll(g, h, n, (int)nodes.size());

        launchForceKernel(g.nodeCx, g.nodeCy, g.nodeCz, g.nodeHalfWidth, g.nodeComX,
                           g.nodeComY, g.nodeComZ, g.nodeMass, g.nodeChildren,
                           g.nodeIsLeaf, g.nodeBodyIndex, g.posX, g.posY, g.posZ,
                           n, p.theta, p.softening, g.accX, g.accY, g.accZ);
        launchIntegrationKernel(g.posX, g.posY, g.posZ, g.velX, g.velY, g.velZ,
                                 g.accX, g.accY, g.accZ, n, p.dt);
        CUDA_CHECK(cudaDeviceSynchronize());

        downloadState(g, h, n, bodies);

        if (p.outputEvery > 0 && step % p.outputEvery == 0) writeSnapshot(out, step, bodies);
        std::fprintf(stderr, "[step %4d] %.3f ms\n", step, nowMs() - t0);
        nodes.clear();
    }
    writeSnapshot(out, p.numSteps, bodies);
    freeGpu(g);
}

// One tree build + GPU force pass, compared against the brute-force
// reference; reports average/max relative force error.
static void validateAccuracy(const std::vector<Body>& bodies, const SimParams& p) {
    const int n = (int)bodies.size();
    const int maxNodes = std::max(8 * n, 16);

    GpuBuffers g; allocGpu(g, n, maxNodes);
    HostStaging h;
    std::vector<OctreeNode> nodes;
    nodes.reserve(maxNodes);

    float cx, cy, cz, hw;
    computeBoundingBox(bodies, cx, cy, cz, hw);
    buildOctree(bodies, nodes, cx, cy, cz, hw);
    computeCenterOfMass(nodes);

    extractBodySoA(bodies, h);
    flattenNodesSoA(nodes, h);
    uploadAll(g, h, n, (int)nodes.size());

    launchForceKernel(g.nodeCx, g.nodeCy, g.nodeCz, g.nodeHalfWidth, g.nodeComX,
                       g.nodeComY, g.nodeComZ, g.nodeMass, g.nodeChildren, g.nodeIsLeaf,
                       g.nodeBodyIndex, g.posX, g.posY, g.posZ, n, p.theta, p.softening,
                       g.accX, g.accY, g.accZ);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> bhAx(n), bhAy(n), bhAz(n);
    CUDA_CHECK(cudaMemcpy(bhAx.data(), g.accX, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bhAy.data(), g.accY, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bhAz.data(), g.accZ, n * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> bfAx, bfAy, bfAz;
    bruteForceAccelerations(bodies, p.softening, bfAx, bfAy, bfAz);

    double sumRel = 0; float maxRel = 0; constexpr float EPS = 1e-8f;
    for (int i = 0; i < n; ++i) {
        float bfMag = std::sqrt(bfAx[i]*bfAx[i] + bfAy[i]*bfAy[i] + bfAz[i]*bfAz[i]);
        float dx = bhAx[i]-bfAx[i], dy = bhAy[i]-bfAy[i], dz = bhAz[i]-bfAz[i];
        float rel = std::sqrt(dx*dx+dy*dy+dz*dz) / std::max(bfMag, EPS);
        sumRel += rel; maxRel = std::max(maxRel, rel);
    }
    std::fprintf(stderr, "Accuracy vs brute-force: avg rel error=%.6f  max rel error=%.6f (theta=%.2f)\n",
                 sumRel / n, maxRel, p.theta);
    freeGpu(g);
}

// =============================================================================
// Input loading + CLI
// =============================================================================

// Format: first non-comment line = body count, then one line per body:
//   x y z vx vy vz mass
// Lines starting with '#' are skipped, so this also reads files written
// by writeSnapshot() above.
static std::vector<Body> loadBodies(const std::string& path) {
    std::ifstream in(path);
    if (!in) { std::fprintf(stderr, "[ERROR] cannot open input %s\n", path.c_str()); std::exit(EXIT_FAILURE); }
    std::vector<Body> bodies;
    std::string line;
    int expected = -1;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        if (expected == -1) { ss >> expected; if (expected > 0) bodies.reserve(expected); continue; }
        Body b{};
        if (!(ss >> b.x >> b.y >> b.z >> b.vx >> b.vy >> b.vz >> b.mass)) {
            std::fprintf(stderr, "[ERROR] malformed line: %s\n", line.c_str());
            std::exit(EXIT_FAILURE);
        }
        bodies.push_back(b);
    }
    return bodies;
}

static void printUsage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s <input_file> [output_file] [steps] [--validate]\n"
        "  input_file    body file: first line n, then 'x y z vx vy vz mass' per line\n"
        "  output_file   snapshot output path (default: output.txt)\n"
        "  steps         number of integration steps (default: 100)\n"
        "  --validate    check Barnes-Hut accuracy vs brute-force O(n^2) and exit\n",
        prog);
}

int main(int argc, char** argv) {
    if (argc < 2) { printUsage(argv[0]); return EXIT_FAILURE; }

    std::string inputPath = argv[1];
    std::string outputPath = "output.txt";
    SimParams p;
    bool validate = false;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--validate") validate = true;
        else if (i == 2) outputPath = arg;
        else if (i == 3) p.numSteps = std::atoi(arg.c_str());
    }

    std::vector<Body> bodies = loadBodies(inputPath);
    if (bodies.empty()) { std::fprintf(stderr, "[ERROR] no bodies loaded\n"); return EXIT_FAILURE; }
    std::fprintf(stderr, "Loaded %zu bodies | theta=%.2f dt=%.4f softening=%.3f steps=%d\n",
                 bodies.size(), p.theta, p.dt, p.softening, p.numSteps);

    if (validate) { validateAccuracy(bodies, p); return EXIT_SUCCESS; }

    double t0 = nowMs();
    runSimulation(bodies, p, outputPath);
    std::fprintf(stderr, "Total: %.2f ms. Output written to %s\n", nowMs() - t0, outputPath.c_str());
    return EXIT_SUCCESS;
}