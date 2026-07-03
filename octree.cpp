// =============================================================================
// octree.cpp -- see octree.hpp for full documentation of each function.
// =============================================================================
#include "octree.hpp"
#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <omp.h>

// Maximum insertion depth. halfWidth is cut in half every level, so after
// ~40 levels the cube is far smaller than any physically meaningful
// separation between bodies in single-precision float. This cap exists
// only to guard against pathological input (e.g. two bodies at the exact
// same coordinates), which is not a physically meaningful configuration
// for an N-body simulation anyway.
static constexpr int MAX_DEPTH = 40;

// -----------------------------------------------------------------------------
// computeBoundingBox -- OpenMP min/max reduction (see octree.hpp).
// -----------------------------------------------------------------------------
void computeBoundingBox(const std::vector<Body>& bodies, float& outCx,
                         float& outCy, float& outCz, float& outHalfWidth) {
    float minX = FLT_MAX, minY = FLT_MAX, minZ = FLT_MAX;
    float maxX = -FLT_MAX, maxY = -FLT_MAX, maxZ = -FLT_MAX;

    const int n = static_cast<int>(bodies.size());
#pragma omp parallel for schedule(static) reduction(min:minX,minY,minZ) reduction(max:maxX,maxY,maxZ)
    for (int i = 0; i < n; ++i) {
        const Body& b = bodies[i];
        minX = std::min(minX, b.x); maxX = std::max(maxX, b.x);
        minY = std::min(minY, b.y); maxY = std::max(maxY, b.y);
        minZ = std::min(minZ, b.z); maxZ = std::max(maxZ, b.z);
    }

    outCx = 0.5f * (minX + maxX);
    outCy = 0.5f * (minY + maxY);
    outCz = 0.5f * (minZ + maxZ);

    float extent = std::max({maxX - minX, maxY - minY, maxZ - minZ});
    // Small margin (1%) so bodies exactly on the boundary still fall
    // strictly inside a child octant, and a minimum floor so a
    // single-body or fully-coincident input doesn't produce a
    // zero-width root cube.
    outHalfWidth = 0.5f * extent * 1.01f;
    if (outHalfWidth < 1e-3f) outHalfWidth = 1e-3f;
}

// -----------------------------------------------------------------------------
// Internal helpers for buildOctree.
// -----------------------------------------------------------------------------
namespace {

int createNode(std::vector<OctreeNode>& nodes, float cx, float cy, float cz,
                float halfWidth) {
    if (nodes.size() == nodes.capacity()) {
        std::fprintf(stderr,
            "[FATAL] Octree node pool exhausted (capacity=%zu). Increase the "
            "reserved capacity (8 * maxBodies) in simulation.cpp.\n",
            nodes.capacity());
        std::exit(EXIT_FAILURE);
    }
    OctreeNode node{};
    node.cx = cx; node.cy = cy; node.cz = cz; node.halfWidth = halfWidth;
    node.comX = node.comY = node.comZ = node.mass = 0.0f;
    for (int i = 0; i < 8; ++i) node.children[i] = -1;
    node.bodyIndex = -1;
    node.isLeaf = true;
    nodes.push_back(node);
    return static_cast<int>(nodes.size()) - 1;
}

// Which of the 8 octants does `b` fall into, relative to `node`'s center?
inline int octantOf(const OctreeNode& node, const Body& b) {
    int idx = 0;
    if (b.x > node.cx) idx |= 1;
    if (b.y > node.cy) idx |= 2;
    if (b.z > node.cz) idx |= 4;
    return idx;
}

// Center/half-width of the child cube for a given octant of `parent`.
inline void childBounds(const OctreeNode& parent, int octant, float& cx,
                         float& cy, float& cz, float& hw) {
    hw = parent.halfWidth * 0.5f;
    cx = parent.cx + ((octant & 1) ? hw : -hw);
    cy = parent.cy + ((octant & 2) ? hw : -hw);
    cz = parent.cz + ((octant & 4) ? hw : -hw);
}

// Recursive insertion. nodeIdx must already exist in `nodes`. Because
// `nodes` is pre-reserved to its full worst-case capacity by the caller,
// push_back() inside createNode() never reallocates, so it is safe to
// re-read nodes[nodeIdx] after recursive calls / node creation.
void insertBody(std::vector<OctreeNode>& nodes, int nodeIdx,
                 const std::vector<Body>& bodies, int bodyIdx, int depth) {
    if (depth >= MAX_DEPTH) {
        // Pathological case (near-duplicate positions). Drop silently
        // rather than recurse forever; documented limitation (see
        // MAX_DEPTH comment above).
        return;
    }

    if (nodes[nodeIdx].isLeaf) {
        if (nodes[nodeIdx].bodyIndex == -1) {
            // Empty leaf: place the body here directly, and seed this
            // leaf's mass/COM from the single body it now holds. This
            // means computeCenterOfMass() never needs to look at
            // `bodies` at all -- leaves already carry their own mass/COM.
            OctreeNode& node = nodes[nodeIdx];
            node.bodyIndex = bodyIdx;
            node.mass = bodies[bodyIdx].mass;
            node.comX = bodies[bodyIdx].x;
            node.comY = bodies[bodyIdx].y;
            node.comZ = bodies[bodyIdx].z;
            return;
        }

        // Occupied leaf: subdivide -- push the existing body down into a
        // child, then fall through to insert the new body the normal
        // (internal-node) way below.
        int existingBody = nodes[nodeIdx].bodyIndex;
        nodes[nodeIdx].bodyIndex = -1;
        nodes[nodeIdx].isLeaf = false;
        nodes[nodeIdx].mass = 0.0f; // will be recomputed by computeCenterOfMass()

        int octant = octantOf(nodes[nodeIdx], bodies[existingBody]);
        float cx, cy, cz, hw;
        childBounds(nodes[nodeIdx], octant, cx, cy, cz, hw);
        int childIdx = createNode(nodes, cx, cy, cz, hw);
        nodes[nodeIdx].children[octant] = childIdx;
        insertBody(nodes, childIdx, bodies, existingBody, depth + 1);
        // fall through to insert the new body below (node is now internal)
    }

    int octant = octantOf(nodes[nodeIdx], bodies[bodyIdx]);
    int childIdx = nodes[nodeIdx].children[octant];
    if (childIdx == -1) {
        float cx, cy, cz, hw;
        childBounds(nodes[nodeIdx], octant, cx, cy, cz, hw);
        childIdx = createNode(nodes, cx, cy, cz, hw);
        nodes[nodeIdx].children[octant] = childIdx;
    }
    insertBody(nodes, childIdx, bodies, bodyIdx, depth + 1);
}

} // namespace

// -----------------------------------------------------------------------------
// buildOctree -- see octree.hpp.
// -----------------------------------------------------------------------------
void buildOctree(const std::vector<Body>& bodies, std::vector<OctreeNode>& nodes,
                  float rootCx, float rootCy, float rootCz, float rootHalfWidth) {
    nodes.clear();
    createNode(nodes, rootCx, rootCy, rootCz, rootHalfWidth); // root = index 0

    const int n = static_cast<int>(bodies.size());
    for (int i = 0; i < n; ++i) {
        insertBody(nodes, 0, bodies, i, 0);
    }
}

// -----------------------------------------------------------------------------
// computeCenterOfMass -- see octree.hpp.
// -----------------------------------------------------------------------------
namespace {

// Post-order aggregation for the subtree rooted at `idx`. Leaves already
// carry correct mass/COM (set during insertion), so this only needs to
// combine internal nodes bottom-up.
void aggregateRecursive(std::vector<OctreeNode>& nodes, int idx) {
    if (nodes[idx].isLeaf) return;

    for (int c = 0; c < 8; ++c) {
        int childIdx = nodes[idx].children[c];
        if (childIdx != -1) aggregateRecursive(nodes, childIdx);
    }

    // Accumulate in double to avoid precision loss when summing many
    // small masses into one large aggregate (the one deliberate
    // float->double->float exception in this project).
    double sumMass = 0.0, sumX = 0.0, sumY = 0.0, sumZ = 0.0;
    for (int c = 0; c < 8; ++c) {
        int childIdx = nodes[idx].children[c];
        if (childIdx == -1) continue;
        const OctreeNode& child = nodes[childIdx];
        sumMass += child.mass;
        sumX += static_cast<double>(child.mass) * child.comX;
        sumY += static_cast<double>(child.mass) * child.comY;
        sumZ += static_cast<double>(child.mass) * child.comZ;
    }

    OctreeNode& node = nodes[idx];
    node.mass = static_cast<float>(sumMass);
    if (sumMass > 0.0) {
        node.comX = static_cast<float>(sumX / sumMass);
        node.comY = static_cast<float>(sumY / sumMass);
        node.comZ = static_cast<float>(sumZ / sumMass);
    }
}

} // namespace

void computeCenterOfMass(std::vector<OctreeNode>& nodes) {
    if (nodes.empty() || nodes[0].isLeaf) return; // 0 or 1 body: nothing to aggregate

    // Parallelize across the root's (up to 8) top-level subtrees -- these
    // are independent, giving real (if coarse-grained) OpenMP parallelism
    // without needing a general task-spawning framework.
#pragma omp parallel
    {
#pragma omp single
        {
            for (int c = 0; c < 8; ++c) {
                int childIdx = nodes[0].children[c];
                if (childIdx == -1) continue;
#pragma omp task firstprivate(childIdx)
                aggregateRecursive(nodes, childIdx);
            }
#pragma omp taskwait
        }
    }

    // Finally combine the root itself from its now-fully-aggregated children.
    double sumMass = 0.0, sumX = 0.0, sumY = 0.0, sumZ = 0.0;
    for (int c = 0; c < 8; ++c) {
        int childIdx = nodes[0].children[c];
        if (childIdx == -1) continue;
        const OctreeNode& child = nodes[childIdx];
        sumMass += child.mass;
        sumX += static_cast<double>(child.mass) * child.comX;
        sumY += static_cast<double>(child.mass) * child.comY;
        sumZ += static_cast<double>(child.mass) * child.comZ;
    }
    nodes[0].mass = static_cast<float>(sumMass);
    if (sumMass > 0.0) {
        nodes[0].comX = static_cast<float>(sumX / sumMass);
        nodes[0].comY = static_cast<float>(sumY / sumMass);
        nodes[0].comZ = static_cast<float>(sumZ / sumMass);
    }
}

// -----------------------------------------------------------------------------
// resetTree -- see octree.hpp.
// -----------------------------------------------------------------------------
void resetTree(std::vector<OctreeNode>& nodes) {
    nodes.clear();
}
