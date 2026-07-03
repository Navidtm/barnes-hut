// =============================================================================
// octree.hpp
//
// Body and Barnes-Hut octree node representation, plus the CPU-side
// (OpenMP-parallel where applicable) functions that build the tree for one
// simulation step:
//
//   computeBoundingBox()  -- OpenMP reduction over all bodies
//   buildOctree()         -- sequential insertion (data-dependent, CPU only)
//   computeCenterOfMass() -- OpenMP-parallel bottom-up reduction
//   resetTree()           -- reuse the node pool without reallocating
//
// Design notes:
//  - Bodies are plain structs stored in a std::vector<Body> (AoS on the
//    host; converted to SoA float arrays right before GPU upload in
//    simulation.cpp, which is the only place that actually needs
//    coalesced GPU layout).
//  - OctreeNode stores child *indices* into a single std::vector<OctreeNode>
//    rather than pointers. This means the node array can be uploaded to
//    the GPU as-is (indices are valid device-side; pointers would not be),
//    with no separate "flatten" step or class needed.
//  - The node vector is reserved once for 8 * maxBodies nodes, which is a
//    safe upper bound on Barnes-Hut octree size in 3D (see buildOctree()
//    comment for the justification). This keeps tree construction
//    allocation-free after startup.
// =============================================================================
#ifndef OCTREE_HPP
#define OCTREE_HPP

#include <vector>

// -----------------------------------------------------------------------------
// Body: one simulated particle. Kept as a simple struct (AoS) on the host
// for readability; GPU code works on separate flat float arrays extracted
// from a std::vector<Body> immediately before upload (see simulation.cpp).
// -----------------------------------------------------------------------------
struct Body {
    float x, y, z;      // position
    float vx, vy, vz;   // velocity
    float mass;         // mass
};

// -----------------------------------------------------------------------------
// OctreeNode: one node of the Barnes-Hut octree.
//
// - (cx, cy, cz, halfWidth) define the node's cubic bounding region.
// - (comX, comY, comZ, mass) are the aggregated center of mass and total
//   mass of all bodies in the node's subtree (computed by
//   computeCenterOfMass(), *after* the tree is fully built).
// - children[8] holds indices into the shared node vector, or -1 if that
//   octant is empty. Using indices (not pointers) means this struct can be
//   memcpy'd/uploaded to the GPU directly.
// - bodyIndex is only meaningful for a leaf holding exactly one body
//   (index into the bodies vector); -1 otherwise.
// - isLeaf is true until a node receives a second body, at which point it
//   is subdivided (lazy subdivision -- children are only created on
//   demand, keeping the tree close to O(n) nodes rather than wasting space
//   on empty octants).
// -----------------------------------------------------------------------------
struct OctreeNode {
    float cx, cy, cz, halfWidth;
    float comX, comY, comZ, mass;
    int children[8];
    int bodyIndex;
    bool isLeaf;
};

// -----------------------------------------------------------------------------
// computeBoundingBox
//
// Purpose:    Find a cubic bounding region that contains every body, used
//             as the root node's extent.
// Algorithm:  Single-pass min/max reduction over all body coordinates; the
//             cube is centered on the midpoint of the bounding box, with
//             half-width equal to the largest extent on any axis (times a
//             small margin so bodies exactly on the boundary still fall
//             strictly inside a child octant).
// Complexity: O(n).
// Threading:  OpenMP parallel reduction (schedule(static) -- uniform
//             per-body cost, so static scheduling minimizes overhead).
// Outputs:    outCx, outCy, outCz, outHalfWidth (by reference).
// -----------------------------------------------------------------------------
void computeBoundingBox(const std::vector<Body>& bodies, float& outCx,
                         float& outCy, float& outCz, float& outHalfWidth);

// -----------------------------------------------------------------------------
// buildOctree
//
// Purpose:    Insert every body into the octree, growing `nodes` as needed.
// Algorithm:  Sequential top-down insertion per body: descend from the
//             root, choosing the octant containing the body's position at
//             each level, subdividing a leaf the moment it would hold a
//             second body. This is inherently sequential -- one insertion
//             can create nodes that the very next insertion must see, so
//             it deliberately runs single-threaded on the CPU rather than
//             being forced onto OpenMP or CUDA (see design doc for the
//             cost/benefit discussion of a lock-free GPU tree build).
// Complexity: O(n log n) average for roughly uniformly distributed bodies.
// Threading:  Single-threaded by design.
// Node bound: A 3D Barnes-Hut tree has at most ~8n internal+leaf nodes for
//             n bodies (each body can force at most one chain of
//             subdivisions down to a unique octant). `nodes` must be
//             reserve()'d by the caller to at least 8 * bodies.size()
//             before calling this function; buildOctree will assert if
//             that bound is ever exceeded.
// Inputs:     bodies       -- all simulated bodies (not modified)
//             rootCx/Cy/Cz/halfWidth -- bounding cube from
//                             computeBoundingBox()
// Outputs:    nodes        -- cleared and rebuilt in place; nodes[0] is the
//                             root after this call returns.
// -----------------------------------------------------------------------------
void buildOctree(const std::vector<Body>& bodies, std::vector<OctreeNode>& nodes,
                  float rootCx, float rootCy, float rootCz, float rootHalfWidth);

// -----------------------------------------------------------------------------
// computeCenterOfMass
//
// Purpose:    Aggregate mass and center of mass for every internal node,
//             bottom-up, from the leaves already populated by
//             buildOctree().
// Algorithm:  Post-order traversal: mass = sum(child.mass), com =
//             sum(child.mass * child.com) / mass. Deferred until after the
//             full tree is built so it can be parallelized independently
//             of insertion order.
// Complexity: O(n) -- one pass over the O(n) node array.
// Threading:  OpenMP parallel over the top-level children of the root (a
//             small, fixed fan-out of independent subtrees); each subtree
//             is then reduced recursively, single-threaded, once inside a
//             task. This keeps the implementation simple (no nested
//             task-spawning framework) while still getting real
//             parallelism from independent subtrees. Internally uses a
//             double accumulator for the weighted sum before storing the
//             final result back as float, to avoid precision loss when
//             aggregating many small masses into a large one (the one
//             deliberate float->double->float exception in this project;
//             everything else is float per the assignment's requirement).
// Inputs/Outputs: nodes -- comX/comY/comZ/mass fields filled in place.
// -----------------------------------------------------------------------------
void computeCenterOfMass(std::vector<OctreeNode>& nodes);

// -----------------------------------------------------------------------------
// resetTree
//
// Purpose:   Prepare the node pool for the next simulation step without
//            releasing its allocated capacity.
// Algorithm: nodes.clear() (size -> 0, capacity unchanged).
// Complexity: O(1) (amortized -- destructors for a trivially-destructible
//            struct are no-ops).
// Threading:  Single-threaded (trivial).
// -----------------------------------------------------------------------------
void resetTree(std::vector<OctreeNode>& nodes);

#endif // OCTREE_HPP
