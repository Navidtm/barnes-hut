// =============================================================================
// simulation.hpp
//
// Ties the CPU octree code (octree.hpp) and the GPU kernels
// (cuda_kernels.cuh) together into the per-step pipeline, plus a brute-force
// O(n^2) reference used only for validating Barnes-Hut accuracy.
// =============================================================================
#ifndef SIMULATION_HPP
#define SIMULATION_HPP

#include "octree.hpp"
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// SimParams: every tunable simulation constant, gathered in one place.
//
// Defaults are documented next to each field (see simulation.cpp for the
// definitions actually used); values follow standard practice for
// classroom / demo Barnes-Hut implementations:
//
//   theta      -- Barnes-Hut opening angle. 0.5 is the traditional choice
//                 popularized by Barnes & Hut (1986); balances accuracy
//                 (average relative force error ~1%, see validation plan)
//                 against how aggressively distant nodes get approximated.
//                 Smaller = more accurate but slower (closer to brute force
//                 as theta -> 0); larger = faster but less accurate.
//   dt         -- integration timestep. Kept small relative to the
//                 characteristic dynamical timescale of the system so the
//                 symplectic Euler integrator stays stable; 0.001 in the
//                 code's internal units is a conservative default for the
//                 sample inputs provided.
//   softening  -- Plummer-style softening length, added in quadrature to
//                 the distance in every force calculation. Prevents force
//                 singularities (and numerical blow-up) when two bodies
//                 pass very close to each other. Chosen as a small
//                 fraction of the typical inter-body spacing for the
//                 sample inputs.
//   numSteps   -- total number of integration steps to run.
//   numBodies  -- filled in automatically from the loaded input file.
// -----------------------------------------------------------------------------
struct SimParams {
    float theta = 0.5f;
    float dt = 0.001f;
    float softening = 0.05f;
    int numSteps = 100;
    int numBodies = 0;
    int outputEveryNSteps = 10; // 0 = only write final state
};

// -----------------------------------------------------------------------------
// runSimulation
//
// Purpose:    Run the full hybrid Barnes-Hut simulation for params.numSteps
//             steps, writing snapshots to outputPath periodically.
// Algorithm:  Per step: CPU builds the octree (bounding box -> insertion ->
//             center-of-mass, all in octree.cpp/OpenMP), the flattened node
//             array + body positions are uploaded to the GPU, the CUDA
//             force kernel computes accelerations via tree traversal, and
//             the CUDA integration kernel advances positions/velocities.
//             See cuda_kernels.cuh for kernel-level detail.
// Complexity: O(numSteps * n log n).
// Threading:  CPU stages parallel via OpenMP; GPU stages parallel via CUDA;
//             the two are sequential *within* a step (GPU waits for the
//             CPU-built tree; CPU waits for the GPU's updated positions
//             before building next step's tree).
// Inputs:     bodies (initial state), params, outputPath (file to append
//             snapshots to).
// Outputs:    bodies is left holding the final simulation state; snapshots
//             written to outputPath along the way.
// -----------------------------------------------------------------------------
void runSimulation(std::vector<Body>& bodies, const SimParams& params,
                    const std::string& outputPath);

// -----------------------------------------------------------------------------
// bruteForceAccelerations
//
// Purpose:    Reference O(n^2) direct-summation force calculation, used
//             only to validate Barnes-Hut accuracy (never used in the main
//             simulation loop -- far too slow for that at any interesting
//             n). Deliberately simple/obviously-correct: no tree, no
//             approximation, so it can serve as ground truth.
// Algorithm:  For every body i, sum the softened gravitational
//             contribution of every other body j != i.
// Complexity: O(n^2).
// Threading:  OpenMP parallel over the outer loop (each body's total force
//             is independent of every other body's -- embarrassingly
//             parallel, no synchronization needed).
// Inputs:     bodies, softening.
// Outputs:    accX/accY/accZ vectors (size == bodies.size()), overwritten.
// -----------------------------------------------------------------------------
void bruteForceAccelerations(const std::vector<Body>& bodies, float softening,
                              std::vector<float>& accX, std::vector<float>& accY,
                              std::vector<float>& accZ);

// -----------------------------------------------------------------------------
// validateAccuracy
//
// Purpose:    Build one Barnes-Hut tree for the given bodies, compute
//             accelerations both via Barnes-Hut (CPU tree + GPU force
//             kernel) and via bruteForceAccelerations(), and report the
//             average and maximum relative force error across all bodies.
// Complexity: O(n log n) [Barnes-Hut] + O(n^2) [brute-force reference].
// Inputs:     bodies, params (theta/softening used for the BH pass).
// Outputs:    outAvgRelError, outMaxRelError (by reference).
// -----------------------------------------------------------------------------
void validateAccuracy(const std::vector<Body>& bodies, const SimParams& params,
                       float& outAvgRelError, float& outMaxRelError);

#endif // SIMULATION_HPP
