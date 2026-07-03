# Barnes-Hut Hybrid N-Body Simulation (CPU/OpenMP + GPU/CUDA)

A minimal, hybrid Barnes-Hut N-body simulator for Google Colab (Tesla T4).

- **CPU (OpenMP):** octree construction (bounding box, insertion, center-of-mass reduction) — see `octree.cpp`.
- **GPU (CUDA):** force computation via tree traversal + integration — see `cuda_kernels.cu`.
- **Glue:** `simulation.cpp` owns the persistent GPU buffers and drives the per-step pipeline; `main.cpp` is the CLI entry point.

## Files

| File                                   | Purpose                                                                     |
| -------------------------------------- | --------------------------------------------------------------------------- |
| `main.cpp`                             | CLI args, input file loading, program entry point                           |
| `octree.hpp` / `octree.cpp`            | `Body`/`OctreeNode` structs, CPU tree build + COM (OpenMP)                  |
| `simulation.hpp` / `simulation.cpp`    | `SimParams`, GPU buffer lifetime, per-step pipeline, brute-force validation |
| `cuda_kernels.cuh` / `cuda_kernels.cu` | Force kernel (tree traversal) + integration kernel                          |
| `utils.hpp`                            | `CUDA_CHECK` macro, `TIMER_START/END` macros, small math helpers            |
| `data/input_1000.txt`                  | 1000-body sample input (random sphere distribution)                         |
| `data/input_small.txt`                 | 20-body input for quick smoke tests                                         |

## Build (on Google Colab)

```bash
!nvidia-smi   # confirm you have a GPU runtime (should show a T4 by default)
!make         # builds ./bin/barnes_hut
```

If Colab hands you a different GPU (e.g. A100/L4 on Colab Pro), rebuild with the matching architecture:

```bash
!make clean && make ARCH=sm_80   # A100
```

## Run

```bash
!./bin/barnes_hut --input data/input_1000.txt --output output.txt --steps 100
```

Options:

```
--input <file>       Input body file (required)
--output <file>      Output snapshot file (default: output.txt)
--steps <n>          Number of integration steps (default: 100)
--theta <f>          Barnes-Hut opening angle (default: 0.5)
--dt <f>             Timestep (default: 0.001)
--softening <f>      Softening length (default: 0.05)
--output-every <n>   Write a snapshot every n steps (default: 10)
--validate           Run accuracy check vs brute-force O(n^2) and exit
```

Or simply:

```bash
!make run          # builds + runs with the 1000-body sample
!make validate     # builds + runs the accuracy check vs brute-force
```

## Input format

```
<n>
x y z vx vy vz mass      (one line per body)
...
```

Lines starting with `#` are skipped, so the same parser can also read files this program itself writes as output (e.g. to inspect or restart from a snapshot).

## Design choices (short version)

- **theta = 0.5** — standard Barnes & Hut default; ~1% average relative force error (empirically confirmed, see `--validate`).
- **softening = 0.05** — small fraction of typical inter-body spacing; avoids force singularities at close encounters.
- **dt = 0.001** — conservative default for the sample inputs' scale.
- **Symplectic (semi-implicit) Euler integration** (`v += a*dt; x += v*dt`) — simpler than full leapfrog KDK (no half-step velocity bookkeeping across steps needed), while still being symplectic (bounded long-term energy error), with exactly one force evaluation per step.
- **`float` everywhere**, except the center-of-mass summation, which accumulates in `double` internally before storing back as `float` — summing many small masses into one aggregate is a textbook case of float precision loss, and this is a narrowly-scoped, explicitly documented exception.
- **CPU builds the tree (sequential), GPU does force + integration** — tree insertion is inherently data-dependent/sequential; force evaluation and integration are embarrassingly parallel and dominate runtime cost, so that's where GPU throughput matters most.
- **Two CUDA kernels, exactly two launches per step** — keeps kernel-launch overhead minimal while keeping the irregular (tree traversal) and regular (integration) memory-access patterns cleanly separated.
- **Node pool:** `std::vector<OctreeNode>` reserved once to `8 * numBodies` (proven worst-case bound for a 3D Barnes-Hut tree), so tree construction never reallocates mid-run.
- **Pinned host memory** (`cudaMallocHost`) for all per-step transfer buffers — meaningfully faster `cudaMemcpy` than pageable memory, which matters since the tree is re-uploaded every step.

## Validating accuracy

```bash
!./bin/barnes_hut --input data/input_1000.txt --validate
```

This builds one Barnes-Hut tree, computes forces both via Barnes-Hut and via a brute-force O(n²) CPU reference (`bruteForceAccelerations` in `simulation.cpp`), and reports average and maximum relative force error. Try different `--theta` values to see the accuracy/performance tradeoff directly.
