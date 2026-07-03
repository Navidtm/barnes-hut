// =============================================================================
// main.cpp
//
// Program entry point: parses CLI arguments, loads bodies from a simple
// text input file, runs either the full simulation or a one-shot accuracy
// validation against the brute-force O(n^2) reference, and reports timing.
//
// Input file format (deliberately simple, reusable, easy to generate):
//
//   <n>
//   x y z vx vy vz mass       (one line per body, n lines total)
//   x y z vx vy vz mass
//   ...
//
// Lines starting with '#' are treated as comments and skipped, so the same
// parser can also read files written by writeSnapshot() (simulation.cpp)
// for e.g. restarting a run from a saved state -- one input format serves
// both initial conditions and inspection of intermediate output.
// =============================================================================
#include "octree.hpp"
#include "simulation.hpp"
#include "utils.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<Body> loadBodies(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "[ERROR] Could not open input file: %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }

    std::vector<Body> bodies;
    std::string line;
    int expectedCount = -1;

    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;

        std::istringstream ss(line);
        if (expectedCount == -1) {
            ss >> expectedCount;
            if (expectedCount > 0) bodies.reserve(expectedCount);
            continue;
        }

        Body b{};
        if (!(ss >> b.x >> b.y >> b.z >> b.vx >> b.vy >> b.vz >> b.mass)) {
            std::fprintf(stderr, "[ERROR] Malformed input line: %s\n", line.c_str());
            std::exit(EXIT_FAILURE);
        }
        bodies.push_back(b);
    }

    if (expectedCount != -1 && static_cast<int>(bodies.size()) != expectedCount) {
        std::fprintf(stderr,
            "[WARN] Input header declared %d bodies but %zu were read.\n",
            expectedCount, bodies.size());
    }
    return bodies;
}

void printUsage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --input <file> [options]\n"
        "Options:\n"
        "  --input <file>       Input body file (required)\n"
        "  --output <file>      Output snapshot file (default: output.txt)\n"
        "  --steps <n>          Number of integration steps (default: 100)\n"
        "  --theta <f>          Barnes-Hut opening angle (default: 0.5)\n"
        "  --dt <f>             Timestep (default: 0.001)\n"
        "  --softening <f>      Softening length (default: 0.05)\n"
        "  --output-every <n>   Write a snapshot every n steps (default: 10)\n"
        "  --validate           Run accuracy check vs brute-force and exit\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    std::string inputPath;
    std::string outputPath = "output.txt";
    SimParams params;
    bool validateMode = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto nextArg = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[ERROR] Missing value for %s\n", flag);
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };

        if (arg == "--input") inputPath = nextArg("--input");
        else if (arg == "--output") outputPath = nextArg("--output");
        else if (arg == "--steps") params.numSteps = std::atoi(nextArg("--steps").c_str());
        else if (arg == "--theta") params.theta = std::atof(nextArg("--theta").c_str());
        else if (arg == "--dt") params.dt = std::atof(nextArg("--dt").c_str());
        else if (arg == "--softening") params.softening = std::atof(nextArg("--softening").c_str());
        else if (arg == "--output-every") params.outputEveryNSteps = std::atoi(nextArg("--output-every").c_str());
        else if (arg == "--validate") validateMode = true;
        else if (arg == "--help") { printUsage(argv[0]); return EXIT_SUCCESS; }
        else {
            std::fprintf(stderr, "[ERROR] Unknown argument: %s\n", arg.c_str());
            printUsage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (inputPath.empty()) {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }

    std::vector<Body> bodies = loadBodies(inputPath);
    if (bodies.empty()) {
        std::fprintf(stderr, "[ERROR] No bodies loaded from %s\n", inputPath.c_str());
        return EXIT_FAILURE;
    }
    params.numBodies = static_cast<int>(bodies.size());

    std::fprintf(stderr,
        "Loaded %d bodies from %s | theta=%.3f dt=%.5f softening=%.4f steps=%d\n",
        params.numBodies, inputPath.c_str(), params.theta, params.dt,
        params.softening, params.numSteps);

    if (validateMode) {
        float avgErr = 0.0f, maxErr = 0.0f;
        TIMER_START(validate);
        validateAccuracy(bodies, params, avgErr, maxErr);
        TIMER_END(validate, "validation");
        std::fprintf(stderr,
            "Accuracy vs brute-force O(n^2): avg relative error = %.6f, "
            "max relative error = %.6f (theta=%.3f)\n",
            avgErr, maxErr, params.theta);
        return EXIT_SUCCESS;
    }

    TIMER_START(total);
    runSimulation(bodies, params, outputPath);
    TIMER_END(total, "total simulation");

    std::fprintf(stderr, "Done. Final state written to %s\n", outputPath.c_str());
    return EXIT_SUCCESS;
}
