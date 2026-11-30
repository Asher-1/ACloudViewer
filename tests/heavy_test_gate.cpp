// Execution-policy gate owned by the root tests module. Every registered
// command runs through this gate so a bare `ctest` run stays a fast hermetic
// unit gate: commands listed in the configure-time heavy-test manifest (the
// registrations outside test-ci) exit 77 (the CTest SKIP_RETURN_CODE) before
// the real command starts unless CLOUDVIEWER_TEST_RUN_HEAVY is set.
// tests/Run.cmake sets that variable for every explicit profile/group entry;
// a focused manual run can export the same variable.
//
// argv: <heavy-test manifest> <test name> <command...>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {
bool opt_in_enabled() {
    const char* value = std::getenv("CLOUDVIEWER_TEST_RUN_HEAVY");
    if (!value || !*value) {
        return false;
    }
    return std::strcmp(value, "0") != 0 && std::strcmp(value, "OFF") != 0 &&
           std::strcmp(value, "FALSE") != 0 && std::strcmp(value, "NO") != 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
                     "heavy_test_gate: expected <manifest> <test> <command...>\n");
        return 2;
    }
    std::ifstream manifest(argv[1]);
    if (!manifest) {
        std::fprintf(stderr, "heavy_test_gate: cannot open manifest %s\n",
                     argv[1]);
        return 2;
    }
    bool heavy = false;
    std::string line;
    while (std::getline(manifest, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line == argv[2]) {
            heavy = true;
            break;
        }
    }
    if (heavy && !opt_in_enabled()) {
        std::printf(
            "Skipping capability test without explicit opt-in (set "
            "CLOUDVIEWER_TEST_RUN_HEAVY=1 or use tests/Run.cmake "
            "PROFILE=model|gpu|graphics|all): %s\n",
            argv[2]);
        return 77;
    }
    // Replace the gate process so CTest observes the real command's exit
    // status, signals and runtime directly.
#ifdef _WIN32
    _execvp(argv[3], argv + 3);
#else
    execvp(argv[3], argv + 3);
#endif
    std::perror(argv[3]);
    return 127;
}