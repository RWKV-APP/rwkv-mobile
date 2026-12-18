#include "../../../src/backends/metal/ios_hybrid/metal_policy.hpp"
#include <cassert>
#include <filesystem>
#include <sys/wait.h>

using namespace rwkvmobile::apple_metal;

int main() {
    static_assert(!eligible(false, 8ULL << 30, false));
    static_assert(!eligible(true, 0, false));
    static_assert(!eligible(true, mainBytes - 1, false));
    static_assert(eligible(true, mainBytes, false));
    static_assert(!eligible(true, mainBytes, true));
    static_assert(eligible(true, mainBytes + draftBytes, true));

    char tmp[] = "./metal-test-XXXXXX";
    assert(mkdtemp(tmp));
    std::filesystem::path root(tmp), path = root / "load";
    assert(!LoadGuard::canStartAutomatically(nullptr));
    assert(LoadGuard::canStartAutomatically(path.c_str()));
    {
        LoadGuard first, other;
        assert(!first.begin(nullptr));
        assert(first.begin(path.c_str()));
        assert(!other.begin(path.c_str()));
        assert(!LoadGuard::canStartAutomatically(path.c_str()));
    }
    assert(LoadGuard::canStartAutomatically(path.c_str()));

    // _exit skips all destructors, as when iOS terminates the app mid-load.
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        LoadGuard load;
        _exit(load.begin(path.c_str()) ? 0 : 1);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(!LoadGuard::canStartAutomatically(path.c_str()));
    LoadGuard retry;
    assert(retry.begin(path.c_str()));
    retry.finish(false);
    assert(!LoadGuard::canStartAutomatically(path.c_str()));
    assert(retry.begin(path.c_str()));
    retry.finish(true);
    assert(LoadGuard::canStartAutomatically(path.c_str()));
    auto link = root / "alias";
    std::filesystem::create_symlink(path.filename(), link);
    assert(!LoadGuard::canStartAutomatically(link.c_str()));
    assert(!retry.begin(link.c_str()));
    assert(std::filesystem::remove(link));
    assert(std::filesystem::remove(path));
    assert(std::filesystem::remove(root));
}
