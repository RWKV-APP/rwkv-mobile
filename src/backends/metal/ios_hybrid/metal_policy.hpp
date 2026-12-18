#pragma once

#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rwkvmobile::apple_metal {
// Conservative admission budgets for the 2.9B Q6 provider. Account for
// working buffers, not just the on-disk size. The draft uses a second model.
constexpr uint64_t mainBytes = 3ULL << 30;
constexpr uint64_t draftBytes = 1ULL << 30;

constexpr bool eligible(bool apple7, uint64_t available, bool speculative) {
    return apple7 && available >= mainBytes + (speculative ? draftBytes : 0);
}

// Keep one byte in Application Support while a Metal load is in flight.
// An abrupt exit drops the lock but leaves the byte for the next launch.
// No model path, user data or device identifier is persisted.
class LoadGuard {
    int fd = -1;
    bool wasInterrupted = false;

    bool set(bool active) const {
        return ftruncate(fd, active ? 1 : 0) == 0 && fsync(fd) == 0;
    }
public:
    LoadGuard() = default;
    LoadGuard(const LoadGuard &) = delete;
    LoadGuard &operator=(const LoadGuard &) = delete;
    ~LoadGuard() { finish(false); }

    static bool canStartAutomatically(const char *file) {
        struct stat info{};
        if (!file) return false;
        if (lstat(file, &info) != 0) return errno == ENOENT;
        return S_ISREG(info.st_mode) && info.st_size == 0;
    }

    bool begin(const char *file) {
        if (fd >= 0 || !file) return false;
        int handle = open(file, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (handle < 0) return false;
        struct stat info{};
        if (flock(handle, LOCK_EX | LOCK_NB) != 0 || fstat(handle, &info) != 0 ||
            !S_ISREG(info.st_mode) || info.st_nlink != 1) {
            close(handle);
            return false;
        }
        fd = handle;
        wasInterrupted = info.st_size != 0;
        if (set(true)) return true;
        finish(false);
        return false;
    }

    // A failed manual retry must not undo recovery from a previous crash.
    void finish(bool loaded) {
        if (fd < 0) return;
        if (loaded || !wasInterrupted) set(false);
        close(fd);
        fd = -1;
    }
};

bool beginLoad(LoadGuard &guard, bool speculative);
} // namespace rwkvmobile::apple_metal
