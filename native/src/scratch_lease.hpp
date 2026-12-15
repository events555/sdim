// Working memory kept per thread between calls.  A fresh large vector comes from mmap (glibc's
// threshold moves with the heap's history), so a call that allocates its working vectors afresh
// faults their pages in every time; kept vectors keep their pages.  Only the capacities carry
// over: each user fills a vector before reading it, so results do not depend on what was kept.
#pragma once

#include <cstddef>
#include <vector>

namespace sdim_native {

// The thread's S while no other lease of this thread holds it (a call inside a call gets a fresh S
// of its own).  On release, S::trim() frees what S keeps beyond its bound.
template <class S>
class ScratchLease {
public:
    ScratchLease() {
        thread_local S kept;
        thread_local bool busy = false;
        if (busy) {
            s_ = &local_;
            flag_ = nullptr;
        } else {
            s_ = &kept;
            flag_ = &busy;
            busy = true;
        }
    }
    ~ScratchLease() {
        s_->trim();
        if (flag_ != nullptr) *flag_ = false;
    }
    ScratchLease(const ScratchLease&) = delete;
    ScratchLease& operator=(const ScratchLease&) = delete;
    S& operator*() { return *s_; }
    S* operator->() { return s_; }

private:
    S local_;
    S* s_;
    bool* flag_;
};

// Frees every vector in `all` when their capacities, in bytes, add up to more than `bound`.
template <class... V>
void trim_vectors(std::size_t bound, V&... all) {
    const std::size_t bytes = (std::size_t(0) + ... + (all.capacity() * sizeof(typename V::value_type)));
    if (bytes > bound) (V().swap(all), ...);
}

constexpr std::size_t kScratchBound = std::size_t(64) << 20;

}  // namespace sdim_native
