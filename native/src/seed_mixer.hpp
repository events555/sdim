// The mixing steps of NumPy's SeedSequence.
#pragma once

#include <cstdint>

namespace sdim_native {

struct SeedMixer {
    uint32_t hash_const = 0x43b0d7e5u;

    uint32_t hashmix(uint32_t v) {
        v ^= hash_const;
        hash_const *= 0x931e8875u;
        v *= hash_const;
        return v ^ (v >> 16);
    }

    static uint32_t mix(uint32_t a, uint32_t b) {
        const uint32_t r = 0xca01f9ddu * a - 0x4973f715u * b;
        return r ^ (r >> 16);
    }
};

}  // namespace sdim_native
