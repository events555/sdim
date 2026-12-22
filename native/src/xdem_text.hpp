// Tokens of xdem and DEM text, shared by the readers of module.cpp and xdem_read.cpp.
#pragma once

#include <nanobind/nanobind.h>

#include <array>
#include <cstdint>
#include <functional>
#include <string_view>

namespace sdim_native {

// A canonical, nonnegative XDEM column or axis index. Leave diagnostics to Python.
inline bool xdem_index(const char*& at, const char* end, int limit, int& value) {
    if (at == end || *at < '0' || *at > '9') return false;
    const char* next = at;
    int64_t index = 0;
    do {
        // Each accepted prefix is below the 32-bit limit before the next multiply.
        index = index * 10 + (*next++ - '0');
        if (index >= limit) return false;
    } while (next != end && *next >= '0' && *next <= '9');
    if (*at == '0' && next != at + 1) return false;
    value = static_cast<int>(index);
    at = next;
    return true;
}

struct XdemProbabilities {
    struct Entry {
        std::string_view token;
        double value;
    };
    std::array<Entry, 256> slots{};
    size_t hits = 0;
};

// Parse only digit-led probabilities. Use Python's decimal rounding and
// leave other spellings, out-of-range values and diagnostics to the reader.
inline const char* xdem_probability(std::string_view text, double& p, XdemProbabilities* cache = nullptr) {
    if (text.size() <= 6 || !text.starts_with("error(") || text[6] < '0' || text[6] > '9')
        return nullptr;
    XdemProbabilities::Entry* slot = nullptr;
    std::string_view token;
    if (cache) {
        const auto number = text.substr(6, 33);
        const auto close = number.find(')');
        if (close != std::string_view::npos) {
            token = number.substr(0, close);
            slot = &cache->slots[std::hash<std::string_view>{}(token) % cache->slots.size()];
            if (slot->token == token) {
                ++cache->hits;
                p = slot->value;
                return text.data() + 7 + close;
            }
        }
    }
    char* stop;
    p = PyOS_string_to_double(text.data() + 6, &stop, nullptr);
    if (PyErr_Occurred()) throw nb::python_error();
    if (!(p >= 0 && p <= 1) || stop >= text.data() + text.size() || *stop != ')') return nullptr;
    if (slot) *slot = {token, p};
    return stop + 1;
}

}  // namespace sdim_native
