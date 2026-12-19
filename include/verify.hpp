#pragma once

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace verify {

[[noreturn]] inline void fail(int index = -1) {
    if (index >= 0) {
        std::fprintf(stderr, "Verification failed at index %d\n", index);
    } else {
        std::fprintf(stderr, "Verification failed\n");
    }
    std::abort();
}

inline void require(bool condition) {
    if (!condition) fail();
}

template <typename Predicate>
void check_indices(int count, Predicate predicate) {
    require(count >= 0);
    for (int i = 0; i < count; ++i) {
        if (!predicate(i)) fail(i);
    }
}

template <typename Predicate>
void check_indices(int rows, int columns, Predicate predicate) {
    require(rows >= 0 && columns >= 0);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            if (!predicate(row, column)) {
                std::fprintf(stderr, "Verification failed at row %d, column %d\n", row, column);
                std::abort();
            }
        }
    }
}

template <typename T, typename U>
void equal(const T* actual, const U* expected, int count) {
    check_indices(count, [&](int i) { return actual[i] == expected[i]; });
}

template <typename T, std::size_t N, typename U, std::size_t M>
void equal(const T (&actual)[N], const U (&expected)[M]) {
    static_assert(N == M, "Result and reference arrays must have the same length");
    equal(actual, expected, static_cast<int>(N));
}

template <typename T, typename Expected>
void generated(const T* actual, int count, Expected expected) {
    check_indices(count, [&](int i) { return actual[i] == expected(i); });
}

template <typename T, std::size_t N, typename Expected>
void generated(const T (&actual)[N], Expected expected) {
    generated(actual, static_cast<int>(N), expected);
}

template <typename T, typename U>
void all_equal(const T* actual, int count, const U& expected) {
    generated(actual, count, [&](int) { return expected; });
}

template <typename T, std::size_t N, typename U>
void all_equal(const T (&actual)[N], const U& expected) {
    all_equal(actual, static_cast<int>(N), expected);
}

template <typename T, std::size_t N, typename Predicate>
void all_of(const T (&actual)[N], Predicate predicate) {
    check_indices(static_cast<int>(N), [&](int i) { return predicate(actual[i]); });
}

template <typename T, std::size_t N, typename U, typename V>
void all_near(const T (&actual)[N], const U& expected, const V& tolerance) {
    all_of(actual, [&](const T& value) { return std::abs(value - expected) < tolerance; });
}

}  // namespace verify
