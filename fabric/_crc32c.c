/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Castagnoli CRC32C (polynomial 0x82F63B78) with runtime x86-64 SSE4.2
 * hardware dispatch (_mm_crc32_u64 / _mm_crc32_u8) and portable slicing-by-8
 * fallback.
 *
 * Build:
 *   gcc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared \
 *       -o fabric/_crc32c.so fabric/_crc32c.c
 */

#include <errno.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <nmmintrin.h>
#define FABRIC_HAVE_X86_SSE42_ATTR 1
#else
#define FABRIC_HAVE_X86_SSE42_ATTR 0
#endif

#define CRC32C_POLY_REVERSED 0x82F63B78U

static uint32_t g_tables[8][256];
static pthread_once_t g_tables_once = PTHREAD_ONCE_INIT;

static void init_tables_once(void) {
    for (uint32_t i = 0; i < 256U; ++i) {
        uint32_t crc = i;
        for (int b = 0; b < 8; ++b) {
            if (crc & 1U) {
                crc = (crc >> 1) ^ CRC32C_POLY_REVERSED;
            } else {
                crc >>= 1;
            }
        }
        g_tables[0][i] = crc;
    }
    for (int t = 1; t < 8; ++t) {
        for (uint32_t i = 0; i < 256U; ++i) {
            uint32_t prev = g_tables[t - 1][i];
            g_tables[t][i] = (prev >> 8) ^ g_tables[0][prev & 0xFFU];
        }
    }
}

static int validate_input(const uint8_t *data, size_t len) {
    if (data == NULL && len > 0U) {
        errno = EINVAL;
        return -1;
    }
    return 0;
}

int fabric_crc32c_slice8_update_checked(
    uint32_t seed, const uint8_t *data, size_t len, uint32_t *out) {
    if (out == NULL || validate_input(data, len) != 0) {
        errno = EINVAL;
        return -1;
    }
    if (len == 0U) {
        *out = seed;
        return 0;
    }
    pthread_once(&g_tables_once, init_tables_once);
    uint32_t crc = ~seed;
    size_t i = 0;

    while (i < len && (((uintptr_t)(data + i)) & 7U) != 0U) {
        crc = (crc >> 8) ^ g_tables[0][(crc ^ data[i]) & 0xFFU];
        ++i;
    }
    while (i + 8U <= len) {
        const uint8_t *p = data + i;
        uint32_t lo = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
                      ((uint32_t)p[3] << 24);
        uint32_t hi = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) |
                      ((uint32_t)p[7] << 24);
        crc ^= lo;
        crc = g_tables[7][crc & 0xFFU] ^ g_tables[6][(crc >> 8) & 0xFFU] ^
              g_tables[5][(crc >> 16) & 0xFFU] ^ g_tables[4][(crc >> 24) & 0xFFU] ^
              g_tables[3][hi & 0xFFU] ^ g_tables[2][(hi >> 8) & 0xFFU] ^
              g_tables[1][(hi >> 16) & 0xFFU] ^ g_tables[0][(hi >> 24) & 0xFFU];
        i += 8U;
    }
    while (i < len) {
        crc = (crc >> 8) ^ g_tables[0][(crc ^ data[i]) & 0xFFU];
        ++i;
    }
    *out = ~crc;
    return 0;
}

uint32_t fabric_crc32c_slice8_update(uint32_t seed, const uint8_t *data, size_t len) {
    uint32_t out = 0U;
    if (fabric_crc32c_slice8_update_checked(seed, data, len, &out) != 0) {
        abort();
    }
    return out;
}

#if FABRIC_HAVE_X86_SSE42_ATTR
__attribute__((target("sse4.2"))) static uint32_t crc32c_sse42_update_impl(
    uint32_t seed, const uint8_t *data, size_t len) {
    uint64_t crc = (uint64_t)(~seed);
    size_t i = 0;

    while (i < len && (((uintptr_t)(data + i)) & 7U) != 0U) {
        crc = (uint64_t)_mm_crc32_u8((uint32_t)crc, data[i]);
        ++i;
    }
    while (i + 32U <= len) {
        uint64_t v0, v1, v2, v3;
        __builtin_memcpy(&v0, data + i, 8);
        __builtin_memcpy(&v1, data + i + 8, 8);
        __builtin_memcpy(&v2, data + i + 16, 8);
        __builtin_memcpy(&v3, data + i + 24, 8);
        crc = _mm_crc32_u64(crc, v0);
        crc = _mm_crc32_u64(crc, v1);
        crc = _mm_crc32_u64(crc, v2);
        crc = _mm_crc32_u64(crc, v3);
        i += 32U;
    }
    while (i + 8U <= len) {
        uint64_t v;
        __builtin_memcpy(&v, data + i, 8);
        crc = _mm_crc32_u64(crc, v);
        i += 8U;
    }
    while (i < len) {
        crc = (uint64_t)_mm_crc32_u8((uint32_t)crc, data[i]);
        ++i;
    }
    return ~((uint32_t)crc);
}

static int has_sse42(void) {
    return __builtin_cpu_supports("sse4.2");
}
#else
static int has_sse42(void) {
    return 0;
}
#endif

const char *fabric_crc32c_backend(void) {
#if FABRIC_HAVE_X86_SSE42_ATTR
    return has_sse42() ? "sse4.2" : "slice8";
#else
    return "slice8";
#endif
}

int fabric_crc32c_update_checked(
    uint32_t seed, const uint8_t *data, size_t len, uint32_t *out) {
    if (out == NULL || validate_input(data, len) != 0) {
        errno = EINVAL;
        return -1;
    }
    if (len == 0U) {
        *out = seed;
        return 0;
    }
#if FABRIC_HAVE_X86_SSE42_ATTR
    if (has_sse42()) {
        *out = crc32c_sse42_update_impl(seed, data, len);
        return 0;
    }
#endif
    return fabric_crc32c_slice8_update_checked(seed, data, len, out);
}

uint32_t fabric_crc32c_update(uint32_t seed, const uint8_t *data, size_t len) {
    uint32_t out = 0U;
    if (fabric_crc32c_update_checked(seed, data, len, &out) != 0) {
        abort();
    }
    return out;
}
