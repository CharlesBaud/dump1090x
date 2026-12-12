// Part of dump1090, a Mode S message decoder for RTLSDR devices.
//
// find_peaks.neon.c: NEON version of find_peaks.generic.c (the same result, bit for
// bit). 32 positions per step: one test whether any reaches the threshold (88% of
// 16-byte blocks don't), and only then the peak test for all 32 at once, as a 32-bit
// mask whose set bits are the peaks.
//
// This file is free software: you may copy, redistribute and/or modify it
// under the terms of the GNU General Public License as published by the
// Free Software Foundation, either version 2 of the License, or (at your
// option) any later version.

#ifndef __ARM_NEON
#  error Neon support not available
#endif

#include <arm_neon.h>

// Peak mask of the 16 positions at m: bit k set if m[k] is a peak. 's' is m minus
// (thres - 1), saturated, so nonzero where m >= thres
static inline uint8x16_t fp_peaks16(const uint8_t *m, uint8x16_t s, uint8x16_t bitw)
{
    const uint8x16_t c = vld1q_u8(m), l = vld1q_u8(m - 1), r = vld1q_u8(m + 1);
    const uint8x16_t k = vandq_u8(vandq_u8(vtstq_u8(s, s), vcgeq_u8(c, l)), vcgtq_u8(c, r));
    return vandq_u8(k, bitw);
}

void STARCH_IMPL(find_peaks, neon) (const uint8_t * restrict metric, unsigned from, unsigned to,
                                    unsigned thres, uint32_t * restrict pos, unsigned * restrict count)
{
    static const uint8_t bits[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint8x16_t t1 = vdupq_n_u8((uint8_t) (thres - 1));
    const uint8x16_t bitw = vld1q_u8(bits);
    unsigned n = 0, p = from;

    for (; p + 31 <= to; p += 32) {
        const uint8_t *m = metric + p;
        const uint8x16_t s0 = vqsubq_u8(vld1q_u8(m), t1), s1 = vqsubq_u8(vld1q_u8(m + 16), t1);
        const uint8x16_t o = vorrq_u8(s0, s1);
        const uint32x2_t o32 = vreinterpret_u32_u8(vorr_u8(vget_low_u8(o), vget_high_u8(o)));
        if (vget_lane_u32(vpmax_u32(o32, o32), 0) == 0)      // to a core register, not via the stack
            continue;

        // Byte j of each 16 to bit j: three rounds of pairwise adds give the 4 mask bytes
        const uint8x16_t b0 = fp_peaks16(m, s0, bitw), b1 = fp_peaks16(m + 16, s1, bitw);
        const uint8x8_t x0 = vpadd_u8(vget_low_u8(b0), vget_high_u8(b0));
        const uint8x8_t x1 = vpadd_u8(vget_low_u8(b1), vget_high_u8(b1));
        uint8x8_t y = vpadd_u8(x0, x1);
        y = vpadd_u8(y, y);
        uint32_t mask = vget_lane_u32(vreinterpret_u32_u8(y), 0);
        while (mask) {
            pos[n++] = p + (unsigned) __builtin_ctz(mask);
            mask &= mask - 1;
        }
    }

    for (; p <= to; p++) {
        const unsigned c = metric[p];
        if (c >= thres && c >= metric[p - 1] && c > metric[p + 1])
            pos[n++] = p;
    }
    *count = n;
}
