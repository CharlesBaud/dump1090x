// Part of dump1090, a Mode S message decoder for RTLSDR devices.
//
// find_peaks.generic.c: the preamble peaks in DEMOD_2400X's metric (demod_2400x.c).
// Plain C reference.
//
// Position p (from <= p <= to) is a peak if metric[p] >= thres, metric[p] >= metric[p - 1]
// and metric[p] > metric[p + 1]. The peaks go to 'pos' in increasing order and *count gets
// how many. Peaks are at least 2 apart, so 'pos' needs room for (to - from) / 2 + 1.
// Needs 1 <= from, metric[from - 1 .. to + 1] readable, and 1 <= thres <= 128 (the 8-byte
// skip below).
//
// This file is free software: you may copy, redistribute and/or modify it
// under the terms of the GNU General Public License as published by the
// Free Software Foundation, either version 2 of the License, or (at your
// option) any later version.

#include <string.h>

void STARCH_IMPL(find_peaks, generic) (const uint8_t * restrict metric, unsigned from, unsigned to,
                                       unsigned thres, uint32_t * restrict pos, unsigned * restrict count)
{
    // Most of the metric is noise below the threshold: skip it 8 bytes at a time. Bytes
    // below 128 get 128 - thres added without carrying into the next byte; bytes from 128
    // up have their top bit set already
    const uint64_t ones = 0x0101010101010101ULL;
    const uint64_t add = (128 - thres) * ones;
    unsigned n = 0;

    for (unsigned p = from; p <= to; p++) {
        for (; p + 7 <= to; p += 8) {
            uint64_t x;
            memcpy(&x, metric + p, sizeof(x));
            if (((x | ((x & (0x7f * ones)) + add)) & (0x80 * ones)) != 0)
                break;
        }
        if (p > to)
            break;

        const unsigned m = metric[p];
        if (m >= thres && m >= metric[p - 1] && m > metric[p + 1])
            pos[n++] = p;
    }
    *count = n;
}
