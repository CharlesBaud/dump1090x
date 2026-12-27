// Part of dump1090, a Mode S message decoder for RTLSDR devices.
//
// demod2400x_iqconv.h: DC removal shared by the
// iqdata_conv_* starch kernels (dsp/impl/demod2400x.*.c). The SIMD versions
// use these for their tails, so every flavour gives the same bits.
//
// This file is free software: you may copy, redistribute and/or modify it
// under the terms of the GNU General Public License as published by the
// Free Software Foundation, either version 2 of the License, or (at your
// option) any later version.

#ifndef DEMOD2400X_IQCONV_H
#define DEMOD2400X_IQCONV_H

#include <stdint.h>

#include "dsp-types.h"
#include "compat/compat.h"
#include "dsp/helpers/demod2400x_coeffs.h"

// DC filter: offset[] holds the running mean << IQ_DC_SHIFT (time constant 16384 samples,
// about 6.8 ms; a faster filter lets strong frames pull the correction about).
// The correction is held for a block of IQ_DC_BLOCK samples, then the offset is
// updated with the block's sum, so the SIMD versions need no serial loop.
#define IQ_DC_SHIFT 14
#define IQ_DC_BLOCK 16

// Raw samples -> 12-bit signed interleaved I,Q (before DC removal)
static inline void iqconv_raw_uc8(const uc8_t *in, int16_t *raw, unsigned n)
{
    for (unsigned k = 0; k < n; ++k) {
        raw[2 * k]     = (int16_t) ((2 * in[k].I - 255) * 8);    // -2040..+2040
        raw[2 * k + 1] = (int16_t) ((2 * in[k].Q - 255) * 8);
    }
}

static inline void iqconv_raw_sc16(const sc16_t *in, int16_t *raw, unsigned n)
{
    for (unsigned k = 0; k < n; ++k) {
        raw[2 * k]     = (int16_t) ((int16_t) le16toh(in[k].I) >> 4);
        raw[2 * k + 1] = (int16_t) ((int16_t) le16toh(in[k].Q) >> 4);
    }
}

static inline int16_t iqconv_clamp12(int32_t v)
{
    return (int16_t) (v > 2047 ? 2047 : v < -2048 ? -2048 : v);
}

static inline void iqconv_raw_sc16q11(const sc16_t *in, int16_t *raw, unsigned n)
{
    for (unsigned k = 0; k < n; ++k) {
        raw[2 * k]     = iqconv_clamp12((int16_t) le16toh(in[k].I));
        raw[2 * k + 1] = iqconv_clamp12((int16_t) le16toh(in[k].Q));
    }
}

// Remove DC from one block of n <= IQ_DC_BLOCK samples and clamp to 12 bits
static inline void iqconv_dc_block(const int16_t *raw, int16_t *out, unsigned n, int32_t *offset)
{
    const int32_t corr_i = (offset[0] + (1 << (IQ_DC_SHIFT - 1))) >> IQ_DC_SHIFT;
    const int32_t corr_q = (offset[1] + (1 << (IQ_DC_SHIFT - 1))) >> IQ_DC_SHIFT;
    int32_t sum_i = 0, sum_q = 0;

    for (unsigned k = 0; k < n; ++k) {
        int32_t ii = raw[2 * k] - corr_i;
        int32_t qq = raw[2 * k + 1] - corr_q;
        sum_i += ii;
        sum_q += qq;

        ii = iqconv_clamp12(ii);
        qq = iqconv_clamp12(qq);
        out[2 * k]     = (int16_t) ii;
        out[2 * k + 1] = (int16_t) qq;
    }

    offset[0] += sum_i;
    offset[1] += sum_q;
}

#endif
