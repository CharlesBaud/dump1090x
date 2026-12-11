// Part of dump1090, a Mode S message decoder for RTLSDR devices.
//
// demod2400x_taps.c: run-time upsampler taps for DEMOD_2400X (--upsample-shape).
//
// The upsampler makes 12 MHz I/Q from 2.4 MHz I/Q: 5 outputs per input sample, each an 8-tap
// FIR over the same 8 inputs ("phases" 0..4). Phase p is a fractional-delay filter: it
// estimates the signal 3.1 + 0.2p input samples into the window, so the 5 phases are 1/5
// sample apart and sit symmetrically about the window's centre (3.5). That symmetry is why
// phase 4-p is phase p reversed (the "mirrored" table the SIMD code relies on).
//
// The built-in taps (demod2400x_coeffs.h) are a least-squares fit of each phase to an ideal
// delay with flat gain over 0..1.0 MHz (sim/ls_coeffs.py 1.0 128). --upsample-shape g fits the
// same 5 phases to a target gain of g^(f^2), f in MHz: a Gaussian roll-off (smooth, no
// ringing, one number) whose value g is the gain at 1 MHz relative to DC. g < 1 is softer
// (less noise in, slower pulse edges), g > 1 sharper. g = 1 keeps the built-in table exactly.
// sim/ls_coeffs.py 1.0 128 g gives the same taps (checked for g = 0.20 .. 1.10).
//
// This file is free software: you may copy, redistribute and/or modify it
// under the terms of the GNU General Public License as published by the
// Free Software Foundation, either version 2 of the License, or (at your
// option) any later version.

#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "dsp/helpers/demod2400x_coeffs.h"

// --upsample-shape taps, used by the kernels when upsample_taps_custom is set
int upsample_taps_custom = 0;
int8_t upsample_taps[5][8];
int16_t upsample_taps_pmc[6][4] __attribute__((aligned(16)));
int16_t upsample_taps_pmc_asm[5][4] __attribute__((aligned(16)));

// The fit: 400 frequencies from 0 to 1.0 MHz, each giving two rows (the real and the
// imaginary part of the complex response), plus one heavy row for the DC gain
#define LS_POINTS 400
#define LS_ROWS (2 * LS_POINTS + 1)

// Least squares min |A h - b| by Householder QR (A is LS_ROWS x 8, overwritten). QR rather
// than the normal equations (A'A h = A'b): the heavy DC row makes A'A badly conditioned,
// and the rounded taps must come out the same as numpy's lstsq.
// Each step j reflects column j below the diagonal onto the diagonal (v = column - alpha e_j,
// alpha signed to avoid cancellation), applies the same reflection to the later columns and to
// b, leaving A upper triangular in rows 0..7; then back substitution gives h.
static void ls_solve(double A[LS_ROWS][8], double b[LS_ROWS], double h[8])
{
    for (int j = 0; j < 8; j++) {
        double norm = 0;
        for (int i = j; i < LS_ROWS; i++)
            norm += A[i][j] * A[i][j];
        norm = sqrt(norm);
        const double alpha = A[j][j] > 0 ? -norm : norm;
        double v[LS_ROWS];
        for (int i = j; i < LS_ROWS; i++)
            v[i] = A[i][j];
        v[j] -= alpha;
        double vv = 0;
        for (int i = j; i < LS_ROWS; i++)
            vv += v[i] * v[i];
        if (vv == 0)
            continue;
        for (int k = j; k < 8; k++) {
            double s = 0;
            for (int i = j; i < LS_ROWS; i++)
                s += v[i] * A[i][k];
            s = 2 * s / vv;
            for (int i = j; i < LS_ROWS; i++)
                A[i][k] -= s * v[i];
        }
        double s = 0;
        for (int i = j; i < LS_ROWS; i++)
            s += v[i] * b[i];
        s = 2 * s / vv;
        for (int i = j; i < LS_ROWS; i++)
            b[i] -= s * v[i];
    }
    for (int j = 7; j >= 0; j--) {
        double s = b[j];
        for (int k = j + 1; k < 8; k++)
            s -= A[j][k] * h[k];
        h[j] = s / A[j][j];
    }
}

// Fit the 5 phases for gain g at 1 MHz. Returns 0, or -1 with a message in err.
int upsample_design(double g, int8_t out[5][8], char *err, size_t errlen)
{
    static double A[LS_ROWS][8], b[LS_ROWS];
    const int G = 128;

    if (!(g > 0 && g <= 4)) {
        snprintf(err, errlen, "--upsample-shape %g: must be above 0 and at most 4", g);
        return -1;
    }
    for (int p = 0; p < 5; p++) {
        // Response of taps h at angular frequency w (radians per input sample):
        // H(w) = sum_k h[k] e^(-j w k). Target: m(f) e^(-j w t), gain m(f) = g^(f^2) and a
        // pure delay of t samples. One row per real and imaginary part.
        const double t = 3.1 + 0.2 * p;                 // delay in input samples
        for (int i = 0; i < LS_POINTS; i++) {
            const double f = 1.0 * i / (LS_POINTS - 1); // 0 .. 1.0 MHz
            const double w = 2 * 3.141592653589793 * f / 2.4; // 2.4 MHz sample rate; pi as in numpy
            const double m = pow(g, f * f);
            for (int k = 0; k < 8; k++) {
                A[i][k] = cos(w * k);
                A[LS_POINTS + i][k] = -sin(w * k);
            }
            b[i] = m * cos(w * t);
            b[LS_POINTS + i] = -m * sin(w * t);
        }
        // Heavy row (weight 1000): sum of taps = 1, i.e. every phase has the same DC gain. A
        // gain difference between phases would make a steady carrier's magnitude ripple at the
        // 2.4 MHz input rate, which the slicer would see as pulses.
        for (int k = 0; k < 8; k++)
            A[2 * LS_POINTS][k] = 1000;
        b[2 * LS_POINTS] = 1000;

        double h[8];
        ls_solve(A, b, h);

        // Integer taps with gain G = 128: h * G rounded. Rounding each tap on its own can move
        // the sum off 128 (a different DC gain per phase, as above), so one offset m is added
        // to all 8 before rounding, found by binary search until the sum is exactly G: the
        // sum of round(h * G + m) only grows with m. nearbyint rounds halves to even, as
        // numpy's round does. The search interval is wide; an offset within +-0.5 is enough
        // when a solution exists.
        double lo = -2.0, hi = 2.0;
        int q[8], sum = 0;
        for (int it = 0; it < 60; it++) {
            const double m = 0.5 * (lo + hi);
            sum = 0;
            for (int k = 0; k < 8; k++) {
                q[k] = (int) nearbyint(h[k] * G + m);
                sum += q[k];
            }
            if (sum == G)
                break;
            if (sum > G)
                hi = m;
            else
                lo = m;
        }
        if (sum != G) {
            snprintf(err, errlen, "--upsample-shape %g: phase %d cannot be rounded to sum %d", g, p, G);
            return -1;
        }
        // The kernels hold taps as int8; -128 is left out so that every tap has a negation
        for (int k = 0; k < 8; k++) {
            if (q[k] < -127 || q[k] > 127) {
                snprintf(err, errlen, "--upsample-shape %g: phase %d tap %d is %d, outside -127..127", g, p, k, q[k]);
                return -1;
            }
            out[p][k] = (int8_t) q[k];
        }
    }

    // Overflow bound (demod2400x_coeffs.h): with 12-bit input the largest output is
    // 2048 * sum |taps|, so a bound on that sum keeps the power below 2^31, the NEON
    // components within int16 and the coherent pass's samples below 2^19. Sharper shapes
    // raise the sum; in practice the int8 limit above is reached first (g > 1.03).
    int abs_sum = 0;
    for (int p = 0; p < 5; p++) {
        int s = 0;
        for (int k = 0; k < 8; k++)
            s += abs(out[p][k]);
        if (s > abs_sum)
            abs_sum = s;
    }
    if (abs_sum > UPSAMPLE_ABS_SUM_MAX) {
        snprintf(err, errlen, "--upsample-shape %g: sum of |taps| %d exceeds %d (too sharp)", g, abs_sum, UPSAMPLE_ABS_SUM_MAX);
        return -1;
    }
    return 0;
}

// Put taps t in use, with their mirrored sums and differences (pc, mc: demod2400x_coeffs.h)
// in the two orders the NEON intrinsics and the ARMv7 asm load them
static void use_taps(const int8_t t[5][8])
{
    memcpy(upsample_taps, t, sizeof(upsample_taps));
    for (int c = 0; c < 3; c++)
        for (int k = 0; k < 4; k++) {
            upsample_taps_pmc[c][k] = (int16_t) (t[c][k] + t[c][7 - k]);
            upsample_taps_pmc[3 + c][k] = (int16_t) (t[c][k] - t[c][7 - k]);
        }
    for (int c = 0; c < 3; c++) {
        memcpy(upsample_taps_pmc_asm[2 * c], upsample_taps_pmc[c], sizeof(upsample_taps_pmc[c]));
        if (c < 2)
            memcpy(upsample_taps_pmc_asm[2 * c + 1], upsample_taps_pmc[3 + c], sizeof(upsample_taps_pmc[c]));
    }
    upsample_taps_custom = 1;
}

// --upsample-shape g: 1 = the built-in taps (the default code paths). Call before any decoding (the kernels read the
// tables at the start of each call). Returns 0, or -1 with a message in err.
int upsample_set_shape(double g, char *err, size_t errlen)
{
    if (g == 1.0) {
        upsample_taps_custom = 0;
        return 0;
    }
    int8_t t[5][8];
    if (upsample_design(g, t, err, errlen) < 0)
        return -1;
    use_taps(t);
    return 0;
}
