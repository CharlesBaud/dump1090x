// Part of dump1090, a Mode S message decoder for RTLSDR devices.
//
// demod2400x.neon.c: DEMOD_2400X input conversion, upsampler and preamble search, ARM NEON.
// Built for both 32-bit (armv7a_neon_vfpv4) and 64-bit (armv8_neon_simd) ARM.
//
// This file is free software: you may copy, redistribute and/or modify it
// under the terms of the GNU General Public License as published by the
// Free Software Foundation, either version 2 of the License, or (at your
// option) any later version.

#ifndef __ARM_NEON
#  error Neon support not available
#endif

#include <arm_neon.h>

#include "dsp/helpers/demod2400x_dsp.h"
#include "dsp/helpers/demod2400x_coeffs.h"
#include "dsp/helpers/demod2400x_iqconv.h"
#include "dsp/helpers/demod2400x_coherent.h"

// Horizontal add of two vectors at once: returns [sum of a, sum of b]
static inline __attribute__((always_inline))
int32x2_t hsum2_s32x4_neon(const int32x4_t a, const int32x4_t b)
{
#ifdef __aarch64__
    int32x4_t ab = vpaddq_s32(a, b);                        // [a0+a1, a2+a3, b0+b1, b2+b3]
    return vpadd_s32(vget_low_s32(ab), vget_high_s32(ab));
#else
    return vpadd_s32(vadd_s32(vget_low_s32(a), vget_high_s32(a)),
                     vadd_s32(vget_low_s32(b), vget_high_s32(b)));
#endif
}


static inline __attribute__((always_inline)) uint8_t getlog_neon(const int8x8_t cv8, const int16x8x2_t iq)
{
    const int16x8_t cv = vmovl_s8(cv8);  // widen coefficients to 16-bit
    int32x4_t si, sq;

    si = vmull_s16(vget_low_s16(iq.val[0]), vget_low_s16(cv));
    si = vmlal_s16(si, vget_high_s16(iq.val[0]), vget_high_s16(cv));

    sq = vmull_s16(vget_low_s16(iq.val[1]), vget_low_s16(cv));
    sq = vmlal_s16(sq, vget_high_s16(iq.val[1]), vget_high_s16(cv));

    int32x2_t res = hsum2_s32x4_neon(si, sq);                  // [resi, resq]
    res = vrshr_n_s32(res, UPSAMPLE_SHIFT);                    // rounded shift on both

    uint32x2_t sqr = vreinterpret_u32_s32(vmul_s32(res, res)); // [resi^2, resq^2]
    return demod_log8(vget_lane_u32(sqr, 0) + vget_lane_u32(sqr, 1));
}

// demod_log8() of 4 filter outputs already rounded by UPSAMPLE_SHIFT, as bits >> 16 of the
// float of P + 1; log8_u8x8_neon() finishes 8 of them
static inline __attribute__((always_inline))
uint16x4_t log4_rounded_neon(int32x4_t si, int32x4_t sq)
{
    const uint32x4_t pwr = vreinterpretq_u32_s32(vmlaq_s32(vmulq_s32(si, si), sq, sq));
    return vshrn_n_u32(vreinterpretq_u32_f32(vcvtq_f32_u32(vaddq_u32(pwr, vdupq_n_u32(1)))), 16);
}

// (bits >> 20) - 127 * 8 = the low byte of bits >> 20, + 8 (L <= 247, and 127 * 8 = 3 * 256 + 248)
static inline __attribute__((always_inline))
uint8x8_t log8_u8x8_neon(uint16x4_t lo, uint16x4_t hi)
{
    return vadd_u8(vshrn_n_u16(vcombine_u16(lo, hi), 4), vdup_n_u8(8));
}

// Log power of 4 filter outputs, as getlog_neon()
static inline __attribute__((always_inline))
uint16x4_t getlog4_neon(int32x4_t si, int32x4_t sq)
{
    return log4_rounded_neon(vrshrq_n_s32(si, UPSAMPLE_SHIFT), vrshrq_n_s32(sq, UPSAMPLE_SHIFT));
}

// One phase of the upsampler for 8 consecutive windows; s[k] = I/Q at window + k
static inline __attribute__((always_inline))
uint8x8_t upsample_phase8_neon(const int16x8x2_t * restrict s, const int8_t * restrict coeffs)
{
    const int16x8_t cv = vmovl_s8(vld1_s8(coeffs));
    const int16x4_t c0 = vget_low_s16(cv);
    const int16x4_t c1 = vget_high_s16(cv);

    int32x4_t si_lo = vmull_lane_s16(vget_low_s16(s[0].val[0]), c0, 0);
    int32x4_t si_hi = vmull_lane_s16(vget_high_s16(s[0].val[0]), c0, 0);
    int32x4_t sq_lo = vmull_lane_s16(vget_low_s16(s[0].val[1]), c0, 0);
    int32x4_t sq_hi = vmull_lane_s16(vget_high_s16(s[0].val[1]), c0, 0);

#define TAP(k, c, l)                                                        \
    si_lo = vmlal_lane_s16(si_lo, vget_low_s16(s[k].val[0]), c, l);         \
    si_hi = vmlal_lane_s16(si_hi, vget_high_s16(s[k].val[0]), c, l);        \
    sq_lo = vmlal_lane_s16(sq_lo, vget_low_s16(s[k].val[1]), c, l);         \
    sq_hi = vmlal_lane_s16(sq_hi, vget_high_s16(s[k].val[1]), c, l)

    TAP(1, c0, 1); TAP(2, c0, 2); TAP(3, c0, 3);
    TAP(4, c1, 0); TAP(5, c1, 1); TAP(6, c1, 2); TAP(7, c1, 3);
#undef TAP

    return log8_u8x8_neon(getlog4_neon(si_lo, sq_lo), getlog4_neon(si_hi, sq_hi));
}

// Doubled filter outputs -> log power of 4 outputs, as getlog4_neon()
static inline __attribute__((always_inline))
uint16x4_t getlog4_x2_neon(int32x4_t si2, int32x4_t sq2)
{
    // rounded (2s) >> (UPSAMPLE_SHIFT + 1) == rounded s >> UPSAMPLE_SHIFT
    return log4_rounded_neon(vrshrq_n_s32(si2, UPSAMPLE_SHIFT + 1), vrshrq_n_s32(sq2, UPSAMPLE_SHIFT + 1));
}

// All 5 phases for 4 windows using the mirror symmetry (see demod2400x_coeffs.h). Each tap
// pair's sum u[k] = x[k] + x[7-k] and difference v[k] = x[k] - x[7-k] (I and Q) is made once
// and shared: mirrored phases c and 4 - c are pc . u + mc . v and pc . u - mc . v, and phase 2
// is pc . u. p = I/Q of the first window; pc[c]/mc[c] = c[k] + c[7-k] and c[k] - c[7-k]
static inline __attribute__((always_inline))
void upsample_sums4_neon(const int16_t * restrict p, const int16x4_t * restrict pc,
                         const int16x4_t * restrict mc, uint16x4_t * restrict out)
{
    int16x4_t ui[4], uq[4], vi[4], vq[4];
    for (int k = 0; k < 4; k++) {
        const int16x4x2_t x = vld2_s16(p + 2 * k), y = vld2_s16(p + 2 * (7 - k));
        ui[k] = vadd_s16(x.val[0], y.val[0]);
        uq[k] = vadd_s16(x.val[1], y.val[1]);
        vi[k] = vsub_s16(x.val[0], y.val[0]);
        vq[k] = vsub_s16(x.val[1], y.val[1]);
    }
#define DOT4(a, cf) vmlal_lane_s16(vmlal_lane_s16(vmlal_lane_s16(vmull_lane_s16(a[0], cf, 0), \
                                                                a[1], cf, 1), a[2], cf, 2), a[3], cf, 3)
    for (int c = 0; c < 2; c++) {
        const int32x4_t pi = DOT4(ui, pc[c]), pq = DOT4(uq, pc[c]);
        const int32x4_t mi = DOT4(vi, mc[c]), mq = DOT4(vq, mc[c]);
        out[c] = getlog4_x2_neon(vaddq_s32(pi, mi), vaddq_s32(pq, mq));
        out[4 - c] = getlog4_x2_neon(vsubq_s32(pi, mi), vsubq_s32(pq, mq));
    }
    out[2] = getlog4_x2_neon(DOT4(ui, pc[2]), DOT4(uq, pc[2]));
#undef DOT4
}

#ifdef __aarch64__
// out[5*w + c] = ph[c][w], w = 0..7: bytes 8c + w of { ph[0] ph[1], ph[2] ph[3], ph[4] }
static const uint8_t interleave5_u8_tbl[3][16] = {
    {  0,  8, 16, 24, 32,  1,  9, 17, 25, 33,  2, 10, 18, 26, 34,  3 },
    { 11, 19, 27, 35,  4, 12, 20, 28, 36,  5, 13, 21, 29, 37,  6, 14 },
    { 22, 30, 38,  7, 15, 23, 31, 39,  0,  0,  0,  0,  0,  0,  0,  0 },
};

// out[5*w + c] = ph[c][w], w = 0..7 (writes 48 bytes, 40 used)
static inline __attribute__((always_inline))
void interleave5_u8x8_neon(const uint8x8_t * restrict ph, uint8_t * restrict out)
{
    uint8x16x3_t t;
    t.val[0] = vcombine_u8(ph[0], ph[1]);
    t.val[1] = vcombine_u8(ph[2], ph[3]);
    t.val[2] = vcombine_u8(ph[4], ph[4]);
    for (int v = 0; v < 3; v++)
        vst1q_u8(out + 16 * v, vqtbl3q_u8(t, vld1q_u8(interleave5_u8_tbl[v])));
}
#else
// out[5*w + c] = ph[c][w], w = 0..7 (writes 43 bytes, 40 used). ARMv7 has no 16-byte table
// lookup, so a partial transpose: vtrn.8 then vtrn.16 give [c0 c1 c2 c3] of windows k and
// k + 4 in one register; ph[4] shifted by 8k (as 32-bit lanes) puts c4 of the same windows at
// bytes 0 and 4, and vtrn.32 joins them into [c0 c1 c2 c3 c4 . . .] for each window. Each
// window's 8 bytes are stored at out + 5w in order, overwriting the previous one's 3 spare bytes
static inline __attribute__((always_inline))
void interleave5_u8x8_neon(const uint8x8_t * restrict ph, uint8_t * restrict out)
{
    const uint8x8x2_t x = vtrn_u8(ph[0], ph[1]);           // (c0, c1) of windows 0 2 4 6 / 1 3 5 7
    const uint8x8x2_t y = vtrn_u8(ph[2], ph[3]);           // (c2, c3)
    const uint16x4x2_t e = vtrn_u16(vreinterpret_u16_u8(x.val[0]), vreinterpret_u16_u8(y.val[0]));  // w 0|4, 2|6
    const uint16x4x2_t o = vtrn_u16(vreinterpret_u16_u8(x.val[1]), vreinterpret_u16_u8(y.val[1]));  // w 1|5, 3|7
    const uint32x2_t c4 = vreinterpret_u32_u8(ph[4]);
    const uint32x2x2_t w0 = vtrn_u32(vreinterpret_u32_u16(e.val[0]), c4);                   // windows 0, 4
    const uint32x2x2_t w1 = vtrn_u32(vreinterpret_u32_u16(o.val[0]), vshr_n_u32(c4, 8));    // 1, 5
    const uint32x2x2_t w2 = vtrn_u32(vreinterpret_u32_u16(e.val[1]), vshr_n_u32(c4, 16));   // 2, 6
    const uint32x2x2_t w3 = vtrn_u32(vreinterpret_u32_u16(o.val[1]), vshr_n_u32(c4, 24));   // 3, 7
    vst1_u8(out +  0, vreinterpret_u8_u32(w0.val[0]));
    vst1_u8(out +  5, vreinterpret_u8_u32(w1.val[0]));
    vst1_u8(out + 10, vreinterpret_u8_u32(w2.val[0]));
    vst1_u8(out + 15, vreinterpret_u8_u32(w3.val[0]));
    vst1_u8(out + 20, vreinterpret_u8_u32(w0.val[1]));
    vst1_u8(out + 25, vreinterpret_u8_u32(w1.val[1]));
    vst1_u8(out + 30, vreinterpret_u8_u32(w2.val[1]));
    vst1_u8(out + 35, vreinterpret_u8_u32(w3.val[1]));
}
#endif

// All 5 phases for the 8 windows at in[2 * (0..14)]
static inline __attribute__((always_inline))
void upsample8_neon(const int16_t * restrict p, int mirrored, const int16x4_t * restrict pc,
                    const int16x4_t * restrict mc, uint8x8_t * restrict ph)
{
    if (mirrored) {
        uint16x4_t lo[5], hi[5];
        upsample_sums4_neon(p, pc, mc, lo);             // windows 0-3
        upsample_sums4_neon(p + 8, pc, mc, hi);         // windows 4-7
        for (int c = 0; c < 5; c++)
            ph[c] = log8_u8x8_neon(lo[c], hi[c]);
    } else {
        int16x8x2_t s[8];
        for (int k = 0; k < 8; k++)
            s[k] = vld2q_s16(p + 2 * k);
        for (int c = 0; c < 5; c++)
            ph[c] = upsample_phase8_neon(s, upsample_coeffs[c]);
    }
}

#if defined(__arm__)
// ARMv7 (32-bit): 3 mirrored steps in assembly, each as upsample8_neon() then
// interleave5_u8x8_neon(): out[5 * w + phase] for the 24 windows at p[2 * (0..30)], reading
// p[2 * (0..31)]. p must be 8-byte aligned.
// The compilers' NEON code waits on results that the in-order Cortex-A53 (Pi 3) can't hide;
// this order is made by sim/upsample_armv7_asm.py from costs measured on a Pi 3B
// (sim/a53_model.py). Each group of 4 windows loads its 12 samples with 2 aligned loads and
// makes the shifted taps with vext (a load at a 4-byte offset costs twice an aligned one);
// the 5 phases are put in order by table lookup (vtbl) rather than transposes (vtrn, 3 cycles
// each on the A53). NOTES-demod2400x.md has the timings.
// tab: pc0 mc0 pc1 mc1 pc2 (4 int16 each, 8-byte aligned)
// The asm rounds each filter output to 16 bits (vrshrn, which wraps rather than saturates)
_Static_assert(UPSAMPLE_MAX_COMPONENT <= 32767, "upsampler component may not fit in 16 bits");

// Interleave indices: byte 5 * w + phase from the table B 0|4, B 2|A 2, B 1|3, A 0|4
// (A = windows 0-3, B = 4-7, lanes 0-3 | 4-7 of each register); 32 + i = byte i of A 1|3
static const uint8_t upsample_ilv5[40] __attribute__((aligned(8))) = {
    24, 32, 12, 36, 28, 25, 33, 13, 37, 29, 26, 34, 14, 38, 30, 27, 35, 15, 39, 31,
    0, 16, 8, 20, 4, 1, 17, 9, 21, 5, 2, 18, 10, 22, 6, 3, 19, 11, 23, 7 };

static inline __attribute__((always_inline))
void upsample24_armv7(const int16_t * p, const int16_t * tab, uint8_t * out)
{
    const int16_t *pa = p;              // windows 0-3 of each step: samples 0-11
    const int16_t *pb = p + 8;          // windows 4-7: samples 4-15
    const uint8_t *idx = upsample_ilv5, *idx2 = upsample_ilv5 + 32;
    __asm__ volatile(
#include "dsp/helpers/demod2400x_upsample_armv7.h"
        : [pa] "+r" (pa), [pb] "+r" (pb), [o] "+r" (out)
        : [tab] "r" (tab), [idx] "r" (idx), [idx2] "r" (idx2)
        : "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7",
          "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15",
          "d16", "d17", "d18", "d19", "d20", "d21", "d22", "d23",
          "d24", "d25", "d26", "d27", "d28", "d29", "d30", "d31", "memory");
}
#endif

#define UPSAMPLE_BLOCK 48 // Windows per block, multiple of 48: 5*48 outputs = 40 per phase

// Upsample. GCC's scheduling before register allocation is off for this function: it moves
// loads early, which keeps more values live and spills them (on ARMv7 it more than doubles
// the stack traffic of the loop). Off, the upsampler is 31% faster on a Pi 3B with AArch64,
// and with ARMv7 (where the step is asm) 0.8% (NOTES-demod2400x.md); other kernels are
// faster with it, so it is not a file-wide flag.
// Clang has no optimize attribute (it warns, which -Werror makes an error), so GCC only
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-schedule-insns")))
#endif
int STARCH_IMPL(upsample12, neon) (const int16_t * restrict in, int len, uint8_t * restrict oo)
{
   if (len < 8) return 0;

   int nt = NU_SAMP(len); // Total samples
   int stride = NU_STRIDE(nt); // Stride
   int nw = len - 7; // Windows: 5 outputs each, output o goes to oo[(o % 6) * stride + o / 6]
   int n = 0;

   // Mirror-symmetric phases (see demod2400x_coeffs.h): half the multiplies
   // The sums and differences as a constant table, not made at run time: the compiler can
   // then reload them from it instead of saving them to the stack (ARMv7: 30 NEON spills
   // in the loop instead of 41). Built from the table by the compiler (GCC 8 or later)
   const int mirrored = upsample_coeffs_mirrored();
#define PM(c, k) (int16_t) (upsample_coeffs[c][k] + upsample_coeffs[c][7 - k])
#define MM(c, k) (int16_t) (upsample_coeffs[c][k] - upsample_coeffs[c][7 - k])
   static const int16_t pmc[6][4] __attribute__((aligned(8))) = {
       { PM(0, 0), PM(0, 1), PM(0, 2), PM(0, 3) },
       { PM(1, 0), PM(1, 1), PM(1, 2), PM(1, 3) },
       { PM(2, 0), PM(2, 1), PM(2, 2), PM(2, 3) },
       { MM(0, 0), MM(0, 1), MM(0, 2), MM(0, 3) },
       { MM(1, 0), MM(1, 1), MM(1, 2), MM(1, 3) },
       { MM(2, 0), MM(2, 1), MM(2, 2), MM(2, 3) },
   };
#if defined(__arm__)
   // The asm step's coefficients, in the order it loads them: pc0 mc0 pc1 mc1 pc2
   static const int16_t pmc_asm[5][4] __attribute__((aligned(8))) = {
       { PM(0, 0), PM(0, 1), PM(0, 2), PM(0, 3) },
       { MM(0, 0), MM(0, 1), MM(0, 2), MM(0, 3) },
       { PM(1, 0), PM(1, 1), PM(1, 2), PM(1, 3) },
       { MM(1, 0), MM(1, 1), MM(1, 2), MM(1, 3) },
       { PM(2, 0), PM(2, 1), PM(2, 2), PM(2, 3) },
   };
#endif
#undef PM
#undef MM
   int16x4_t pc[3], mc[3];
   for (int c = 0; c < 3; c++) {
       pc[c] = vld1_s16(pmc[c]);
       mc[c] = vld1_s16(pmc[3 + c]);
   }

   // 8 windows at a time for each phase, a block at a time so the outputs
   // can be put in order then split into the 6 phases with vector loads/stores
#if defined(__arm__)
   // The asm reads one sample past its last window, so whole blocks only while one more
   // window follows; and it needs in 8-byte aligned (malloc/calloc buffers are)
   const int use_asm = mirrored && !((uintptr_t) in & 7);
   const int nblk = use_asm ? nw - 1 : nw;
#else
   const int nblk = nw;
#endif
   for (; n + UPSAMPLE_BLOCK <= nblk; n += UPSAMPLE_BLOCK) {
       uint8_t tmp[5 * UPSAMPLE_BLOCK + 8] __attribute__((aligned(16))); // tmp[o - 5*n]

#if defined(__arm__)
       if (use_asm)
           for (int w = 0; w < UPSAMPLE_BLOCK; w += 24)
               upsample24_armv7(in + 2 * (n + w), pmc_asm[0], tmp + 5 * w);
       else
#endif
       for (int w = 0; w < UPSAMPLE_BLOCK; w += 8) {
           uint8x8_t ph[5];
           upsample8_neon(in + 2 * (n + w), mirrored, pc, mc, ph);
           interleave5_u8x8_neon(ph, tmp + 5 * w);
       }

       // 5*n is a multiple of 6, so tmp[6*m + r] -> oo[r * stride + 5*n/6 + m]
       uint8_t * restrict op = oo + 5 * n / 6;
       for (int m = 0; m < 5 * UPSAMPLE_BLOCK / 6; m += 8) {
           const uint16x8x3_t a = vld3q_u16((const uint16_t *) (tmp + 6 * m));      // byte pairs (r, r+1)
           uint8_t * restrict q = op + m;      // one pointer stepped down the 6 rows
           for (int r = 0; r < 3; r++) {
               vst1_u8(q, vmovn_u16(a.val[r]));
               q += stride;
               vst1_u8(q, vshrn_n_u16(a.val[r], 8));
               q += stride;
           }
       }
   }

   // Remainder
   for (; n < nw; n++) {
       const int16x8x2_t iq = vld2q_s16(in + 2 * n);
       for (int c = 0; c < 5; c++) {
           const int o = 5 * n + c;
           oo[(o % 6) * stride + o / 6] = getlog_neon(vld1_s8(upsample_coeffs[c]), iq);
       }
   }

   return nt;
}


// Scalar preamble metric at p[0], 0 if below thres
static inline __attribute__((always_inline))
uint8_t preamble_metric1(const uint8_t * restrict p0, unsigned thres, unsigned floor)
{
    uint8_t p[16];
    for (int k = 0; k < 16; k++)
        p[k] = (uint8_t) MAX(p0[k], floor);
    unsigned minp = MIN(MIN(p[0], p[2]), MIN(p[7], p[9]));
    unsigned gap = p[1] + p[3] + p[4] + p[5] + p[6] + p[8] +
                   p[10] + p[11] + p[12] + p[13] + p[14] + p[15];

    unsigned v = 12 * minp > gap ? MIN((12 * minp - gap) >> 1, 255u) : 0;
    return v < thres ? 0 : (uint8_t) v;
}

// Positions per phase per block, multiple of 16. ARMv7 (in-order Cortex-A53): longer runs
// per row and a prefetch 256 bytes ahead, as the six rows defeat its own prefetcher (Pi 3B
// 32-bit: kernel -13.6%). Both are slower on AArch64 (Pi 4 and Pi 5), which keeps 64.
#if defined(__arm__)
#define PREAMBLE_BLOCK 1024
#define PREAMBLE_PREFETCH 256
#else
#define PREAMBLE_BLOCK 64
#endif

// (12 * minp - gap) >> 1 saturated to 0..255, 0 below thres, for 8 positions
static inline __attribute__((always_inline))
uint8x8_t preamble_metric8_neon(const uint8x8_t minp, const uint16x8_t gap, const uint8x8_t vthres)
{
    const uint16x8_t v = vqsubq_u16(vmull_u8(minp, vdup_n_u8(12)), gap);   // negative: 0
    const uint8x8_t m = vqshrn_n_u16(v, 1);
    return vand_u8(m, vcge_u8(m, vthres));
}

// Preamble metrics for 16*n16 consecutive positions of one phase
static inline __attribute__((always_inline))
void preamble_metric_block_neon(const uint8_t * restrict p, int n16, unsigned thres, unsigned floor, uint8_t * restrict out)
{
    // Preamble detection
    // P G P G, G G G P, G P G G, G G G G
    // gap = p[1] + p[8] + p[10] + p[15] + s4[3] + s4[11], s4[x] = p[x] + .. + p[x+3]
    // s4[11] for these 16 positions is s4[3] lanes 8-15, then lanes 0-7 of the next 16

    // p[0..47] as 3 loads per 16 positions (all inside the row: the search stops
    // 2 * LONG_FRAME before its end), the shifted views by vext
    const uint8x8_t vthres = vdup_n_u8((uint8_t) thres);
    const uint8x16_t vfloor = vdupq_n_u8((uint8_t) floor);     // every sample at least the floor
    uint8x16_t qa = vmaxq_u8(vld1q_u8(p), vfloor), qb = vmaxq_u8(vld1q_u8(p + 16), vfloor);
    for (int k = 0; k < 16 * n16; k += 16, p += 16) {
        const uint8x16_t qc = vmaxq_u8(vld1q_u8(p + 32), vfloor);
#ifdef PREAMBLE_PREFETCH
        __builtin_prefetch(p + 32 + PREAMBLE_PREFETCH);    // a hint: past the row's end is harmless
#endif
#define V(n) ((n) < 16 ? vextq_u8(qa, qb, (n) & 15) : vextq_u8(qb, qc, (n) & 15))
        const uint8x16_t v0 = qa, v1 = V(1), v2 = V(2), v3 = V(3), v4 = V(4), v5 = V(5), v6 = V(6);
        const uint8x16_t v7 = V(7), v8 = V(8), v9 = V(9), v10 = V(10), v15 = V(15);
        const uint8x16_t v19 = V(19), v20 = V(20), v21 = V(21), v22 = V(22);
#undef V
        // s4[3] of these 16 and of the next 16 (lanes 0-7 of the latter give s4[11] 8-15)
        const uint16x8_t s4lo = vaddq_u16(vaddl_u8(vget_low_u8(v3), vget_low_u8(v4)), vaddl_u8(vget_low_u8(v5), vget_low_u8(v6)));
        const uint16x8_t s4hi = vaddq_u16(vaddl_u8(vget_high_u8(v3), vget_high_u8(v4)), vaddl_u8(vget_high_u8(v5), vget_high_u8(v6)));
        const uint16x8_t s4n = vaddq_u16(vaddl_u8(vget_low_u8(v19), vget_low_u8(v20)), vaddl_u8(vget_low_u8(v21), vget_low_u8(v22)));
        const uint16x8_t gap_lo = vaddq_u16(vaddq_u16(vaddl_u8(vget_low_u8(v1), vget_low_u8(v8)),
                                                      vaddl_u8(vget_low_u8(v10), vget_low_u8(v15))),
                                            vaddq_u16(s4lo, s4hi));
        const uint16x8_t gap_hi = vaddq_u16(vaddq_u16(vaddl_u8(vget_high_u8(v1), vget_high_u8(v8)),
                                                      vaddl_u8(vget_high_u8(v10), vget_high_u8(v15))),
                                            vaddq_u16(s4hi, s4n));
        const uint8x16_t m = vminq_u8(vminq_u8(v0, v2), vminq_u8(v7, v9));
        vst1q_u8(out + k, vcombine_u8(preamble_metric8_neon(vget_low_u8(m), gap_lo, vthres),
                                      preamble_metric8_neon(vget_high_u8(m), gap_hi, vthres)));
        qa = qb;
        qb = qc;
    }
}

// Locate preamble
int STARCH_IMPL(locate_preamble, neon) (const uint8_t * restrict pp, int nt, unsigned thres, unsigned floor, uint8_t * restrict mm)
{
   int stride = NU_STRIDE(nt); // Stride
   int count[6];               // Number of positions to evaluate in each phase
   int cmin = 0x7fffffff;

   for (int j = 0; j < 6; j++) {
       int plen = (nt + 5 - j) / 6; // Length of each phase
       plen -= 2 * LONG_FRAME;      // No point in searching at end
       count[j] = plen - 15;
       cmin = MIN(cmin, count[j]);
   }

   // All phases together, a block at a time, so the outputs can be interleaved on store
   int i = 0;
   while (i + 16 <= cmin) {
       const int n16 = MIN((cmin - i) / 16, PREAMBLE_BLOCK / 16);
       uint8_t t[6][PREAMBLE_BLOCK];

       for (int j = 0; j < 6; j++)
           preamble_metric_block_neon(&pp[j*stride + i], n16, thres, floor, t[j]);

       // mm[6*(i+k) + j] = t[j][k]: interleave phases in pairs, then 3-way as 16-bit
       uint8_t * restrict mp = &mm[6*i];
       for (int k = 0; k < 16 * n16; k += 8, mp += 48) {
           const uint8x8x2_t z01 = vzip_u8(vld1_u8(t[0] + k), vld1_u8(t[1] + k));
           const uint8x8x2_t z23 = vzip_u8(vld1_u8(t[2] + k), vld1_u8(t[3] + k));
           const uint8x8x2_t z45 = vzip_u8(vld1_u8(t[4] + k), vld1_u8(t[5] + k));
           uint16x8x3_t o;
           o.val[0] = vreinterpretq_u16_u8(vcombine_u8(z01.val[0], z01.val[1]));
           o.val[1] = vreinterpretq_u16_u8(vcombine_u8(z23.val[0], z23.val[1]));
           o.val[2] = vreinterpretq_u16_u8(vcombine_u8(z45.val[0], z45.val[1]));
           vst3q_u16((uint16_t *) mp, o);
       }
       i += 16 * n16;
   }

   // Remainder
   for (int j = 0; j < 6; j++)
       for (int k = i; k < count[j]; k++)
           mm[6*k + j] = preamble_metric1(&pp[j*stride + k], thres, floor);

   return METRIC_SIZE(nt);
}


// Input conversion, as the generic iqdata_conv_* (dsp/helpers/demod2400x_iqconv.h)

// 16 raw samples as 12-bit I and Q (samples 0-7 in [0], 8-15 in [1])
typedef struct {
    int16x8_t i[2];
    int16x8_t q[2];
} iq16x16_neon_t;

static inline __attribute__((always_inline)) iq16x16_neon_t iqconv_load_uc8_neon(const uc8_t *in)
{
    const uint8x16x2_t v = vld2q_u8((const uint8_t *) in);    // I0-15, Q0-15
    const int16x8_t c = vdupq_n_s16(2040);
    iq16x16_neon_t r;
    // (2 * v - 255) * 8 = 16 * v - 2040
    r.i[0] = vsubq_s16(vreinterpretq_s16_u16(vshll_n_u8(vget_low_u8(v.val[0]), 4)), c);
    r.i[1] = vsubq_s16(vreinterpretq_s16_u16(vshll_n_u8(vget_high_u8(v.val[0]), 4)), c);
    r.q[0] = vsubq_s16(vreinterpretq_s16_u16(vshll_n_u8(vget_low_u8(v.val[1]), 4)), c);
    r.q[1] = vsubq_s16(vreinterpretq_s16_u16(vshll_n_u8(vget_high_u8(v.val[1]), 4)), c);
    return r;
}

static inline __attribute__((always_inline)) iq16x16_neon_t iqconv_load_sc16_neon(const sc16_t *in)
{
    const int16x8x2_t a = vld2q_s16((const int16_t *) in);
    const int16x8x2_t b = vld2q_s16((const int16_t *) (in + 8));
    iq16x16_neon_t r;
    r.i[0] = vshrq_n_s16(a.val[0], 4);
    r.i[1] = vshrq_n_s16(b.val[0], 4);
    r.q[0] = vshrq_n_s16(a.val[1], 4);
    r.q[1] = vshrq_n_s16(b.val[1], 4);
    return r;
}

static inline __attribute__((always_inline)) int16x8_t clamp12_s16x8_neon(const int16x8_t v)
{
    return vmaxq_s16(vminq_s16(v, vdupq_n_s16(2047)), vdupq_n_s16(-2048));
}

static inline __attribute__((always_inline)) iq16x16_neon_t iqconv_load_sc16q11_neon(const sc16_t *in)
{
    const int16x8x2_t a = vld2q_s16((const int16_t *) in);
    const int16x8x2_t b = vld2q_s16((const int16_t *) (in + 8));
    iq16x16_neon_t r;
    r.i[0] = clamp12_s16x8_neon(a.val[0]);
    r.i[1] = clamp12_s16x8_neon(b.val[0]);
    r.q[0] = clamp12_s16x8_neon(a.val[1]);
    r.q[1] = clamp12_s16x8_neon(b.val[1]);
    return r;
}

// Same as iqconv_dc_block() for a full block. off = [I, Q] offsets; the block sum
// of (raw - corr) is sum(raw) - 16 * corr, so the serial part is just a few ops.
static inline __attribute__((always_inline))
void iqconv_block_neon(const iq16x16_neon_t r, int16_t * restrict out, int32x2_t *off,
                       uint64x2_t *acc_power)
{
    const int32x2_t corr = vrshr_n_s32(*off, IQ_DC_SHIFT);              // (off + 8192) >> 14
    const int32x2_t sums = hsum2_s32x4_neon(vpaddlq_s16(vaddq_s16(r.i[0], r.i[1])),
                                            vpaddlq_s16(vaddq_s16(r.q[0], r.q[1])));
    *off = vadd_s32(*off, vsub_s32(sums, vshl_n_s32(corr, 4)));

    const int16x4_t c16 = vmovn_s32(vcombine_s32(corr, corr));          // [ci, cq, ci, cq]
    const int16x8_t ci = vdupq_lane_s16(c16, 0);
    const int16x8_t cq = vdupq_lane_s16(c16, 1);

    uint32x4_t power = vdupq_n_u32(0);
    for (int h = 0; h < 2; ++h) {
        int16x8x2_t x;
        x.val[0] = clamp12_s16x8_neon(vsubq_s16(r.i[h], ci));
        x.val[1] = clamp12_s16x8_neon(vsubq_s16(r.q[h], cq));
        vst2q_s16(out + 16 * h, x);

        const uint32x4_t m0 = vreinterpretq_u32_s32(
            vmlal_s16(vmull_s16(vget_low_s16(x.val[0]), vget_low_s16(x.val[0])), vget_low_s16(x.val[1]), vget_low_s16(x.val[1])));
        const uint32x4_t m1 = vreinterpretq_u32_s32(
            vmlal_s16(vmull_s16(vget_high_s16(x.val[0]), vget_high_s16(x.val[0])), vget_high_s16(x.val[1]), vget_high_s16(x.val[1])));
        power = vaddq_u32(power, vaddq_u32(m0, m1));
    }

    *acc_power = vpadalq_u32(*acc_power, power);
}

#define IQDATA_CONV_NEON_BODY(fmt)                                                            \
    int16_t * restrict out = (int16_t *) out_u;                                               \
    int32x2_t off = vld1_s32(dc_in);                                                      \
    uint64x2_t acc_power = vdupq_n_u64(0);                                                    \
    unsigned n = 0;                                                                           \
                                                                                              \
    for (; n + IQ_DC_BLOCK <= len; n += IQ_DC_BLOCK)                                          \
        iqconv_block_neon(iqconv_load_##fmt##_neon(in + n), out + 2 * n, &off, &acc_power);       \
                                                                                              \
    vst1_s32(dc_out, off);                                                                 \
    uint64_t sum_power = vgetq_lane_u64(acc_power, 0) + vgetq_lane_u64(acc_power, 1);         \
                                                                                              \
    if (n < len) {                                                                            \
        int16_t raw[2 * IQ_DC_BLOCK];                                                         \
        iqconv_raw_##fmt(in + n, raw, len - n);                                               \
        iqconv_dc_block(raw, out + 2 * n, len - n, dc_out, &sum_power);                    \
    }                                                                                         \
                                                                                              \
    iqconv_stats(sum_power, len, out_power);

void STARCH_IMPL(iqdata_conv_uc8, neon) (const uc8_t * restrict in, uint16_t * restrict out_u, unsigned len,
                                         const int32_t *dc_in, int32_t *dc_out, double *out_power)
{
    IQDATA_CONV_NEON_BODY(uc8)
}

void STARCH_IMPL(iqdata_conv_sc16, neon) (const sc16_t * restrict in, uint16_t * restrict out_u, unsigned len,
                                          const int32_t *dc_in, int32_t *dc_out, double *out_power)
{
    IQDATA_CONV_NEON_BODY(sc16)
}

void STARCH_IMPL(iqdata_conv_sc16q11, neon) (const sc16_t * restrict in, uint16_t * restrict out_u, unsigned len,
                                             const int32_t *dc_in, int32_t *dc_out, double *out_power)
{
    IQDATA_CONV_NEON_BODY(sc16q11)
}


// 8 bytes from 4 groups of 16 chip pairs (2 bytes each): each bit's mask weighted by its
// place, then 3 levels of pairwise adds put byte k in lane k, with no moves out of the NEON
// registers (which stall an in-order core). The capped contrasts of the 4 groups add up as
// bytes (at most 4 * DECODE_BITS_CAP = 128) before widening into *qual.
static inline __attribute__((always_inline))
uint8x8_t decode_bits8_neon(const uint8x16x2_t g[4], uint32x4_t *qual)
{
    static const uint8_t weights[16] = { 128, 64, 32, 16, 8, 4, 2, 1, 128, 64, 32, 16, 8, 4, 2, 1 };
    const uint8x16_t w = vld1q_u8(weights), cap = vdupq_n_u8(DECODE_BITS_CAP);
    uint8x8_t d[4];
    uint8x16_t s = vdupq_n_u8(0);

    for (int k = 0; k < 4; k++) {
        const uint8x16_t b = vandq_u8(vcgtq_u8(g[k].val[0], g[k].val[1]), w);
        d[k] = vpadd_u8(vget_low_u8(b), vget_high_u8(b));
        s = vaddq_u8(s, vminq_u8(vabdq_u8(g[k].val[0], g[k].val[1]), cap));
    }
    *qual = vpadalq_u16(*qual, vpaddlq_u8(s));
    return vpadd_u8(vpadd_u8(d[0], d[1]), vpadd_u8(d[2], d[3]));
}
_Static_assert(4 * DECODE_BITS_CAP <= 255, "decode_bits8_neon: byte sums of the capped contrasts");

// Decode bits from chip pairs (see demod2400x_dsp.h): 8 bytes at a time; a 56-bit half
// frame (7 bytes, the decoder's usual call) loads exactly its 112 chips and stores 7 bytes;
// any other remainder one byte = 8 pairs per vld2
void STARCH_IMPL(decode_bits, neon) (const uint8_t * restrict p, unsigned nbytes, uint8_t * restrict msg,
                                     unsigned * restrict quality)
{
    static const uint8_t weights[8] = { 128, 64, 32, 16, 8, 4, 2, 1 };
    const uint8x8_t w = vld1_u8(weights);
    uint32x4_t qual8 = vdupq_n_u32(0);
    uint32x2_t qual = vdup_n_u32(0);
    unsigned i = 0;

    for (; i + 8 <= nbytes; i += 8) {
        const uint8_t *q = p + 16 * i;
        const uint8x16x2_t g[4] = { vld2q_u8(q), vld2q_u8(q + 32), vld2q_u8(q + 64), vld2q_u8(q + 96) };
        vst1_u8(msg + i, decode_bits8_neon(g, &qual8));
    }
    if (nbytes - i == 7) {
        const uint8_t *q = p + 16 * i;
        const uint8x8x2_t t = vld2_u8(q + 96);
        const uint8x8_t z = vdup_n_u8(0);           // byte 7: no bits, no contrast
        const uint8x16x2_t g[4] = { vld2q_u8(q), vld2q_u8(q + 32), vld2q_u8(q + 64),
                                    { { vcombine_u8(t.val[0], z), vcombine_u8(t.val[1], z) } } };
        const uint8x8_t m = decode_bits8_neon(g, &qual8);
        uint8_t *o = msg + i;                       // straight from the NEON register
        vst1_lane_u8(o, m, 0); vst1_lane_u8(o + 1, m, 1); vst1_lane_u8(o + 2, m, 2); vst1_lane_u8(o + 3, m, 3);
        vst1_lane_u8(o + 4, m, 4); vst1_lane_u8(o + 5, m, 5); vst1_lane_u8(o + 6, m, 6);
        i += 7;
    }
    qual = vadd_u32(vget_low_u32(qual8), vget_high_u32(qual8));

    for (; i < nbytes; i++) {
        const uint8x8x2_t ab = vld2_u8(p + 16 * i);       // val[0] = first chips, val[1] = second
        const uint8x8_t bits = vand_u8(vcgt_u8(ab.val[0], ab.val[1]), w);
#ifdef __aarch64__
        msg[i] = vaddv_u8(bits);
#else
        uint8x8_t b8 = vpadd_u8(bits, bits);
        b8 = vpadd_u8(b8, b8);
        msg[i] = vget_lane_u8(vpadd_u8(b8, b8), 0);
#endif
        qual = vpadal_u16(qual, vpaddl_u8(vmin_u8(vabd_u8(ab.val[0], ab.val[1]), vdup_n_u8(DECODE_BITS_CAP))));
    }

#ifdef __aarch64__
    const uint32_t q = vaddv_u32(qual);
#else
    const uint32_t q = vget_lane_u32(vpadd_u32(qual, qual), 0);
#endif
    // the usual 7 bytes as a constant: a multiply instead of a divide (a library call on ARMv7)
    *quality = nbytes == 7 ? DECODE_BITS_QUALITY(q, 7u) : DECODE_BITS_QUALITY(q, nbytes);
}


// Coherent decode (see demod2400x_coherent.h for the exact definition), 8 lanes at a time.
// vqrdmulh(a, b) = sat((2ab + 2^15) >> 16) = (ab + 2^14) >> 15 = coh_mulq15(a, b); it only
// saturates for -32768 * -32768, which can't occur (chips < 2^13, phasors within +-32767).
// Integer sums are exact, so adding lanes in a different order gives the same result.

static inline __attribute__((always_inline)) int32_t coh_hsum_s32_neon(int32x4_t v)
{
#ifdef __aarch64__
    return vaddvq_s32(v);
#else
    int32x2_t s = vadd_s32(vget_low_s32(v), vget_high_s32(v));
    return vget_lane_s32(vpadd_s32(s, s), 0);
#endif
}

static inline __attribute__((always_inline)) uint32_t coh_hsum_u32_neon(uint32x4_t v)
{
#ifdef __aarch64__
    return vaddvq_u32(v);
#else
    uint32x2_t s = vadd_u32(vget_low_u32(v), vget_high_u32(v));
    return vget_lane_u32(vpadd_u32(s, s), 0);
#endif
}

static inline __attribute__((always_inline)) int32_t coh_hsum_s16_neon(int16x8_t v)
{
    return coh_hsum_s32_neon(vpaddlq_s16(v));
}

// 8 compare results (all ones / zero) -> one byte, lane 0 in the top bit
static inline __attribute__((always_inline)) uint8_t coh_bits8_neon(uint16x8_t mask)
{
    static const uint16_t weights[8] = { 128, 64, 32, 16, 8, 4, 2, 1 };
    const uint16x8_t b = vandq_u16(mask, vld1q_u16(weights));
#ifdef __aarch64__
    return (uint8_t) vaddvq_u16(b);
#else
    uint16x4_t s = vadd_u16(vget_low_u16(b), vget_high_u16(b));
    s = vpadd_u16(s, s);
    return (uint8_t) vget_lane_u16(vpadd_u16(s, s), 0);
#endif
}

// x * p (complex, Q15 phasor p), 8 lanes
static inline __attribute__((always_inline))
void coh_rot_neon(int16x8_t xr, int16x8_t xi, int16x8_t pr, int16x8_t pi, int16x8_t *rr, int16x8_t *ri)
{
    *rr = vsubq_s16(vqrdmulhq_s16(xr, pr), vqrdmulhq_s16(xi, pi));
    *ri = vaddq_s16(vqrdmulhq_s16(xr, pi), vqrdmulhq_s16(xi, pr));
}

// One chip's partial sums, I/Q kept interleaved: 8 complex taps from p loaded as they
// are and multiplied by the interleaved coefficients c = [c0, c0, c1, c1, ..] (c[0] taps
// 0..3, c[1] taps 4..7), giving lanes [I, Q, I, Q] (each I and Q split over two lanes)
static inline __attribute__((always_inline))
int32x4_t coh_chip_partial_neon(const int16_t *p, const int16x8_t *c)
{
    const int16x8_t v0 = vld1q_s16(p), v1 = vld1q_s16(p + 8);
    int32x4_t s = vmull_s16(vget_low_s16(v0), vget_low_s16(c[0]));
    s = vmlal_s16(s, vget_high_s16(v0), vget_high_s16(c[0]));
    s = vmlal_s16(s, vget_low_s16(v1), vget_low_s16(c[1]));
    return vmlal_s16(s, vget_high_s16(v1), vget_high_s16(c[1]));
}

#if defined(__arm__)
// ARMv7: the 5 steps of coh_chips32_neon's 4-chip loop for one tap set (chips k, k+5, .., k+95),
// as Cortex-A53-scheduled asm generated by sim/coh_chips_armv7_asm.py, in two versions by the
// alignment of p, which is the same for all 5 steps (p moves 96 bytes a step). On the 4-byte
// off one, p - 2 is aligned: misaligned loads cost twice as much. The 4 windows of a step
// start 3 D registers apart, so 13 D registers hold them all without vext.
// c32: chip k; mx: running maximum of |I| and |Q| (2 lanes, 8-byte aligned)
#define COH_CHIPS20_CLOBBERS \
    "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15", \
    "d16", "d17", "d18", "d19", "d20", "d21", "d22", "d23", "d24", "d25", "d26", "d27", "d28", "d29", "d30", "d31", "memory"
static inline __attribute__((always_inline))
void coh_chips20_armv7(const int16_t *p, const int16x8_t *c, int32_t *c32, uint32_t *mx)
{
    int32_t *o = c32, *o2 = c32 + 10;   // chips k, k+10 and k+5, k+15 of each step
    const int s80 = 80;                 // bytes from chip k to k+10
    if (!((uintptr_t) p & 7)) {
        __asm__ volatile(
#include "dsp/helpers/demod2400x_coh_chips_armv7_aligned.h"
            : [p] "+r" (p), [o] "+r" (o), [o2] "+r" (o2)
            : [c] "r" (c), [mx] "r" (mx), [s80] "r" (s80)
            : COH_CHIPS20_CLOBBERS);
    } else {
        p -= 2;
        __asm__ volatile(
#include "dsp/helpers/demod2400x_coh_chips_armv7_shifted.h"
            : [p] "+r" (p), [o] "+r" (o), [o2] "+r" (o2)
            : [c] "r" (c), [mx] "r" (mx), [s80] "r" (s80)
            : COH_CHIPS20_CLOBBERS);
    }
}
#undef COH_CHIPS20_CLOBBERS
// the 4-chip loop runs exactly 5 times for every j = 0 .. 4
_Static_assert(4 + 80 + 15 < 2 * COH_HALF && 100 + 15 >= 2 * COH_HALF, "coh_chips20_armv7: 5 steps");
#endif

// Chips of the 56 bits of a half, int32 I/Q interleaved, in chip order (a, b of each
// bit): c32[2k] = I, c32[2k+1] = Q of chip k; returns the largest |I| or |Q|.
// Chip k is at 12 MHz position t0 + 6k, and 6k mod 5 = k mod 5, so chips j, j+5, j+10, ..
// share one tap set, kept in registers, and are 6 samples apart. Each chip's partial sums
// fold to [I, Q] with a 64-bit add, with no moves out of the NEON registers (which stall
// an in-order core such as the Cortex-A53)
static uint32_t coh_chips32_neon(const int16_t *iq, int pos, const int16x8_t (*ci)[2], int32_t *c32)
{
    uint32x2_t mx = vdup_n_u32(0);
#if defined(__arm__)
    uint32_t mxa[2] __attribute__((aligned(8))) = { 0, 0 };
#endif
    for (int j = 0; j < 5; j++) {
        const int t = pos + COH_DATA_OFFSET + 6 * j;
        const int16x8_t *c = ci[t % 5];
        const int16_t *p = iq + 2 * (t / 5);
        int k = j;
#if defined(__arm__)
        if (!((uintptr_t) p & 3)) {     // always, for an iq buffer of int16 I/Q pairs
            coh_chips20_armv7(p, c, c32 + 2 * k, mxa);
            k += 100;
            p += 240;
        }
#endif
        // 4 chips at a time, step by step, so an in-order core overlaps their latencies
        for (; k + 15 < 2 * COH_HALF; k += 20, p += 48) {
            // the 4 windows (12 int16 apart, p .. p + 51) from 7 loads, 3 parts by vext
            // (none reads past the last window)
            const int16x8_t a0 = vld1q_s16(p), a1 = vld1q_s16(p + 8), q2 = vld1q_s16(p + 16);
            const int16x8_t d0 = vld1q_s16(p + 24), d1 = vld1q_s16(p + 32), q5 = vld1q_s16(p + 40), e1 = vld1q_s16(p + 44);
            const int16x8_t b0 = vextq_s16(a1, q2, 4), b1 = vextq_s16(q2, d0, 4), e0 = vextq_s16(d1, q5, 4);
            int32x4_t sa = vmull_s16(vget_low_s16(a0), vget_low_s16(c[0]));
            int32x4_t sb = vmull_s16(vget_low_s16(b0), vget_low_s16(c[0]));
            int32x4_t sd = vmull_s16(vget_low_s16(d0), vget_low_s16(c[0]));
            int32x4_t se = vmull_s16(vget_low_s16(e0), vget_low_s16(c[0]));
            sa = vmlal_s16(sa, vget_high_s16(a0), vget_high_s16(c[0]));
            sb = vmlal_s16(sb, vget_high_s16(b0), vget_high_s16(c[0]));
            sd = vmlal_s16(sd, vget_high_s16(d0), vget_high_s16(c[0]));
            se = vmlal_s16(se, vget_high_s16(e0), vget_high_s16(c[0]));
            sa = vmlal_s16(sa, vget_low_s16(a1), vget_low_s16(c[1]));
            sb = vmlal_s16(sb, vget_low_s16(b1), vget_low_s16(c[1]));
            sd = vmlal_s16(sd, vget_low_s16(d1), vget_low_s16(c[1]));
            se = vmlal_s16(se, vget_low_s16(e1), vget_low_s16(c[1]));
            sa = vmlal_s16(sa, vget_high_s16(a1), vget_high_s16(c[1]));
            sb = vmlal_s16(sb, vget_high_s16(b1), vget_high_s16(c[1]));
            sd = vmlal_s16(sd, vget_high_s16(d1), vget_high_s16(c[1]));
            se = vmlal_s16(se, vget_high_s16(e1), vget_high_s16(c[1]));
            const int32x2_t va = vadd_s32(vget_low_s32(sa), vget_high_s32(sa)), vb = vadd_s32(vget_low_s32(sb), vget_high_s32(sb));
            const int32x2_t vd = vadd_s32(vget_low_s32(sd), vget_high_s32(sd)), ve = vadd_s32(vget_low_s32(se), vget_high_s32(se));
            vst1_s32(c32 + 2 * k, va);
            vst1_s32(c32 + 2 * k + 10, vb);
            vst1_s32(c32 + 2 * k + 20, vd);
            vst1_s32(c32 + 2 * k + 30, ve);
            mx = vmax_u32(mx, vmax_u32(vreinterpret_u32_s32(vabs_s32(va)), vreinterpret_u32_s32(vabs_s32(vb))));
            mx = vmax_u32(mx, vmax_u32(vreinterpret_u32_s32(vabs_s32(vd)), vreinterpret_u32_s32(vabs_s32(ve))));
        }
        for (; k < 2 * COH_HALF; k += 5, p += 12) {
            const int32x4_t s = coh_chip_partial_neon(p, c);
            const int32x2_t v = vadd_s32(vget_low_s32(s), vget_high_s32(s));
            vst1_s32(c32 + 2 * k, v);
            mx = vmax_u32(mx, vreinterpret_u32_s32(vabs_s32(v)));
        }
    }
#if defined(__arm__)
    mx = vmax_u32(mx, vld1_u32(mxa));
#endif
    return vget_lane_u32(vpmax_u32(mx, mx), 0);
}

// int32 chips of bits 0 .. n-1 -> int16 a/b (shift, clamp), 4 bits at a time. The
// shift (coh_shift of the largest |I| or |Q|) leaves every value in -2^13 .. 2^13 - 1,
// so it narrows to int16 first, and only -2^13 needs the clamp to -(2^13 - 1);
// [aI aQ bI bQ] of 4 bits are then split by two unzips (vuzp: on the Pi 3 the four
// vtrn this replaced took 3 cycles each, plus register copies)
// Also returns the sum of the bits' pulse amplitudes for the clamp (coh_amp16 of the
// larger chip), made while the chips are in registers
static int32_t coh_chips16_neon(const int32_t *c32, int n, int shift,
                                int16_t *ar, int16_t *ai, int16_t *br, int16_t *bi)
{
    const int32x4_t sh = vdupq_n_s32(-shift);
    int32x4_t asum = vdupq_n_s32(0);
    const int16x8_t nlim = vdupq_n_s16(-((1 << COH_CHIP_BITS) - 1));
    for (int i = 0; i < n; i += 4) {
#define COH_N2(k) vmaxq_s16(vcombine_s16(vmovn_s32(vshlq_s32(vld1q_s32(c32 + 4 * i + 8 * (k)), sh)), \
                                                   vmovn_s32(vshlq_s32(vld1q_s32(c32 + 4 * i + 8 * (k) + 4), sh))), nlim)
        const int16x8_t x01 = COH_N2(0), x23 = COH_N2(1);      // bits i, i+1 and i+2, i+3
#undef COH_N2
        const int16x8x2_t u = vuzpq_s16(x01, x23);     // [aI0 bI0 aI1 bI1 aI2 bI2 aI3 bI3], [the Qs]
        const int16x8x2_t v = vuzpq_s16(u.val[0], u.val[1]);   // [aI0..3 aQ0..3], [bI0..3 bQ0..3]
        vst1_s16(ar + i, vget_low_s16(v.val[0]));
        vst1_s16(ai + i, vget_high_s16(v.val[0]));
        vst1_s16(br + i, vget_low_s16(v.val[1]));
        vst1_s16(bi + i, vget_high_s16(v.val[1]));
        // |z| ~ max(|re|, |im|) + min(|re|, |im|) / 2 of each chip; the larger of the bit's two
        const int16x8_t aa = vabsq_s16(v.val[0]), ab = vabsq_s16(v.val[1]);
        const int16x4_t ma = vsra_n_s16(vmax_s16(vget_low_s16(aa), vget_high_s16(aa)), vmin_s16(vget_low_s16(aa), vget_high_s16(aa)), 1);
        const int16x4_t mb = vsra_n_s16(vmax_s16(vget_low_s16(ab), vget_high_s16(ab)), vmin_s16(vget_low_s16(ab), vget_high_s16(ab)), 1);
        asum = vaddw_s16(asum, vmax_s16(ma, mb));
    }
#ifdef __aarch64__
    return vaddvq_s32(asum);
#else
    const int32x2_t a2 = vadd_s32(vget_low_s32(asum), vget_high_s32(asum));
    return vget_lane_s32(vpadd_s32(a2, a2), 0);
#endif
}

// One half of the frame, bits first .. first+55, on its own (as coh_half_generic)
// coh_wide_regroup, 8 blocks at a time: rotate by wide bin k (transposed table), sum
// each 4 with pairwise adds (int16, wrapping, so any order gives the same), >> 2
static inline __attribute__((always_inline))
void coh_wide_regroup_neon(const int16_t *wr, const int16_t *wi, int k, int16_t *br, int16_t *bi)
{
    for (int q = 0; q < 32; q += 8) {
        int16x8_t rr, ri;
        coh_rot_neon(vld1q_s16(wr + q), vld1q_s16(wi + q), vld1q_s16(&coh_widet_re[k][q]), vld1q_s16(&coh_widet_im[k][q]), &rr, &ri);
        const int16x4_t pr = vpadd_s16(vget_low_s16(rr), vget_high_s16(rr));
        const int16x4_t pi = vpadd_s16(vget_low_s16(ri), vget_high_s16(ri));
        const int16x4_t sr = vshr_n_s16(vpadd_s16(pr, pr), 2), si = vshr_n_s16(vpadd_s16(pi, pi), 2);
        vst1_lane_s32((int32_t *) (br + q / 4), vreinterpret_s32_s16(sr), 0);
        vst1_lane_s32((int32_t *) (bi + q / 4), vreinterpret_s32_s16(si), 0);
    }
}

// One block of a bin search: block m (lane l of the int16x4 pair wr, wi) rotated by
// the 8 bins j.. of table t (t##_re/im[m][j]) and added to the accumulators. A lane
// multiply instead of a broadcast; vqrdmulh is symmetric, so the products are those of
// coh_rot_neon, and the int16 adds wrap, so splitting them over two accumulators
// gives the same sums
#define COH_LROT(t, j, accr, acci, wr, wi, l, m) do { \
        const int16x8_t _tr = vld1q_s16(&t##_re[m][j]), _ti = vld1q_s16(&t##_im[m][j]); \
        accr = vaddq_s16(accr, vsubq_s16(vqrdmulhq_lane_s16(_tr, wr, l), vqrdmulhq_lane_s16(_ti, wi, l))); \
        acci = vaddq_s16(acci, vaddq_s16(vqrdmulhq_lane_s16(_ti, wr, l), vqrdmulhq_lane_s16(_tr, wi, l))); \
    } while (0)

// coh_wide_peak (demod2400x_coherent.h) in NEON, the same arithmetic: stages 1 and 2 on
// 8 and 4 lanes, then a 4x4 transpose so that stages 3 and 4 are between registers
// (register e, lane g = in-place position 4 g + e). The peak is found in that order:
// the largest power, then the lowest bin (coh_wfft_bin) holding it, as coh_argmax
static inline __attribute__((always_inline))
void coh_rot4_neon(int16x4_t xr, int16x4_t xi, int16x4_t pr, int16x4_t pi, int16x4_t *rr, int16x4_t *ri)
{
    *rr = vsub_s16(vqrdmulh_s16(xr, pr), vqrdmulh_s16(xi, pi));
    *ri = vadd_s16(vqrdmulh_s16(xr, pi), vqrdmulh_s16(xi, pr));
}

static inline __attribute__((always_inline))
void coh_tr4_neon(int16x4_t g0, int16x4_t g1, int16x4_t g2, int16x4_t g3, int16x4_t *c)
{
    const int16x4x2_t t01 = vtrn_s16(g0, g1), t23 = vtrn_s16(g2, g3);
    const int32x2x2_t u0 = vtrn_s32(vreinterpret_s32_s16(t01.val[0]), vreinterpret_s32_s16(t23.val[0]));
    const int32x2x2_t u1 = vtrn_s32(vreinterpret_s32_s16(t01.val[1]), vreinterpret_s32_s16(t23.val[1]));
    c[0] = vreinterpret_s16_s32(u0.val[0]);
    c[2] = vreinterpret_s16_s32(u0.val[1]);
    c[1] = vreinterpret_s16_s32(u1.val[0]);
    c[3] = vreinterpret_s16_s32(u1.val[1]);
}

static int coh_wide_peak_neon(const int16_t *xr, const int16_t *xi)
{
    int16x8_t ar, ai, br, bi;
    coh_rot_neon(vld1q_s16(xr), vld1q_s16(xi), vld1q_s16(coh_wfft_pre_re), vld1q_s16(coh_wfft_pre_im), &ar, &ai);
    coh_rot_neon(vld1q_s16(xr + 8), vld1q_s16(xi + 8), vld1q_s16(coh_wfft_pre_re + 8), vld1q_s16(coh_wfft_pre_im + 8), &br, &bi);
    // stage 1
    const int16x8_t sr = vaddq_s16(ar, br), si = vaddq_s16(ai, bi);
    int16x8_t dr, di;
    coh_rot_neon(vsubq_s16(ar, br), vsubq_s16(ai, bi), vld1q_s16(coh_wfft_w_re), vld1q_s16(coh_wfft_w_im), &dr, &di);
    // stage 2: groups 0, 1 from s, 2, 3 from d
    const int16x4_t w4vr = vld1_s16(coh_wfft_w2_re), w4vi = vld1_s16(coh_wfft_w2_im);
    int16x4_t gr[4], gi[4];
    gr[0] = vadd_s16(vget_low_s16(sr), vget_high_s16(sr)); gi[0] = vadd_s16(vget_low_s16(si), vget_high_s16(si));
    coh_rot4_neon(vsub_s16(vget_low_s16(sr), vget_high_s16(sr)), vsub_s16(vget_low_s16(si), vget_high_s16(si)), w4vr, w4vi, &gr[1], &gi[1]);
    gr[2] = vadd_s16(vget_low_s16(dr), vget_high_s16(dr)); gi[2] = vadd_s16(vget_low_s16(di), vget_high_s16(di));
    coh_rot4_neon(vsub_s16(vget_low_s16(dr), vget_high_s16(dr)), vsub_s16(vget_low_s16(di), vget_high_s16(di)), w4vr, w4vi, &gr[3], &gi[3]);
    // transpose: c[e] lane g = group g element e
    int16x4_t cr[4], ci[4];
    coh_tr4_neon(gr[0], gr[1], gr[2], gr[3], cr);
    coh_tr4_neon(gi[0], gi[1], gi[2], gi[3], ci);
    const int16x4_t w0r = vdup_n_s16(32767), w0i = vdup_n_s16(0), w4qr = vdup_n_s16(0), w4qi = vdup_n_s16(-32767);
    // stage 3: (0, 2) twiddle W^0, (1, 3) twiddle W^4
    int16x4_t er[4], ei[4];
    er[0] = vadd_s16(cr[0], cr[2]); ei[0] = vadd_s16(ci[0], ci[2]);
    coh_rot4_neon(vsub_s16(cr[0], cr[2]), vsub_s16(ci[0], ci[2]), w0r, w0i, &er[2], &ei[2]);
    er[1] = vadd_s16(cr[1], cr[3]); ei[1] = vadd_s16(ci[1], ci[3]);
    coh_rot4_neon(vsub_s16(cr[1], cr[3]), vsub_s16(ci[1], ci[3]), w4qr, w4qi, &er[3], &ei[3]);
    // stage 4: (0, 1), (2, 3), twiddle W^0
    int16x4_t fr[4], fi[4];
    fr[0] = vadd_s16(er[0], er[1]); fi[0] = vadd_s16(ei[0], ei[1]);
    coh_rot4_neon(vsub_s16(er[0], er[1]), vsub_s16(ei[0], ei[1]), w0r, w0i, &fr[1], &fi[1]);
    fr[2] = vadd_s16(er[2], er[3]); fi[2] = vadd_s16(ei[2], ei[3]);
    coh_rot4_neon(vsub_s16(er[2], er[3]), vsub_s16(ei[2], ei[3]), w0r, w0i, &fr[3], &fi[3]);
    // the peak in FFT order
    const int32x4_t q0 = vmlal_s16(vmull_s16(fr[0], fr[0]), fi[0], fi[0]), q1 = vmlal_s16(vmull_s16(fr[1], fr[1]), fi[1], fi[1]);
    const int32x4_t q2 = vmlal_s16(vmull_s16(fr[2], fr[2]), fi[2], fi[2]), q3 = vmlal_s16(vmull_s16(fr[3], fr[3]), fi[3], fi[3]);
    const int32x4_t m4 = vmaxq_s32(vmaxq_s32(q0, q1), vmaxq_s32(q2, q3));
#ifdef __aarch64__
    const int32x4_t mv = vdupq_n_s32(vmaxvq_s32(m4));
#else
    int32x2_t m2 = vpmax_s32(vget_low_s32(m4), vget_high_s32(m4));
    m2 = vpmax_s32(m2, m2);
    const int32x4_t mv = vcombine_s32(m2, m2);
#endif
    const uint32x4_t none = vdupq_n_u32(16);
    const uint32x4_t c0 = vbslq_u32(vceqq_s32(q0, mv), vld1q_u32(coh_wfft_bin), none), c1 = vbslq_u32(vceqq_s32(q1, mv), vld1q_u32(coh_wfft_bin + 4), none);
    const uint32x4_t c2 = vbslq_u32(vceqq_s32(q2, mv), vld1q_u32(coh_wfft_bin + 8), none), c3 = vbslq_u32(vceqq_s32(q3, mv), vld1q_u32(coh_wfft_bin + 12), none);
    const uint32x4_t c = vminq_u32(vminq_u32(c0, c1), vminq_u32(c2, c3));
#ifdef __aarch64__
    return (int) vminvq_u32(c);
#else
    uint32x2_t c2m = vpmin_u32(vget_low_u32(c), vget_high_u32(c));
    c2m = vpmin_u32(c2m, c2m);
    return (int) vget_lane_u32(c2m, 0);
#endif
}


static int coh_half_neon(const int16_t *iq, int pos, int first, unsigned thres,
                         const int16x8_t (*ci)[2], uint8_t *out, uint16_t *rel, uint32_t *rho2_out, uint32_t *f_out, uint32_t *k_out, uint32_t *q)
{
    int32_t c32[4 * COH_HALF] __attribute__((aligned(16)));
    int16_t ar[COH_HALF], ai[COH_HALF], br[COH_HALF], bi[COH_HALF];
    int16_t Pr[COH_HALF], Pi[COH_HALF], Qr[COH_HALF], Qi[COH_HALF];

    // Chips and their shift
    const uint32_t cmax = coh_chips32_neon(iq, pos + 12 * first, ci, c32);
    const int cs = coh_shift(cmax, COH_CHIP_BITS);
    const int32_t asum = coh_chips16_neon(c32, COH_HALF, cs, ar, ai, br, bi);

    // Amplitude clamp at 0.9 x the mean pulse amplitude (coh_oct16), done as each
    // block is loaded below
    const int16_t lim = coh_clamp_limit(asum), lim2 = coh_clamp_limit2(lim);
    const int16x8_t cl = vdupq_n_s16(lim), ncl = vdupq_n_s16((int16_t) -lim);
    const int16x8_t cl2 = vdupq_n_s16(lim2), ncl2 = vdupq_n_s16((int16_t) -lim2);
#define COH_OCT(re, im) do { \
        const int16x8_t x_ = vmaxq_s16(vminq_s16(re, cl), ncl), y_ = vmaxq_s16(vminq_s16(im, cl), ncl); \
        const int16x8_t u_ = vmaxq_s16(vminq_s16(vaddq_s16(x_, y_), cl2), ncl2); \
        const int16x8_t v_ = vmaxq_s16(vminq_s16(vsubq_s16(x_, y_), cl2), ncl2); \
        re = vhaddq_s16(u_, v_); im = vhsubq_s16(u_, v_); \
    } while (0)

    // Carrier sample of each bit: the chip with the larger magnitude (|a|^2 >= |b|^2,
    // int32), as a 16-bit lane mask per bit; then 2-bit block sums of the samples, normalised
    uint16x8_t pick_a[COH_NBLOCKS];
    int32_t sre[COH_WBLK] __attribute__((aligned(16))), sim[COH_WBLK] __attribute__((aligned(16)));
    uint32x4_t mxb = vdupq_n_u32(0);
    for (int m = 0; m < COH_NBLOCKS; m++) {
        const int i = m * COH_BLOCK;
        int16x8_t xar = vld1q_s16(ar + i), xai = vld1q_s16(ai + i), xbr = vld1q_s16(br + i), xbi = vld1q_s16(bi + i);
        COH_OCT(xar, xai);
        COH_OCT(xbr, xbi);
        vst1q_s16(ar + i, xar); vst1q_s16(ai + i, xai); vst1q_s16(br + i, xbr); vst1q_s16(bi + i, xbi);
        const int32x4_t pal = vmlal_s16(vmull_s16(vget_low_s16(xar), vget_low_s16(xar)), vget_low_s16(xai), vget_low_s16(xai));
        const int32x4_t pah = vmlal_s16(vmull_s16(vget_high_s16(xar), vget_high_s16(xar)), vget_high_s16(xai), vget_high_s16(xai));
        const int32x4_t pbl = vmlal_s16(vmull_s16(vget_low_s16(xbr), vget_low_s16(xbr)), vget_low_s16(xbi), vget_low_s16(xbi));
        const int32x4_t pbh = vmlal_s16(vmull_s16(vget_high_s16(xbr), vget_high_s16(xbr)), vget_high_s16(xbi), vget_high_s16(xbi));
        pick_a[m] = vcombine_u16(vmovn_u32(vcgeq_s32(pal, pbl)), vmovn_u32(vcgeq_s32(pah, pbh)));
        const int32x4_t s2r = vpaddlq_s16(vbslq_s16(pick_a[m], xar, xbr));      // 4 sums of 2 bits
        const int32x4_t s2i = vpaddlq_s16(vbslq_s16(pick_a[m], xai, xbi));
        vst1q_s32(sre + 4 * m, s2r);
        vst1q_s32(sim + 4 * m, s2i);
        mxb = vmaxq_u32(mxb, vmaxq_u32(vreinterpretq_u32_s32(vabsq_s32(s2r)), vreinterpretq_u32_s32(vabsq_s32(s2i))));
    }
#undef COH_OCT
#ifdef __aarch64__
    const uint32_t bmax = vmaxvq_u32(mxb);
#else
    uint32x2_t mb2 = vmax_u32(vget_low_u32(mxb), vget_high_u32(mxb));
    const uint32_t bmax = vget_lane_u32(vpmax_u32(mb2, mb2), 0);
#endif
    const int bs = coh_shift(bmax, COH_WIDE_BITS);
    int16_t wr[32] __attribute__((aligned(16))) = { 0 }, wi[32] __attribute__((aligned(16))) = { 0 };
    for (int m = 0; m < COH_WBLK; m++) {
        wr[m] = (int16_t) (sre[m] >> bs);
        wi[m] = (int16_t) (sim[m] >> bs);
    }

    // Wide search, first stage: the peak of each 14-block piece over 16 wide bins
    int kc[2];
    for (int h = 0; h < 2; h++)
        kc[h] = coh_wide_peak_neon(wr + h * COH_WBLK / 2, wi + h * COH_WBLK / 2);

    // Second stage: around each peak, the central fine bins (two vectors); the stronger peak wins
    int k = kc[0], f = 0;
    int32_t pbest = -1;
    for (int c = 0; c < (kc[1] != kc[0] ? 2 : 1); c++) {
        int16_t br8[8] __attribute__((aligned(8))) = { 0 }, bi8[8] __attribute__((aligned(8))) = { 0 };
        coh_wide_regroup_neon(wr, wi, kc[c], br8, bi8);
        int32_t p[COH_BINS_PAD] __attribute__((aligned(16))) = { 0 };
        const int16x4_t r0 = vld1_s16(br8), r1 = vld1_s16(br8 + 4), i0 = vld1_s16(bi8), i1 = vld1_s16(bi8 + 4);
        for (int j = COH_REF_LO; j < COH_REF_HI; j += 8) {
            int16x8_t ar0 = vdupq_n_s16(0), ai0 = vdupq_n_s16(0), ar1 = vdupq_n_s16(0), ai1 = vdupq_n_s16(0);
            COH_LROT(coh_bin, j, ar0, ai0, r0, i0, 0, 0); COH_LROT(coh_bin, j, ar1, ai1, r0, i0, 1, 1);
            COH_LROT(coh_bin, j, ar0, ai0, r0, i0, 2, 2); COH_LROT(coh_bin, j, ar1, ai1, r0, i0, 3, 3);
            COH_LROT(coh_bin, j, ar0, ai0, r1, i1, 0, 4); COH_LROT(coh_bin, j, ar1, ai1, r1, i1, 1, 5);
            COH_LROT(coh_bin, j, ar0, ai0, r1, i1, 2, 6);
            const int16x8_t sre16 = vaddq_s16(ar0, ar1), sim16 = vaddq_s16(ai0, ai1);
            vst1q_s32(p + j, vmlal_s16(vmull_s16(vget_low_s16(sre16), vget_low_s16(sre16)), vget_low_s16(sim16), vget_low_s16(sim16)));
            vst1q_s32(p + j + 4, vmlal_s16(vmull_s16(vget_high_s16(sre16), vget_high_s16(sre16)), vget_high_s16(sim16), vget_high_s16(sim16)));
        }
        // first largest of the 32 powers: the maximum with NEON, then its first position
        int32x4_t m4 = vld1q_s32(p);
        for (int j = 4; j < COH_BINS; j += 4)
            m4 = vmaxq_s32(m4, vld1q_s32(p + j));
#ifdef __aarch64__
        const int32_t pmax = vmaxvq_s32(m4);
#else
        const int32x2_t m2 = vpmax_s32(vget_low_s32(m4), vget_high_s32(m4));
        const int32_t pmax = vget_lane_s32(vpmax_s32(m2, m2), 0);
#endif
        int best = 0;
        while (p[best] != pmax)
            best++;
        if (p[best] > pbest) {
            pbest = p[best];
            k = kc[c];
            f = coh_fine_index(p, best);
        }
    }
    int16_t rbr, rbi, rcr, rci;
    coh_steps(k, f, &rbr, &rbi, &rcr, &rci);

    // Phasors: first 8 one by one (as generic), then 8 at a time
    Pr[0] = 32767; Pi[0] = 0;
    for (int i = 1; i < 8; i++) {
        Pr[i] = (int16_t) (coh_mulq15(Pr[i - 1], rbr) - coh_mulq15(Pi[i - 1], rbi));
        Pi[i] = (int16_t) (coh_mulq15(Pr[i - 1], rbi) + coh_mulq15(Pi[i - 1], rbr));
    }
    const int16_t r8r = (int16_t) (coh_mulq15(Pr[7], rbr) - coh_mulq15(Pi[7], rbi));
    const int16_t r8i = (int16_t) (coh_mulq15(Pr[7], rbi) + coh_mulq15(Pi[7], rbr));
    // P and Q, 8 at a time
    for (int i = 0; i < COH_HALF; i += 8) {
        int16x8_t rr, ri;
        if (i >= 8) {
            coh_rot_neon(vld1q_s16(Pr + i - 8), vld1q_s16(Pi + i - 8), vdupq_n_s16(r8r), vdupq_n_s16(r8i), &rr, &ri);
            vst1q_s16(Pr + i, rr);
            vst1q_s16(Pi + i, ri);
        }
        coh_rot_neon(vld1q_s16(Pr + i), vld1q_s16(Pi + i), vdupq_n_s16(rcr), vdupq_n_s16(rci), &rr, &ri);
        vst1q_s16(Qr + i, rr);
        vst1q_s16(Qi + i, ri);
    }

    // Correlation
    int32x4_t hre = vdupq_n_s32(0), him = vdupq_n_s32(0);
    uint32x4_t e2v = vdupq_n_u32(0);
    for (int i = 0; i < COH_HALF; i += 8) {
        // rot(a, P) or rot(b, Q): select the chip and its phasor, then rotate once
        const uint16x8_t k = pick_a[i / 8];
        int16x8_t cre, cim;
        coh_rot_neon(vbslq_s16(k, vld1q_s16(ar + i), vld1q_s16(br + i)), vbslq_s16(k, vld1q_s16(ai + i), vld1q_s16(bi + i)),
                     vbslq_s16(k, vld1q_s16(Pr + i), vld1q_s16(Qr + i)), vbslq_s16(k, vld1q_s16(Pi + i), vld1q_s16(Qi + i)),
                     &cre, &cim);
        hre = vpadalq_s16(hre, cre);
        him = vpadalq_s16(him, cim);
        const int16x8_t sr = vshrq_n_s16(cre, 4), si = vshrq_n_s16(cim, 4);
        int32x4_t e = vmull_s16(vget_low_s16(sr), vget_low_s16(sr));
        e = vmlal_s16(e, vget_high_s16(sr), vget_high_s16(sr));
        e = vmlal_s16(e, vget_low_s16(si), vget_low_s16(si));
        e = vmlal_s16(e, vget_high_s16(si), vget_high_s16(si));
        e2v = vaddq_u32(e2v, vreinterpretq_u32_s32(e));
    }
    const int32_t h_re = coh_hsum_s32_neon(hre), h_im = coh_hsum_s32_neon(him);
    const uint32_t rho2 = coh_rho2(h_re, h_im, coh_hsum_u32_neon(e2v));
    *rho2_out = rho2;
    *f_out = (uint32_t) f;
    *k_out = (uint32_t) k;
    if (rho2 < thres)
        return 0;

    // Slice, one byte per vector
    int16_t gre, gim;
    coh_channel16(h_re, h_im, &gre, &gim);
    const int16x8_t gr = vdupq_n_s16(gre), gi = vdupq_n_s16(gim);
    uint32x4_t qual = vdupq_n_u32(0), pw = vdupq_n_u32(0);
    for (int i = 0; i < COH_HALF; i += 8) {
        int16x8_t xar, xai, xbr, xbi;
        coh_rot_neon(vld1q_s16(ar + i), vld1q_s16(ai + i), vld1q_s16(Pr + i), vld1q_s16(Pi + i), &xar, &xai);
        coh_rot_neon(vld1q_s16(br + i), vld1q_s16(bi + i), vld1q_s16(Qr + i), vld1q_s16(Qi + i), &xbr, &xbi);
        const int16x8_t ya = vaddq_s16(vqrdmulhq_s16(xar, gr), vqrdmulhq_s16(xai, gi));
        const int16x8_t yb = vaddq_s16(vqrdmulhq_s16(xbr, gr), vqrdmulhq_s16(xbi, gi));
        out[(first + i) >> 3] = coh_bits8_neon(vcgtq_s16(ya, yb));
        // |ya - yb| and |ya| + |yb| are below 2^15, so as uint16 they widen-accumulate safely
        const uint16x8_t d = vreinterpretq_u16_s16(vabdq_s16(ya, yb));
        vst1q_u16(rel + first + i, d);
        qual = vpadalq_u16(qual, d);
        pw = vpadalq_u16(pw, vreinterpretq_u16_s16(vaddq_s16(vabsq_s16(ya), vabsq_s16(yb))));
    }
    *q = coh_quality(coh_hsum_u32_neon(qual), coh_hsum_u32_neon(pw));
    return 1;
}

void STARCH_IMPL(coherent_decode, neon) (const int16_t * restrict iq, int pos, unsigned thres,
                                         uint8_t * restrict out, uint32_t * restrict info, uint16_t * restrict rel)
{
    int16x8_t ci[5][2];
    for (int c = 0; c < 5; c++) {
        const int16x8_t cv = vmovl_s8(vld1_s8(upsample_coeffs[c]));
        const int16x8x2_t z = vzipq_s16(cv, cv);        // [c0, c0, c1, c1, ..]
        ci[c][0] = z.val[0];
        ci[c][1] = z.val[1];
    }

    memset(out, 0, 14);
    memset(info, 0, COH_INFO_N * sizeof(*info));
    memset(rel, 0, COH_BITS * sizeof(*rel));

    if (!coh_half_neon(iq, pos, 0, thres, (const int16x8_t (*)[2]) ci, out, rel,
                       &info[COH_INFO_RHO2], &info[COH_INFO_FINE], &info[COH_INFO_WIDE], &info[COH_INFO_Q1]))
        return;
    info[COH_INFO_DECODED] = 1;
    // The second half whatever the DF says (as the magnitude decoder): scoring can
    // correct the DF bits, and every short DF is one bit from a long one
    coh_half_neon(iq, pos, COH_HALF, 0, (const int16x8_t (*)[2]) ci, out, rel,
                  &info[COH_INFO_RHO2B], &info[COH_INFO_FINE2], &info[COH_INFO_WIDE2], &info[COH_INFO_Q2]);
}
