# SPDX-License-Identifier: GPL-2.0-or-later
# Least-squares fractional-delay upsampler phases, every phase summing to exactly 'gain'.
# The upsampler makes 5 outputs (phases) per 2.4 MHz input sample from the same 8 inputs;
# phase p estimates the signal 3.1 + 0.2p samples into the window (1/5 sample apart,
# symmetric about the centre 3.5, so phase 4-p is phase p reversed). Each phase is fitted
# to an ideal delay over 0..fmax MHz; the comments in dsp/helpers/demod2400x_taps.c, which
# does the same fit in C, explain each step.
# Usage: ls_coeffs.py fmax_mhz gain [shape]   (exits with an error if any |tap| > 127)
# shape g: target gain g^(f^2), f in MHz, i.e. g at 1 MHz (1.0 = flat, the built-in taps;
# dump1090 --upsample-shape g makes the same taps at run time, dsp/helpers/demod2400x_taps.c).
import sys, numpy as np
fmax, G = float(sys.argv[1]), int(sys.argv[2])
shape = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
k = np.arange(8)
f = np.linspace(0, fmax, 400)
w = 2 * np.pi * f / 2.4
mag = shape ** (f ** 2)
rows = []
for p in range(5):
    t = 3.1 + 0.2 * p                                    # delay in input samples
    A = np.exp(-1j * np.outer(w, k)); d = mag * np.exp(-1j * w * t)   # response of the taps; target
    A2 = np.vstack([A.real, A.imag, 1000 * np.ones((1, 8))])   # real and imaginary rows; heavy row: DC gain 1 for every phase
    b2 = np.concatenate([d.real, d.imag, [1000]])
    h = np.linalg.lstsq(A2, b2, rcond=None)[0] * G
    lo, hi = -2.0, 2.0                                   # one offset for all taps so the rounded taps sum to G (equal DC gain per phase)
    for _ in range(60):
        m = 0.5 * (lo + hi); q = np.round(h + m).astype(int)
        if q.sum() == G: break
        if q.sum() > G: hi = m
        else: lo = m
    if q.sum() != G:
        sys.exit(f"phase {p}: cannot round to sum {G}")
    if np.abs(q).max() > 127:
        sys.exit(f"phase {p}: tap {np.abs(q).max()} exceeds 127 at gain {G}")
    rows.append(q)
def resp(h, f): return np.sum(h * np.exp(-1j * 2 * np.pi * f / 2.4 * k))
def gd(h, f, df=0.01):
    a = np.angle(resp(h, f + df)) - np.angle(resp(h, f - df)); a = (a + np.pi) % (2 * np.pi) - np.pi
    return -a / (2 * np.pi * 2 * df / 2.4)
err = max(abs(gd(r, f) - (3.1 + 0.2 * p)) for p, r in enumerate(rows) for f in (0.0001, 0.4, 0.8))
ng = sum((r.astype(float) ** 2).sum() for r in rows) / 5 / G ** 2
print(f"// LS fmax={fmax} gain={G} shape={shape}: max group delay error {err:.3f} samples (0..0.8 MHz), noise gain {ng:.3f}", file=sys.stderr)
print(f"#define UPSAMPLE_ABS_SUM {max(int(abs(r).sum()) for r in rows)}    // largest sum of |taps| over the phases")
for p, r in enumerate(rows):
    print("    {" + ",".join("%4d" % v for v in r) + f" }}, // phase={p} sum={r.sum()}")
