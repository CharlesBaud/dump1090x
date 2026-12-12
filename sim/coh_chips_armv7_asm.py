# coh_chips_armv7_asm.py aligned|shifted out.h [trace.txt]
#
# ARMv7 NEON asm for the 4-chip loop of coh_chips32_neon() (demod2400x.neon.c): one tap set's
# 20 chips j, j+5, .., j+95 (5 times 4 chips, the loop always runs 5 times), list-scheduled for
# the in-order Cortex-A53 (Pi 3) with the costs in a53_model.py (measured on a Pi 3B).
#
# The 4 windows of a step are 12 int16 (3 D registers) apart, and p advances 96 bytes a step,
# so its alignment is the same for all 5 steps. Two versions:
#   aligned  p 8-byte aligned: each window starts on a D register; 13 D registers loaded from
#            p hold all 4 (window w = d(3w) .. d(3w+3)), 4 multiply-accumulates a window
#   shifted  p 4 bytes off: 14 D registers loaded aligned from p - 2 int16 (a misaligned load
#            costs twice as much), and each window is multiplied from the 5 registers it
#            overlaps (d(3w) .. d(3w+4)) by the taps moved 2 lanes on, [0 0 C0 C1] [C2 .. C5]
#            .. [C14 C15 0 0] (C = the 16 interleaved taps). A sample moves 2 lanes, so I stays
#            in lanes 0 and 2 and Q in 1 and 3, and the fold adds the same products. Reads 2
#            int16 before p (t / 5 >= 19 there) and 2 after the last window (the first tail
#            chip reads them anyway)
# Each window: its multiply-accumulates in a row on its own accumulator (accumulator
# forwarding), folded to [I, Q] (64-bit halves added), stored, and |I|, |Q| into the running
# maximum. Bit-exact with the C loop (integer adds in another order: starch-benchmark -V).
#
# Writes the body of the __asm__ statement in coh_chips20_armv7() (demod2400x.neon.c): one string
# per instruction, with a comment saying which step (s0-s4) and window it belongs to. With
# trace.txt, also a cycle-by-cycle table of the model's schedule (see a53_model.Block.trace).
import os, sys
sys.dont_write_bytecode = True                          # no __pycache__ in the tree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a53_model as M

NSTEP = 5
mode = sys.argv[1]
assert mode in ('aligned', 'shifted')
shifted = mode == 'shifted'

L, C, ALN = [], [], []
STEP = 0
def e(ins, com, aligned=True):
    L.append(ins); C.append(("s%d " % STEP if STEP is not None else "") + com); ALN.append(aligned)

WIN = "abde"                                            # the C code's names for the 4 windows

NT = 5 if shifted else 4                                # tap registers d14 ..
STEP = None
if not shifted:
    e("vld1.16 {d14-d17}, [%[c]]", "taps c[0] (d14 d15), c[1] (d16 d17), interleaved [c0, c0, c1, c1, ..]")
else:
    e("vld1.16 {d20-d23}, [%[c]]", "taps C0-C15 (c[0], c[1]), to move 2 lanes on")
    e("vmov.i16 d24, #0", "zero")
    e("vext.16 d14, d24, d20, #2", "taps [0 0 C0 C1]")
    for r in range(3):
        e("vext.16 d%d, d%d, d%d, #2" % (15 + r, 20 + r, 21 + r), "taps [C%d .. C%d]" % (4 * r + 2, 4 * r + 5))
    e("vext.16 d18, d23, d24, #2", "taps [C14 C15 0 0]")
e("vld1.32 {d19}, [%[mx]]", "running maximum of |I|, |Q|")
for STEP in range(NSTEP):
    # samples: window w (12 int16 = 3 D registers after window w-1) from d(3w)
    if not shifted:
        e("vld1.16 {d0-d3}, [%[p]]!", "samples 0-15 (window a)")
        e("vld1.16 {d4-d7}, [%[p]]!", "samples 16-31")
        e("vld1.16 {d8-d11}, [%[p]]!", "samples 32-47")
        e("vld1.16 {d12}, [%[p]]", "samples 48-51 (p is now at the next step)")
    else:
        e("vld1.16 {d0-d3}, [%[p]]!", "samples -2..13 (from p - 2, window a)")
        e("vld1.16 {d4-d7}, [%[p]]!", "samples 14-29")
        e("vld1.16 {d8-d11}, [%[p]]!", "samples 30-45")
        e("vld1.16 {d12, d13}, [%[p]]", "samples 46-53 (p is now at the next step)")
    off = -2 if shifted else 0
    for w in range(4):
        acc = 10 + w                                    # q10 .. q13
        for t in range(NT):
            e("%s.s16 q%d, d%d, d%d" % ("vmull" if t == 0 else "vmlal", acc, 3 * w + t, 14 + t),
              "%s: s%s %s= samples %d..%d * taps d%d" % (WIN[w], WIN[w], "" if t == 0 else "+", 12 * w + 4 * t + off,
                                                       12 * w + 4 * t + off + 3, 14 + t))
    for w in range(4):
        acc = 10 + w
        e("vadd.i32 d%d, d%d, d%d" % (28 + w, 2 * acc, 2 * acc + 1), "%s: v%s = [I, Q] (halves added)" % (WIN[w], WIN[w]))
    # c32 + 2k (a), + 10 (b), + 20 (d), + 30 (e) int32: o for a and d, o2 = o + 40 bytes for b and e,
    # each stepping 80 bytes a store (160 a step = the 20 chips of the next step)
    e("vst1.32 {d28}, [%[o]], %[s80]", "a: store chip k")
    e("vst1.32 {d29}, [%[o2]], %[s80]", "b: store chip k + 5")
    e("vst1.32 {d30}, [%[o]], %[s80]", "d: store chip k + 10")
    e("vst1.32 {d31}, [%[o2]], %[s80]", "e: store chip k + 15")
    e("vabs.s32 q14, q14", "a, b: |I|, |Q|")
    e("vabs.s32 q15, q15", "d, e: |I|, |Q|")
    e("vmax.u32 q14, q14, q15", "max of the 4 chips")
    e("vmax.u32 d28, d28, d29", "max of the 4 chips")
    e("vmax.u32 d19, d19, d28", "running maximum")
STEP = None
e("vst1.32 {d19}, [%[mx]]", "running maximum")

B = M.Block(L, C, ALN)
o0, t0 = B.schedule(True)
o1, t1 = B.schedule(False)
print("%s: cycles per 4 chips (model): as written %.1f, scheduled %.1f; %d instructions"
      % (mode, t0 / NSTEP, t1 / NSTEP, B.n), file=sys.stderr)

HEAD = """\
        // Generated by sim/coh_chips_armv7_asm.py %s, do not edit. 5 steps of 4 chips of
        // coh_chips32_neon (one tap set), scheduled for the Cortex-A53; s0-s4 = step, a b d e =
        // the 4 windows (chips k, k+5, k+10, k+15). Costs: sim/a53_model.py.
        // p        samples (%s)
        // d0-d13   samples; window w (a b d e) = d(3w) .. d(3w+%d)
        // d14-d%d  taps%s
        // q10-q13  accumulators of a b d e; q14 q15 [I, Q] of a b, d e; d19 running max
""" % (mode, "8-byte aligned" if not shifted else "p - 2: 8-byte aligned", NT - 1, 13 + NT,
       " c[0], c[1]" if not shifted else " moved 2 lanes on, [0 0 C0 C1] .. [C14 C15 0 0]; d20-d24 to build them")
B.write(sys.argv[2], HEAD, o1)
if len(sys.argv) > 3:
    B.trace(o1, sys.argv[3], 'coh_chips20_armv7 (%s): 5 steps of 4 chips, as scheduled' % mode)
