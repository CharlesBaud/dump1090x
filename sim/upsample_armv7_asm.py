# upsample_armv7_asm.py dsp/helpers/demod2400x_upsample_armv7.h
#
# ARMv7 NEON asm for one 8-window step of upsample12 (mirrored taps), list-scheduled for the
# in-order Cortex-A53 (Pi 3) with costs measured on a Pi 3B (sim/a53_timing.py).
#
# Writes the body of the __asm__ statement in upsample8_armv7() (demod2400x.neon.c): one
# string per instruction, each with a comment saying which group, pair and stage it belongs
# to (the scheduler interleaves the groups).
# The maths is upsample_sums4_neon() + log8_u8x8_neon() + interleave5_u8x8_neon() in
# demod2400x.neon.c; bit-exact with them (starch-benchmark -V).
import re, sys

L, C = [], []                                          # instructions, comments
def e(ins, com):
    L.append(ins); C.append(com)

# Tap sums for tap pair k (k = 0..3): uI uQ vI vQ in d(16+4k) .. d(19+4k),
# u = x[k] + x[7-k], v = x[k] - x[7-k], 4 windows per register (int16).
U = lambda k: (16 + 4 * k, 17 + 4 * k, 18 + 4 * k, 19 + 4 * k)

def group(g, pair_out, ph2_power, ph2_half, ph2_narrow=None):
    """4 windows (group g = 'A' windows 0-3, 'B' windows 4-7): all 5 phases as log bytes.
    pair_out[c]: d register for the bytes of phases c (lanes 0-3) and 4-c (lanes 4-7).
    ph2_power: q register for phase 2's power; ph2_half: d register for its 16-bit logs;
    ph2_narrow: (d out, q in) to narrow phase 2 of both groups to bytes (group B only)."""
    e("vldm %[tab], {d0-d4}", "%s: coefficients pc0 mc0 pc1 mc1 pc2" % g)
    # x[k] from a (forward, +4 bytes = next I/Q sample), x[7-k] from b (backward, -4 bytes);
    # each vld2 gives one tap of 4 consecutive windows, I in the first register, Q in the second
    def load(k, xa):
        ui, uq, vi, vq = U(k)
        e("vld2.16 {d%d, d%d}, [%%[b]], %%[m4]" % (vi, vq), "%s: x[%d] I, Q" % (g, 7 - k))
        e("vld2.16 {d%d, d%d}, [%%[a]], %%[four]" % (xa, xa + 1), "%s: x[%d] I, Q" % (g, k))
    def sums(k, xa):
        ui, uq, vi, vq = U(k)
        e("vadd.i16 d%d, d%d, d%d" % (ui, xa, vi), "%s: uI%d = I x[%d] + x[%d]" % (g, k, k, 7 - k))
        e("vadd.i16 d%d, d%d, d%d" % (uq, xa + 1, vq), "%s: uQ%d" % (g, k))
        e("vsub.i16 d%d, d%d, d%d" % (vi, xa, vi), "%s: vI%d = I x[%d] - x[%d]" % (g, k, k, 7 - k))
        e("vsub.i16 d%d, d%d, d%d" % (vq, xa + 1, vq), "%s: vQ%d" % (g, k))
    load(0, 8); load(1, 10); sums(0, 8)
    load(2, 8); sums(1, 10)
    load(3, 10); sums(2, 8); sums(3, 10)

    # Mirrored pairs c = 0 (phases 0 and 4) and c = 1 (phases 1 and 3):
    #   P = pc . u, M = mc . v (I and Q); phase c = P + M, phase 4-c = P - M (both doubled).
    # 4 accumulators in turn, so each vmlal is 4 instructions after the last on its register.
    for c, (pc, mc, t) in enumerate(((0, 1, 0), (2, 3, 1))):
        hi = 4 - c
        for k in range(4):
            ui, uq, vi, vq = U(k); op = "vmull" if k == 0 else "vmlal"
            for acc, src, co, name in ((4, ui, pc, "PI += uI"), (5, uq, pc, "PQ += uQ"),
                                       (6, vi, mc, "MI += vI"), (7, vq, mc, "MQ += vQ")):
                e("%s.s16 q%d, d%d, d%d[%d]" % (op, acc, src, co, k),
                  "%s pair %d: %s%d * %s%d[%d]" % (g, c, name, k, "pc" if co == pc else "mc", c, k))
        T = "q%d" % t                                 # pc/mc of this pair: free now, a temporary
        e("vadd.i32 %s, q4, q6" % T, "%s pair %d: phase %d I = PI + MI" % (g, c, c))
        e("vsub.i32 q6, q4, q6", "%s pair %d: phase %d I = PI - MI" % (g, c, hi))
        e("vadd.i32 q4, q5, q7", "%s pair %d: phase %d Q = PQ + MQ" % (g, c, c))
        e("vsub.i32 q7, q5, q7", "%s pair %d: phase %d Q = PQ - MQ" % (g, c, hi))
        for r, ph, iq in ((T, c, "I"), ("q6", hi, "I"), ("q4", c, "Q"), ("q7", hi, "Q")):
            e("vrshr.s32 %s, %s, #5" % (r, r),
              "%s pair %d: phase %d %s, rounded >> 5 (halves the doubling)" % (g, c, ph, iq))
        # power + 1 = 1 + I^2 + Q^2, as multiply-accumulates onto 1
        e("vmov.i32 q5, #1", "%s pair %d: phase %d power = 1" % (g, c, c))
        e("vmla.i32 q5, %s, %s" % (T, T), "%s pair %d: phase %d power += I^2" % (g, c, c))
        e("vmla.i32 q5, q4, q4", "%s pair %d: phase %d power += Q^2" % (g, c, c))
        e("vmov.i32 %s, #1" % T, "%s pair %d: phase %d power = 1" % (g, c, hi))
        e("vmla.i32 %s, q6, q6" % T, "%s pair %d: phase %d power += I^2" % (g, c, hi))
        e("vmla.i32 %s, q7, q7" % T, "%s pair %d: phase %d power += Q^2" % (g, c, hi))
        # log: the float's exponent and top mantissa bits, bits >> 20 = 8 log2 + 1016
        e("vcvt.f32.u32 q5, q5", "%s pair %d: phase %d power to float (log in its bits)" % (g, c, c))
        e("vcvt.f32.u32 %s, %s" % (T, T), "%s pair %d: phase %d power to float" % (g, c, hi))
        e("vshrn.i32 d8, q5, #16", "%s pair %d: phase %d float bits >> 16" % (g, c, c))
        e("vshrn.i32 d9, %s, #16" % T, "%s pair %d: phase %d float bits >> 16" % (g, c, hi))
        e("vshrn.i16 d%d, q4, #4" % pair_out[c],
          "%s pair %d: bits >> 20 as bytes, phases %d | %d (log - 8)" % (g, c, c, hi))

    # Phase 2 (centre, symmetric taps): pc2 . u only, in q6/q7 so the next loads can overlap
    for k in range(4):
        e("%s.s16 q6, d%d, d4[%d]" % ("vmull" if k == 0 else "vmlal", U(k)[0], k),
          "%s phase 2: I += uI%d * pc2[%d]" % (g, k, k))
    for k in range(4):
        e("%s.s16 q7, d%d, d4[%d]" % ("vmull" if k == 0 else "vmlal", U(k)[1], k),
          "%s phase 2: Q += uQ%d * pc2[%d]" % (g, k, k))
    e("vrshr.s32 q6, q6, #5", "%s phase 2: I rounded >> 5" % g)
    e("vrshr.s32 q7, q7, #5", "%s phase 2: Q rounded >> 5" % g)
    p = "q%d" % ph2_power
    e("vmov.i32 %s, #1" % p, "%s phase 2: power = 1" % g)
    e("vmla.i32 %s, q6, q6" % p, "%s phase 2: power += I^2" % g)
    e("vmla.i32 %s, q7, q7" % p, "%s phase 2: power += Q^2" % g)
    e("vcvt.f32.u32 %s, %s" % (p, p), "%s phase 2: power to float" % g)
    e("vshrn.i32 d%d, %s, #16" % (ph2_half, p), "%s phase 2: float bits >> 16 (kept as 16 bits)" % g)
    if ph2_narrow:
        e("vshrn.i16 d%d, q%d, #4" % ph2_narrow,
          "A and B phase 2: bits >> 20 as bytes, B | A (log - 8)")

e("pld [%[a], #256]", "prefetch the input 8 steps ahead")
# Group A: phases 0|4 to d6, 1|3 to d7, phase 2 (16-bit) waits in d5
group("A", (6, 7), 0, 5)
e("add %[b], %[b], #32", "B: x[7] of window 4 (b is at x[3] of window 0)")
# Group B: phases 0|4 to d0, 1|3 to d2, phase 2 (16-bit) to d4; q2 = d4:d5 narrows both groups
group("B", (0, 2), 4, 4, (1, 2))

# Interleave: out[5 w + phase] for windows w = 0..7 (40 bytes) by table lookup.
# Table d0-d3 (bytes 0-31) = B 0|4, B 2|A 2, B 1|3, A 0|4; A 1|3 (d7) by vtbx with index - 32
# (vtbl gives 0 for an index >= 32; vtbx leaves the byte alone for an index >= 8).
e("vld1.8 {d16-d19}, [%[idx]]!", "interleave: table indices, output bytes 0-31")
e("vld1.8 {d20}, [%[idx]]", "interleave: table indices, output bytes 32-39")
e("vmov d3, d6", "table byte 24-31: A phases 0|4")
e("vmov.i8 d21, #8", "constant 8: the log bytes are log - 8")
e("vmov.i8 d22, #32", "constant 32: vtbx index = vtbl index - 32")
for r, what in ((0, "B 0|4"), (1, "B 2|A 2"), (2, "B 1|3"), (3, "A 0|4"), (7, "A 1|3")):
    e("vadd.i8 d%d, d%d, d21" % (r, r), "log bytes %s + 8" % what)
for k in range(5):
    e("vtbl.8 d%d, {d0-d3}, d%d" % (24 + k, 16 + k), "out[%d..%d] from the table" % (8 * k, 8 * k + 7))
for k in range(3):
    e("vsub.i8 d%d, d%d, d22" % (16 + k, 16 + k), "out[%d..%d]: index - 32" % (8 * k, 8 * k + 7))
for k in range(3):
    e("vtbx.8 d%d, {d7}, d%d" % (24 + k, 16 + k), "out[%d..%d]: A phases 1|3" % (8 * k, 8 * k + 7))
e("vst1.8 {d24-d27}, [%[o]]!", "store out[0..31]")
e("vst1.8 {d28}, [%[o]]", "store out[32..39]")

# ---- dependencies between instructions (registers d0-d31 and named operands) ----
def dregs(tok):
    out = []
    for m in re.finditer(r'\b([dq])(\d+)\b', tok):
        n = int(m.group(2)); out += [n] if m.group(1) == 'd' else [2 * n, 2 * n + 1]
    return out
def dlist(lst):                                        # "d16-d19" or "d18, d19"
    m = re.match(r'\s*d(\d+)-d(\d+)', lst)
    if m: return list(range(int(m.group(1)), int(m.group(2)) + 1))
    return [int(x) for x in re.findall(r'd(\d+)', lst)]
def parse(ins):
    """(base op, registers written, registers read, kind)"""
    op, rest = ins.split(None, 1)
    base = op.split('.')[0]
    named = ['r:' + n for n in re.findall(r'%\[(\w+)\]', rest)]
    if base == 'pld': return base, set(), {named[0]}, 'int'
    if base == 'add': return base, {named[0]}, {named[1]}, 'int'
    if base in ('vldm', 'vld1', 'vld2', 'vst1'):
        regs = set(dlist(rest[rest.index('{') + 1:rest.index('}')]))
        after = rest[rest.index(']'):]
        wb = {named[0]} if (', %[' in after or after.rstrip().endswith('!')) else set()
        if base == 'vst1': return base, wb, regs | set(named), 'st'
        return base, regs | wb, set(named), 'ld'
    ops = [x.strip() for x in rest.split(',')]
    dst = set(dregs(ops[0]))
    if base in ('vtbl', 'vtbx'):
        src = set(dlist(rest[rest.index('{') + 1:rest.index('}')])) | set(dregs(rest[rest.index('}'):]))
        return base, dst, src | (dst if base == 'vtbx' else set()), 'alu'
    src = set()
    for x in ops[1:]: src.update(dregs(x))
    if base in ('vmlal', 'vmla'): src |= dst           # accumulator
    return base, dst, src, 'alu'

P = [parse(x) for x in L]
n = len(L)
preds = [set() for _ in range(n)]                      # RAW, WAR, WAW; stores in order
last_w, readers = {}, {}
for i, (b, w, r, kind) in enumerate(P):
    for x in r:
        if x in last_w: preds[i].add(last_w[x])
    for x in w:
        if x in last_w: preds[i].add(last_w[x])
        preds[i].update(readers.get(x, ()))
    for x in r: readers.setdefault(x, []).append(i)
    for x in w: last_w[x] = i; readers[x] = []
    if kind == 'st': preds[i].update(j for j in range(i) if P[j][3] == 'st')

# ---- Cortex-A53 costs, measured on a Pi 3B (sim/a53_timing.py) ----
# cycles from issue to a use of the result
LAT = {'vmull': 3, 'vmlal': 3, 'vmla': 3, 'vadd': 2, 'vsub': 2, 'vrshr': 3, 'vcvt': 4,
       'vshrn': 1, 'vmov': 2, 'vtbl': 3, 'vtbx': 3, 'vld1': 2, 'vld2': 2, 'vldm': 2,
       'vst1': 1, 'add': 2, 'pld': 1}
def nregs(ins): return len(dlist(ins[ins.index('{') + 1:ins.index('}')]))
def issue(i):                                          # cycles the instruction takes to issue
    b = P[i][0]
    if b in ('add', 'pld'): return 0                   # integer side: pairs with NEON
    if b in ('vld1', 'vldm', 'vst1'): return nregs(L[i])   # 1 cycle per register
    if b == 'vld2': return 2
    if b == 'vtbl': return (nregs(L[i]) + 1) // 2      # 1-2 registers 1, 4 registers 2
    if b == 'vtbx': return 2 if nregs(L[i]) == 1 else 3   # 1 register 2, 4 registers 3
    return 1
# a multiply-accumulate straight after one on the same accumulator gets its total in 1 cycle
def acc_chain(j, i):
    return P[j][0] in ('vmlal', 'vmull', 'vmla') and P[i][0] in ('vmlal', 'vmla') and \
        P[i][1] and P[i][1] <= P[j][1]
# two independent D-register instructions of these kinds issue in one cycle, if both are
# 4-byte aligned (Thumb-2: hence the .balign at the start); never with a Q-register one
DPAIR = ('vadd', 'vsub', 'vshrn', 'vmov')
def dsimple(i): return P[i][0] in DPAIR and L[i].split(None, 1)[1].lstrip().startswith('d')

def ready_at(i, done, prev):
    ready = 0
    for p in preds[i]:
        if not (P[p][1] & P[i][2]):                    # WAR/WAW: order only
            ready = max(ready, done[p] + 1); continue
        lat = 1 if (acc_chain(p, i) and p == prev) else LAT[P[p][0]]
        ready = max(ready, done[p] + lat)
    return ready

def schedule(in_order):
    """Greedy list scheduling: each cycle, the first instruction (within the next 40) whose
    inputs are ready; in_order = the written order, for comparison. Returns order, cycles."""
    done, out, left = {}, [], list(range(n))
    t, prev, slot = 0, None, None
    while left:
        cand = left[:1] if in_order else left[:40]
        if slot is not None:                           # second of a D-register pair, same cycle
            pair = next((c for c in cand if all(p in done for p in preds[c]) and prev not in preds[c]
                         and dsimple(c) and ready_at(c, done, prev) <= slot), None)
            s0, slot = slot, None
            if pair is not None:
                done[pair] = s0; out.append(pair); left.remove(pair); prev = pair
                continue
        best = None
        for c in cand:
            if any(p not in done for p in preds[c]): continue
            r = ready_at(c, done, prev)
            if r <= t: best = (c, t); break
            if best is None or r < best[1]: best = (c, r)
        if best is None: t += 1; continue
        i, t = best
        done[i] = t; out.append(i); left.remove(i); prev = i
        if dsimple(i): slot = t
        t += issue(i)
    return out, t

o0, t0 = schedule(True)
o1, t1 = schedule(False)
print("cycles per step (model): as written %d, scheduled %d; %d instructions" % (t0, t1, n),
      file=sys.stderr)

HEAD = """\
        // Generated by sim/upsample_armv7_asm.py, do not edit. One 8-window step of
        // upsample12 (mirrored taps), scheduled for the Cortex-A53.
        // A = windows 0-3, B = windows 4-7 (interleaved by the scheduler).
        // d0-d4    coefficients pc0 mc0 pc1 mc1 pc2 (loaded per group; pc0-mc1 reused as
        //          temporaries once their pair is done)
        // d16-d31  tap sums uI uQ vI vQ of tap pair k in d(16+4k)..d(19+4k)
        // q4-q7    pair accumulators PI PQ MI MQ; phase 2 in q6 q7
        // d5-d7    group A results until the interleave
        // d16-d28  interleave indices and output (once the tap sums are done)
"""
w = max(len(L[i]) for i in o1) + 6
with open(sys.argv[1], 'w') as f:
    f.write(HEAD)
    f.write('        %-*s // %s\n' % (w, '".balign 4\\n\\t"', "4-byte aligned, so NEON pairs can dual issue"))
    for i in o1:
        f.write('        %-*s // %s\n' % (w, '"%s\\n\\t"' % L[i], C[i]))
