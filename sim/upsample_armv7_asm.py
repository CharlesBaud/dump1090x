# upsample_armv7_asm.py dsp/helpers/demod2400x_upsample_armv7.h [trace.txt]
#
# ARMv7 NEON asm for 3 steps of upsample12 (mirrored taps, 8 windows a step, 24 in all),
# list-scheduled for the in-order Cortex-A53 (Pi 3) with the costs in a53_model.py (measured
# on a Pi 3B). Unrolled 3 times, so the C loop around it runs twice per block, not 6 times
# (on a Pi 3B: 1 step a call 4.35 ms, 2 steps 4.26, 3 steps 4.24, 6 steps 4.19).
#
# Writes the body of the __asm__ statement in upsample24_armv7() (demod2400x.neon.c): one
# string per instruction, each with a comment saying which step (s0-s2), group, pair and
# stage it belongs to (the scheduler interleaves them). With trace.txt, also a cycle-by-cycle
# table of the model's schedule: issue cycle, dual-issued pairs, idle cycles and their cause.
# The maths is upsample_sums4_neon() + log8_u8x8_neon() + interleave5_u8x8_neon() in
# demod2400x.neon.c; bit-exact with them (starch-benchmark -V).
import os, re, sys
from collections import Counter
sys.dont_write_bytecode = True                          # no __pycache__ in the tree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a53_model as M

NSTEP = 3                                              # steps of 8 windows per asm block
L, C, ALN = [], [], []                                 # instructions, comments, 8-byte aligned
STEP = 0
def e(ins, com, aligned=True):
    L.append(ins); C.append("s%d %s" % (STEP, com)); ALN.append(aligned)

# Tap sums for tap pair k (k = 0..3): uI uQ vI vQ in d(16+4k) .. d(19+4k),
# u = x[k] + x[7-k], v = x[k] - x[7-k], 4 windows per register (int16).
U = lambda k: (16 + 4 * k, 17 + 4 * k, 18 + 4 * k, 19 + 4 * k)

def group(g, pair_out, ph2_power, ph2_half, ph2_narrow=None):
    """4 windows (group g = 'A' windows 0-3, 'B' windows 4-7): all 5 phases as log bytes.
    pair_out[c]: d register for the bytes of phases c (lanes 0-3) and 4-c (lanes 4-7).
    ph2_power: q register for phase 2's power; ph2_half: d register for its 16-bit logs;
    ph2_narrow: (d out, q in) to narrow phase 2 of both groups to bytes (group B only)."""
    e("vldm %[tab], {d0-d4}", "%s: coefficients pc0 mc0 pc1 mc1 pc2" % g)
    # Samples 0-11 of the group (8-byte aligned): d8 I0-3, d9 I4-7, d10 Q0-3, d11 Q4-7,
    # d12 I8-11, d13 Q8-11. Tap x[k] of the 4 windows = samples k..k+3: d8/d10 (k = 0),
    # d9/d11 (k = 4), else vext of two of them. Tap pair k: u = x[k] + x[7-k], v = x[k] - x[7-k]
    P = "%[p" + g.lower() + "]"
    e("vld2.16 {d8-d11}, [%s]!" % P, "%s: samples 0-7, I in d8 d9, Q in d10 d11" % g)
    e("vld2.16 {d12, d13}, [%s]" % P, "%s: samples 8-11, I d12, Q d13" % g)
    def ext(d, lo, hi, n, k, iq):
        e("vext.16 d%d, d%d, d%d, #%d" % (d, lo, hi, n), "%s: x[%d] %s (samples %d-%d)" % (g, k, iq, k, k + 3))
    def sums(k, xi, xq, yi, yq):
        ui, uq, vi, vq = U(k)
        e("vadd.i16 d%d, d%d, d%d" % (ui, xi, yi), "%s: uI%d = I x[%d] + x[%d]" % (g, k, k, 7 - k))
        e("vadd.i16 d%d, d%d, d%d" % (uq, xq, yq), "%s: uQ%d" % (g, k))
        e("vsub.i16 d%d, d%d, d%d" % (vi, xi, yi), "%s: vI%d = I x[%d] - x[%d]" % (g, k, k, 7 - k))
        e("vsub.i16 d%d, d%d, d%d" % (vq, xq, yq), "%s: vQ%d" % (g, k))
    # x[7] x[6] x[5] straight into the v registers of their pair; x[1] x[3] in d14 d15, x[2] in d12 d13
    ext(18, 9, 12, 3, 7, "I"); ext(19, 11, 13, 3, 7, "Q")
    sums(0, 8, 10, 18, 19)
    ext(22, 9, 12, 2, 6, "I"); ext(23, 11, 13, 2, 6, "Q")
    ext(14, 8, 9, 1, 1, "I"); ext(15, 10, 11, 1, 1, "Q")
    sums(1, 14, 15, 22, 23)
    ext(26, 9, 12, 1, 5, "I"); ext(27, 11, 13, 1, 5, "Q")
    ext(12, 8, 9, 2, 2, "I"); ext(13, 10, 11, 2, 2, "Q")
    sums(2, 12, 13, 26, 27)
    ext(14, 8, 9, 3, 3, "I"); ext(15, 10, 11, 3, 3, "Q")
    sums(3, 14, 15, 9, 11)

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
        # rounded >> 5 (halves the doubling), narrowed to 16 bits: exact, |I|, |Q| <= 31232
        # (UPSAMPLE_MAX_COMPONENT); vrshrn dual issues, vrshr.s32 on a q register doesn't
        for d, r, ph, iq in ((10, T, c, "I"), (11, "q4", c, "Q"), (8, "q6", hi, "I"), (9, "q7", hi, "Q")):
            e("vrshrn.i32 d%d, %s, #5" % (d, r),
              "%s pair %d: phase %d %s, rounded >> 5 to 16 bits" % (g, c, ph, iq))
        # power + 1 = 1 + I^2 + Q^2, as multiply-accumulates onto 1
        e("vmov.i32 q6, #1", "%s pair %d: phase %d power = 1" % (g, c, c))
        e("vmlal.s16 q6, d10, d10", "%s pair %d: phase %d power += I^2" % (g, c, c))
        e("vmlal.s16 q6, d11, d11", "%s pair %d: phase %d power += Q^2" % (g, c, c))
        e("vmov.i32 q7, #1", "%s pair %d: phase %d power = 1" % (g, c, hi))
        e("vmlal.s16 q7, d8, d8", "%s pair %d: phase %d power += I^2" % (g, c, hi))
        e("vmlal.s16 q7, d9, d9", "%s pair %d: phase %d power += Q^2" % (g, c, hi))
        # log: the float's exponent and top mantissa bits, bits >> 20 = 8 log2 + 1016
        e("vcvt.f32.u32 q6, q6", "%s pair %d: phase %d power to float (log in its bits)" % (g, c, c))
        e("vcvt.f32.u32 q7, q7", "%s pair %d: phase %d power to float" % (g, c, hi))
        e("vshrn.i32 d8, q6, #16", "%s pair %d: phase %d float bits >> 16" % (g, c, c))
        e("vshrn.i32 d9, q7, #16", "%s pair %d: phase %d float bits >> 16" % (g, c, hi))
        e("vshrn.i16 d%d, q4, #4" % pair_out[c],
          "%s pair %d: bits >> 20 as bytes, phases %d | %d (log - 8)" % (g, c, c, hi))

    # Phase 2 (centre, symmetric taps): pc2 . u only, in q6/q7 so the next loads can overlap
    for k in range(4):
        e("%s.s16 q6, d%d, d4[%d]" % ("vmull" if k == 0 else "vmlal", U(k)[0], k),
          "%s phase 2: I += uI%d * pc2[%d]" % (g, k, k))
    for k in range(4):
        e("%s.s16 q7, d%d, d4[%d]" % ("vmull" if k == 0 else "vmlal", U(k)[1], k),
          "%s phase 2: Q += uQ%d * pc2[%d]" % (g, k, k))
    p = "q%d" % ph2_power
    e("vrshrn.i32 d%d, q6, #5" % (2 * ph2_power), "%s phase 2: I rounded >> 5 to 16 bits" % g)
    e("vrshrn.i32 d%d, q7, #5" % (2 * ph2_power + 1), "%s phase 2: Q rounded >> 5 to 16 bits" % g)
    e("vmov.i32 q6, #1", "%s phase 2: power = 1" % g)
    e("vmlal.s16 q6, d%d, d%d" % (2 * ph2_power, 2 * ph2_power), "%s phase 2: power += I^2" % g)
    e("vmlal.s16 q6, d%d, d%d" % (2 * ph2_power + 1, 2 * ph2_power + 1), "%s phase 2: power += Q^2" % g)
    p = "q6"
    e("vcvt.f32.u32 %s, %s" % (p, p), "%s phase 2: power to float" % g)
    e("vshrn.i32 d%d, %s, #16" % (ph2_half, p), "%s phase 2: float bits >> 16 (kept as 16 bits)" % g)
    if ph2_narrow:
        e("vshrn.i16 d%d, q%d, #4" % ph2_narrow,
          "A and B phase 2: bits >> 20 as bytes, B | A (log - 8)")

# pa, pb and o step forward by themselves: after a step pa and pb are 32 bytes (8 windows)
# on, o 40 bytes; idx and idx2 stay put
for STEP in range(NSTEP):
    e("pld [%[pa], #256]", "prefetch the input 8 steps ahead")
    # Group A: phases 0|4 to d6, 1|3 to d7, phase 2 (16-bit) waits in d5
    group("A", (6, 7), 0, 5)
    # Group B: phases 0|4 to d0, 1|3 to d2, phase 2 (16-bit) to d4; q2 = d4:d5 narrows both groups
    group("B", (0, 2), 4, 4, (1, 2))

    # Interleave: out[5 w + phase] for windows w = 0..7 (40 bytes) by table lookup.
    # Table d0-d3 (bytes 0-31) = B 0|4, B 2|A 2, B 1|3, A 0|4; A 1|3 (d7) by vtbx with index - 32
    # (vtbl gives 0 for an index >= 32; vtbx leaves the byte alone for an index >= 8).
    e("vld1.8 {d16-d19}, [%[idx]]", "interleave: table indices, output bytes 0-31")
    e("vld1.8 {d20}, [%[idx2]]", "interleave: table indices, output bytes 32-39")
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
    e("vst1.8 {d28}, [%[o]]!", "store out[32..39]")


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

# ---- Cortex-A53 costs: a53_model.py ----
def issue(i): return M.issue(P[i][0], L[i], ALN[i])
# a multiply-accumulate straight after one on the same accumulator (accumulator forwarding)
def acc_chain(j, i):
    return P[j][0] in M.ACC_OPS and P[i][0] in ('vmlal', 'vmla') and P[i][1] and P[i][1] <= P[j][1]
# a D-register instruction that can dual issue (4-byte aligned: hence the .balign at the start)
def dsimple(i): return P[i][0] in M.DPAIR and L[i].split(None, 1)[1].lstrip().startswith('d')

def ready_at(i, done, prev):
    ready = 0
    for p in preds[i]:
        if not (P[p][1] & P[i][2]):                    # WAR/WAW: order only
            ready = max(ready, done[p] + 1); continue
        if P[p][0].startswith('vld') and all(isinstance(x, str) for x in P[p][1] & P[i][2]):
            lat = M.WB_LAT                             # only the post-incremented address
        elif acc_chain(p, i) and p == prev:
            lat = M.ACC_FORWARD
        else:
            lat = M.LAT[P[p][0]]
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
print("cycles per step (model): as written %d, scheduled %d; %d instructions for %d steps"
      % (t0 / NSTEP, t1 / NSTEP, n, NSTEP), file=sys.stderr)

HEAD = """\
        // Generated by sim/upsample_armv7_asm.py, do not edit. 3 steps of upsample12 (8 windows
        // each, mirrored taps), scheduled for the Cortex-A53; s0-s2 = step, A = windows 0-3 of
        // the step, B = windows 4-7. Costs and their measurements: sim/a53_model.py.
        // pa, pb   samples of A and B (8-byte aligned: misaligned loads cost twice as much)
        // d0-d4    coefficients pc0 mc0 pc1 mc1 pc2 (loaded per group; pc0-mc1 reused as
        //          temporaries once their pair is done)
        // d8-d15   samples and shifted taps, then pair accumulators PI PQ MI MQ (q4-q7)
        // d16-d31  tap sums uI uQ vI vQ of tap pair k in d(16+4k)..d(19+4k)
        // d5-d7    group A results until the interleave
        // d16-d28  interleave indices and output (once the tap sums are done)
"""
w = max(len(L[i]) for i in o1) + 6
with open(sys.argv[1], 'w') as f:
    f.write(HEAD)
    f.write('        %-*s // %s\n' % (w, '".balign 4\\n\\t"', "4-byte aligned, so NEON pairs can dual issue"))
    for i in o1:
        f.write('        %-*s // %s\n' % (w, '"%s\\n\\t"' % L[i], C[i]))
# ---- cycle-by-cycle table of the schedule (the model's view) ----
def trace(order, path, title):
    done = {}; t = 0; prev = None; slot = None; rows = []
    for i in order:
        r = ready_at(i, done, prev)
        if slot is not None and dsimple(i) and r <= slot and prev not in preds[i]:
            done[i] = slot; rows[-1][2] = i; slot = None; prev = i; continue
        slot = None
        wait = max(0, r - t)
        why = ''
        if wait:   # the input that arrives last
            p = max((p for p in preds[i]), key=lambda p: done[p] + (M.LAT[P[p][0]] if P[p][1] & P[i][2] else 1))
            why = 'waits for #%d %s' % (p, L[p].split()[0])
        t = max(t, r); done[i] = t; prev = i
        rows.append([t, i, None, wait, why, issue(i)])
        if dsimple(i): slot = t
        t += issue(i)
    pos = {i: k for k, i in enumerate(order)}
    w = 38
    with open(path, 'w') as f:
        f.write('%s\n' % title)
        f.write('Cortex-A53 model (sim/a53_timing.py costs): one row per issue cycle.\n')
        f.write('cyc  = cycle the instruction issues; busy = cycles it holds the NEON issue slot\n')
        f.write('pair = a second D-register instruction issued in the same cycle\n')
        f.write('idle = cycles lost waiting for an input (latency not hidden)\n')
        f.write('#n   = instruction number in the generated order\n\n')
        f.write('%4s %4s  %-*s %4s  %-*s %4s  %s\n' % ('cyc', '#', w, 'instruction', 'busy', w, 'pair', 'idle', 'comment / wait'))
        f.write('-' * 150 + '\n')
        for t_, i, j, wait, why, iss in rows:
            if wait: f.write('%4s %4s  %-*s\n' % ('', '', w, '  .. idle %d cycle%s (%s)' % (wait, 's' if wait > 1 else '', why)))
            pj = L[j] if j is not None else ''
            f.write('%4d %4d  %-*s %4s  %-*s %4s  %s\n' % (t_, pos[i], w, L[i], iss, w, pj, '',
                    C[i] + ('  ||  ' + C[j] if j is not None else '')))
        idle = sum(r[3] for r in rows); pairs = sum(1 for r in rows if r[2] is not None)
        f.write('-' * 150 + '\n')
        f.write('total %d cycles, %d instructions, %d pairs, %d idle cycles\n' % (t, len(order), pairs, idle))
        cyc = Counter(); cnt = Counter()
        for r in rows:
            b = P[r[1]][0]; cnt[b] += 1; cyc[b] += r[5]
            if r[2] is not None: cnt[P[r[2]][0]] += 1
        f.write('\nissue cycles by instruction (a paired one adds none):\n')
        for b, c in cyc.most_common(): f.write('  %-7s %3d instr %5.1f cycles\n' % (b, cnt[b], c))
if len(sys.argv) > 2:
    trace(o1, sys.argv[2], 'upsample24_armv7: %d steps of upsample12, as scheduled' % NSTEP)
