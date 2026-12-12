# a53_model.py: Cortex-A53 (Pi 3) AArch32 NEON timing model and list scheduler, used by the
# asm generators upsample_armv7_asm.py and coh_chips_armv7_asm.py.
# Every figure is measured on a Pi 3B (1.2 GHz) with a53_timing.py / a53_timing.sh; the test
# name is given next to it. Update a figure here when a test refines it, and note what changed
# at the end of this file. Figures are cycles.
#
# LAT[op]    cycles from issue to when a dependent instruction can issue
# issue()    cycles the instruction holds the NEON issue slot
# DPAIR      D-register instructions that dual issue with each other (both 4-byte aligned)
# Block      a straight run of instructions: dependencies, list schedule, cycle-by-cycle trace

LAT = {
    'vmull': 3, 'vmlal': 3, 'vmla': 3,  # lat_vmull_lane, lat_vmlal_lane, lat_vmla_q32
    'vadd': 2, 'vsub': 2,               # lat_vadd_d16, lat_vadd_q32
    'vrshr': 3,                         # lat_vrshr_q32
    'vrshrn': 3,                        # lat_vrshrn (2026-12-11)
    'vshrn': 2,                         # lat_vshrn32 (2026-12-11; was 1, a guess)
    'vcvt': 4,                          # lat_vcvt_q
    'vmov': 2,
    'vext': 2, 'vzip': 2, 'vuzp': 2, 'vtrn': 4,  # vext, vzip, vuzp: assumed like vadd; lat_vtrn8_d 4
    'vabs': 3, 'vmax': 2,               # lat_vabs_q 3.0, lat_vmax_d 2.0 (2026-12-12)
    'vqsub': 3,                         # lat_vqsub_q 3.0; issue 1 for Q (thr_vqsub_q 1.05)
    'vorr': 1,                          # lat_vorr_q, lat_vorr_d 1.05
    'vpmax': 2,                         # lat_vpmax_d 2.0; issue 1, no pairs (thr_vpmax_d 0.97)
    'vmov_core': 1,                     # vmov r, s: NEON -> core and back 2.1 cycles (rt_vmov_s2r);
                                        # vmov r, s + cmp + bne 3.2 (a one-off test)
    'vtbl': 3, 'vtbx': 3,               # lat_vtbl4
    'vld1': 2, 'vld2': 2, 'vldm': 2,    # ldu_* load-to-use
    'vst1': 1,
    'add': 2, 'pld': 1,
}

# Post-increment (writeback) of a load's address register: a load using the updated register
# waits this long (thr_vld2_postinc: chained vld2 [r]! 4.0 cycles each)
WB_LAT = 4

# A multiply-accumulate straight after one on the same accumulator gets the total in 1 cycle
# (accumulator forwarding: lat_vmlal16_acc 1.05, lat_vmlal_lane)
ACC_FORWARD = 1
ACC_OPS = ('vmlal', 'vmull', 'vmla')

import re
from collections import Counter

def nregs(ins):
    s = ins[ins.index('{') + 1:ins.index('}')]
    m = re.match(r'\s*d(\d+)-d(\d+)', s)
    if m: return int(m.group(2)) - int(m.group(1)) + 1
    return len(re.findall(r'd\d+', s))

def issue(base, ins, aligned=True):
    """Cycles the instruction holds the NEON issue slot. aligned: the load/store address is a
    multiple of 8 bytes; otherwise it costs twice as much (thr_vld2_al 2.0, thr_vld2_off4 4.0,
    thr_vld2q_al 4.0, thr_vld2q_off4 8.0)."""
    if base in ('add', 'pld'): return 0                   # integer side: issues alongside NEON
    if base in ('vld1', 'vld2', 'vldm', 'vst1'):         # 1 cycle per 8 bytes, aligned
        return nregs(ins) * (1 if aligned else 2)         # thr_vldm5, thr_vld1_4d, thr_vst1_4d
    if base == 'vtbl': return 1 if nregs(ins) <= 2 else 2  # thr_vtbl1/2 1, thr_vtbl3/4 2
    if base == 'vtbx': return 2 if nregs(ins) == 1 else 3  # thr_vtbx1, thr_vtbx4
    if base == 'vtrn': return 3                           # thr_vtrn8_d/q
    if base == 'vzip' and '.32' in ins: return 3          # thr_vzip32_d (it is a vtrn.32)
    if base in ('vzip', 'vuzp'): return 1 if base == 'vzip' else 2   # thr_vzip8/16_d, thr_vuzp8_d
    return 1                                              # Q-form and unpaired D-form

# Two independent D-register instructions of these kinds issue in one cycle when 4-byte
# aligned (thr_vadd_d_2, thr_vaddvsub_d, thr_vorr_d, thr_vmov_d, thr_vrshrn 0.55,
# thr_vshrn16 0.53, thr_vmovn 0.55, thr_vext16_d 0.55, thr_vmax_d 0.53). Never with a Q-register instruction.
# Not pairing: vaddhn (thr_vaddhn 1.03), vqdmlal, vmull/vmlal, vcvt.
DPAIR = ('vadd', 'vsub', 'vshrn', 'vrshrn', 'vmov', 'vmovn', 'vorr', 'vext', 'vmax')

# ---- instructions and their dependencies (registers d0-d31 and named asm operands) ----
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

class Block:
    """L instructions, C their comments, ALN whether each load/store is 8-byte aligned."""
    def __init__(self, L, C, ALN):
        self.L, self.C, self.ALN = L, C, ALN
        self.P = P = [parse(x) for x in L]
        self.n = n = len(L)
        self.preds = preds = [set() for _ in range(n)]  # RAW, WAR, WAW; stores in order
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

    def issue(self, i): return issue(self.P[i][0], self.L[i], self.ALN[i])

    # a multiply-accumulate straight after one on the same accumulator (accumulator forwarding)
    def acc_chain(self, j, i):
        P = self.P
        return P[j][0] in ACC_OPS and P[i][0] in ('vmlal', 'vmla') and P[i][1] and P[i][1] <= P[j][1]

    # a D-register instruction that can dual issue (4-byte aligned: hence a .balign at the start)
    def dsimple(self, i):
        return self.P[i][0] in DPAIR and self.L[i].split(None, 1)[1].lstrip().startswith('d')

    def ready_at(self, i, done, prev):
        P = self.P; ready = 0
        for p in self.preds[i]:
            if not (P[p][1] & P[i][2]):                # WAR/WAW: order only
                ready = max(ready, done[p] + 1); continue
            if P[p][0].startswith('vld') and all(isinstance(x, str) for x in P[p][1] & P[i][2]):
                lat = WB_LAT                           # only the post-incremented address
            elif self.acc_chain(p, i) and p == prev:
                lat = ACC_FORWARD
            else:
                lat = LAT[P[p][0]]
            ready = max(ready, done[p] + lat)
        return ready

    def schedule(self, in_order):
        """Greedy list scheduling: each cycle, the first instruction (within the next 40) whose
        inputs are ready; in_order = the written order, for comparison. Returns order, cycles."""
        preds = self.preds
        done, out, left = {}, [], list(range(self.n))
        t, prev, slot = 0, None, None
        while left:
            cand = left[:1] if in_order else left[:40]
            if slot is not None:                       # second of a D-register pair, same cycle
                pair = next((c for c in cand if all(p in done for p in preds[c]) and prev not in preds[c]
                             and self.dsimple(c) and self.ready_at(c, done, prev) <= slot), None)
                s0, slot = slot, None
                if pair is not None:
                    done[pair] = s0; out.append(pair); left.remove(pair); prev = pair
                    continue
            best = None
            for c in cand:
                if any(p not in done for p in preds[c]): continue
                r = self.ready_at(c, done, prev)
                if r <= t: best = (c, t); break
                if best is None or r < best[1]: best = (c, r)
            if best is None: t += 1; continue
            i, t = best
            done[i] = t; out.append(i); left.remove(i); prev = i
            if self.dsimple(i): slot = t
            t += self.issue(i)
        return out, t

    def write(self, path, head, order):
        """The asm body: one string per instruction with its comment, after head."""
        L, C = self.L, self.C
        w = max(len(L[i]) for i in order) + 6
        with open(path, 'w') as f:
            f.write(head)
            f.write('        %-*s // %s\n' % (w, '".balign 4\\n\\t"', "4-byte aligned, so NEON pairs can dual issue"))
            for i in order:
                f.write('        %-*s // %s\n' % (w, '"%s\\n\\t"' % L[i], C[i]))

    def trace(self, order, path, title):
        """Cycle-by-cycle table of a schedule (the model's view)."""
        L, C, P, preds = self.L, self.C, self.P, self.preds
        done = {}; t = 0; prev = None; slot = None; rows = []
        for i in order:
            r = self.ready_at(i, done, prev)
            if slot is not None and self.dsimple(i) and r <= slot and prev not in preds[i]:
                done[i] = slot; rows[-1][2] = i; slot = None; prev = i; continue
            slot = None
            wait = max(0, r - t)
            why = ''
            if wait:   # the input that arrives last
                p = max((p for p in preds[i]), key=lambda p: done[p] + (LAT[P[p][0]] if P[p][1] & P[i][2] else 1))
                why = 'waits for #%d %s' % (p, L[p].split()[0])
            t = max(t, r); done[i] = t; prev = i
            rows.append([t, i, None, wait, why, self.issue(i)])
            if self.dsimple(i): slot = t
            t += self.issue(i)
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


# Changes
# 2026-12-11  loads: two columns, aligned (8-byte) and misaligned (x2); writeback latency 4.
#             The step timed alone was 304 cycles vs 276 modelled, the gap all in the
#             misaligned, chained vld2 loads (found by timing growing prefixes of it).
# 2026-12-11  vshrn latency 1 -> 2 (measured); vrshrn added (lat 3, pairs); vtbl 3 registers
#             = 2 cycles; vzip.16 1, vzip.32 3; vext pairs.
# 2026-12-11  the dependency analysis, list scheduler and trace moved here from
#             upsample_armv7_asm.py (class Block), for coh_chips_armv7_asm.py too;
#             vabs and vmax added.
# 2026-12-12  vabs latency 3 (lat_vabs_q), vmax 2 (lat_vmax_d); D-register vmax pairs
#             (thr_vmax_d 0.53); Q-register vabs and vmax 1 cycle (thr_vabs_q, thr_vmax_q).
# 2026-12-12  vqsub (lat 3, issue 1 for Q), vorr (lat 1, Q and D), vpmax (lat 2, issue 1, no
#             pairs), NEON -> core vmov (round trip 2.1, + cmp + bne 3.2): cheap, unlike the
#             old guess (tests lat_vqsub_q ... rt_vmov_s2r in a53_timing.py). The find_peaks
#             fast path (2 Q loads, 2 vqsub, vorr q, vorr d, vpmax, vmov, cmp, bne) measured
#             15.7 cycles per 32 bytes; the model's chain gives ~15: latency-bound.
