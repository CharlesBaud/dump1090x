# a53_timing.py out.c 32|64: NEON instruction timing tests for an in-order core (Cortex-A53),
# AArch32 or AArch64. Each test is an asm block of 64 instructions in a loop; a53_timing.sh
# runs them under perf stat and prints cycles per instruction. Tests:
#   lat_X   one dependent chain of X;  thr_X  7 independent chains
#   pair_X+Y  X then Y on each of 7 chains (Y waits for X where it reads the chain register)
#   ldu_*   a load, g independent multiply-accumulates, then a use of the loaded data
#   rtu_*   a producer, g independent multiply-accumulates, then an add reading its result
#   thr_vld1_* / thr_vst1_*  alignment, cache-line crossing and post-increment
#   (ARMv7) D-register pairing, vtrn/vzip/vuzp/vext, vtbl/vtbx, vldm and 4-register vld1/vst1,
#   narrowing shifts, vld2 aligned / at a 4-byte offset / post-incremented
import sys
N = 64
A32 = {
 'vmlal_lane': ('vmlal.s16 q{a}, d16, d0[1]', 'q'),
 'vmull_lane': ('vmull.s16 q{a}, d16, d0[1]', 'q'),
 'vmlal':      ('vmlal.s16 q{a}, d16, d17', 'q'),
 'vaddw':      ('vaddw.s16 q{a}, q{a}, d16', 'q'),
 'vadd_q32':   ('vadd.i32 q{a}, q{a}, q8', 'q'),
 'vadd_d16':   ('vadd.i16 d{a}, d{a}, d16', 'd'),
 'vshll':      ('vshll.s16 q{a}, d{s}, #3', 'qs'),
 'vmul_q32':   ('vmul.i32 q{a}, q{a}, q8', 'q'),
 'vmla_q32':   ('vmla.i32 q{a}, q8, q9', 'q'),
 'vrshr_q32':  ('vrshr.s32 q{a}, q{a}, #5', 'q'),
 'vcvt_q':     ('vcvt.f32.u32 q{a}, q{a}', 'q'),
 'vshrn':      ('vshrn.i32 d{a2}, q{a}, #16', 'qd'),
 'vld2_d':     ('vld2.16 {{d{a2}, d{a3}}}, [%[p]]', 'ld'),
 'vld1_d':     ('vld1.16 {{d{a2}}}, [%[p]]', 'ld'),
 'vst1_d':     ('vst1.16 {{d{a2}}}, [%[p]]', 'ld'),
 'add_r':      ('add r{r}, r{r}, #1', 'r'),
}
A64 = {
 'vmlal_lane': ('smlal v{a}.4s, v16.4h, v0.h[1]', 'q'),
 'vmull_lane': ('smull v{a}.4s, v16.4h, v0.h[1]', 'q'),
 'vmlal':      ('smlal v{a}.4s, v16.4h, v17.4h', 'q'),
 'vaddw':      ('saddw v{a}.4s, v{a}.4s, v16.4h', 'q'),
 'vadd_q32':   ('add v{a}.4s, v{a}.4s, v8.4s', 'q'),
 'vadd_d16':   ('add v{a}.4h, v{a}.4h, v16.4h', 'd'),
 'vshll':      ('sshll v{a}.4s, v{s}.4h, #3', 'qs'),
 'vmul_q32':   ('mul v{a}.4s, v{a}.4s, v8.4s', 'q'),
 'vmla_q32':   ('mla v{a}.4s, v8.4s, v9.4s', 'q'),
 'vrshr_q32':  ('srshr v{a}.4s, v{a}.4s, #5', 'q'),
 'vcvt_q':     ('ucvtf v{a}.4s, v{a}.4s', 'q'),
 'vshrn':      ('shrn v{a2}.4h, v{a}.4s, #16', 'qd'),
 'vld2_d':     ('ld2 {{v{a2}.4h, v{a3}.4h}}, [%[p]]', 'ld'),
 'vld1_d':     ('ld1 {{v{a2}.4h}}, [%[p]]', 'ld'),
 'vst1_d':     ('st1 {{v{a2}.4h}}, [%[p]]', 'ld'),
 'add_r':      ('add x{r}, x{r}, #1', 'r'),
}
PAIRS = [('vmlal_lane','vaddw'), ('vmlal_lane','vshll'), ('vmlal_lane','vadd_q32'), ('vmlal_lane','vld2_d'),
         ('vmlal_lane','vld1_d'), ('vmlal_lane','add_r'), ('vshll','vadd_q32'), ('vaddw','vadd_q32'),
         ('vmlal_lane','vcvt_q'), ('vcvt_q','vmul_q32'), ('vmul_q32','vadd_q32'), ('vld2_d','vadd_q32')]

def regs(kind, chain, a64):
    # chains use q1..q7 (a32: q1-q7 = d2-d15; a64: v1-v7); d-form uses d18..d25 / v18..v25
    q = chain + 1
    if kind == 'd': return dict(a=18 + chain)
    if kind == 'ld': return dict(a2=18 + (2 * chain) % 8, a3=19 + (2 * chain) % 8)
    if kind == 'r': return dict(r=(4 + chain % 4) if not a64 else (9 + chain % 4))
    if kind == 'qs': return dict(a=q, s=(18 + chain) if not a64 else (18 + chain))
    if kind == 'qd': return dict(a=q, a2=(18 + chain) if not a64 else (18 + chain))
    return dict(a=q)

def body(tab, names, chains, a64):
    out = []
    for i in range(N):
        nm = names[i % len(names)]
        fmt, kind = tab[nm]
        c = (i // len(names)) % chains if chains > 1 else 0
        out.append(fmt.format(**regs(kind, c, a64)))
    return out

def raw_tests(a64):
    # load-to-use: load, g independent multiply-accumulates, then a use of the loaded data
    T = []
    if a64:
        ld1, ld2 = 'ld1 {v18.4h}, [%[p]]', 'ld2 {v18.4h, v19.4h}, [%[p]]'
        use, fill = 'add v20.4h, v20.4h, v18.4h', ['smlal v%d.4s, v16.4h, v0.h[1]' % (1 + i) for i in range(6)]
        ldu, lda = 'ld1 {v18.4h}, [%[u]]', 'ld1 {v18.4h}, [%[p]]'
        pinc, pstr = 'ld1 {v18.4h}, [%[q]], #8', 'st1 {v18.8b}, [%[q]], %[s]'
    else:
        ld1, ld2 = 'vld1.16 {d18}, [%[p]]', 'vld2.16 {d18, d19}, [%[p]]'
        use, fill = 'vadd.i16 d20, d20, d18', ['vmlal.s16 q%d, d16, d0[1]' % (1 + i) for i in range(6)]
        ldu, lda = 'vld1.16 {d18}, [%[u]]', 'vld1.16 {d18}, [%[p] :64]'
        pinc, pstr = 'vld1.16 {d18}, [%[q]]!', 'vst1.8 {d18}, [%[q]], %[s]'
    for nm, ld in (('vld1', ld1), ('vld2', ld2)):
        for g in range(5):
            T.append(('ldu_%s_gap%d' % (nm, g), [ld] + fill[:g] + [use]))
    # result-to-use: a producer, g independent fillers, then a plain add that reads the result
    # as an operand (not as an accumulator); shows when each result can be used
    if a64:
        prods = {'vadd_d16': ('add v18.4h, v17.4h, v17.4h', 'add v20.4h, v20.4h, v18.4h'),
                 'vaddw': ('saddw v18.4s, v22.4s, v17.4h', 'add v20.4s, v20.4s, v18.4s'),
                 'vshll': ('sshll v18.4s, v17.4h, #2', 'add v20.4s, v20.4s, v18.4s'),
                 'vmull_lane': ('smull v18.4s, v17.4h, v0.h[1]', 'add v20.4s, v20.4s, v18.4s'),
                 'vmlal_lane': ('smlal v18.4s, v17.4h, v0.h[1]', 'add v20.4s, v20.4s, v18.4s'),
                 'vshrn': ('shrn v18.4h, v22.4s, #4', 'add v20.4h, v20.4h, v18.4h')}
    else:
        prods = {'vadd_d16': ('vadd.i16 d18, d17, d17', 'vadd.i16 d20, d20, d18'),
                 'vaddw': ('vaddw.s16 q9, q11, d17', 'vadd.i32 q10, q10, q9'),
                 'vshll': ('vshll.s16 q9, d17, #2', 'vadd.i32 q10, q10, q9'),
                 'vmull_lane': ('vmull.s16 q9, d17, d0[1]', 'vadd.i32 q10, q10, q9'),
                 'vmlal_lane': ('vmlal.s16 q9, d17, d0[1]', 'vadd.i32 q10, q10, q9'),
                 'vshrn': ('vshrn.i32 d18, q11, #4', 'vadd.i16 d20, d20, d18')}
    for nm, (prod, use2) in prods.items():
        for g in range(5):
            T.append(('rtu_%s_gap%d' % (nm, g), [prod] + fill[:g] + [use2]))
    if not a64:
        # issue costs used by sim/upsample_armv7_asm.py (ARMv7 only): D-register pairs,
        # permutes, table lookups, multi-register loads and stores; d16-d23 hold sources
        T.append(('thr_vadd_d_2', ['vadd.i16 d%d, d16, d17' % i for i in range(8)]))
        T.append(('thr_vsub_d_2', ['vsub.i16 d%d, d16, d17' % i for i in range(8)]))
        T.append(('thr_vaddvsub_d', ['vadd.i16 d%d, d16, d17' % i if i % 2 == 0 else
                                     'vsub.i16 d%d, d16, d17' % i for i in range(8)]))
        T.append(('thr_vmlal_vadd_d', ['vmlal.s16 q%d, d16, d0[1]' % (4 + i // 2) if i % 2 == 0 else
                                       'vadd.i16 d%d, d18, d19' % (20 + i // 2) for i in range(8)]))
        T.append(('thr_vmov_d', ['vmov d%d, d16' % i for i in range(8)]))
        T.append(('thr_vorr_d', ['vorr d%d, d16, d17' % i for i in range(8)]))
        T.append(('thr_vtrn8_d', ['vtrn.8 d%d, d%d' % (2 * i, 2 * i + 1) for i in range(4)]))
        T.append(('thr_vtrn32_d', ['vtrn.32 d%d, d%d' % (2 * i, 2 * i + 1) for i in range(4)]))
        T.append(('thr_vtrn8_q', ['vtrn.8 q%d, q%d' % (2 * i, 2 * i + 1) for i in range(2)]))
        T.append(('lat_vtrn8_d', ['vtrn.8 d0, d1']))
        T.append(('thr_vzip8_d', ['vzip.8 d%d, d%d' % (2 * i, 2 * i + 1) for i in range(4)]))
        T.append(('thr_vuzp8_d', ['vuzp.8 d%d, d%d' % (2 * i, 2 * i + 1) for i in range(4)]))
        T.append(('thr_vtbl1', ['vtbl.8 d%d, {d16}, d20' % i for i in range(8)]))
        T.append(('thr_vtbl4', ['vtbl.8 d%d, {d16-d19}, d20' % i for i in range(8)]))
        T.append(('thr_vtbx1', ['vtbx.8 d%d, {d16}, d20' % i for i in range(8)]))
        T.append(('thr_vtbx4', ['vtbx.8 d%d, {d16-d19}, d20' % i for i in range(8)]))
        T.append(('lat_vtbl4', ['vtbl.8 d20, {d16-d19}, d20']))
        T.append(('thr_vldm5', ['vldm %[p], {d0-d4}']))
        T.append(('thr_vld1_4d', ['vld1.16 {d0-d3}, [%[p]]']))
        T.append(('thr_vst1_4d', ['vst1.8 {d0-d3}, [%[q]]!']))
        T.append(('thr_vzip16_d', ['vzip.16 d%d, d%d' % (2 * i, 2 * i + 1) for i in range(4)]))
        T.append(('thr_vzip32_d', ['vzip.32 d%d, d%d' % (2 * i, 2 * i + 1) for i in range(4)]))
        T.append(('thr_vtbl2', ['vtbl.8 d%d, {d16-d17}, d20' % i for i in range(8)]))
        T.append(('thr_vtbl3', ['vtbl.8 d%d, {d16-d18}, d20' % i for i in range(8)]))
        T.append(('thr_vext16_d', ['vext.16 d%d, d16, d17, #3' % i for i in range(8)]))
        T.append(('thr_vaddhn', ['vaddhn.i32 d%d, q8, q9' % i for i in range(8)]))
        T.append(('thr_vrshrn', ['vrshrn.i32 d%d, q8, #5' % i for i in range(8)]))
        T.append(('thr_vshrn16', ['vshrn.i16 d%d, q8, #4' % i for i in range(8)]))
        T.append(('thr_vmovn', ['vmovn.i16 d%d, q8' % i for i in range(8)]))
        T.append(('thr_vqdmlal', ['vqdmlal.s16 q%d, d16, d17' % i for i in range(7)]))
        T.append(('lat_vrshrn', ['vrshrn.i32 d16, q8, #5']))         # d16 is part of q8: a true chain
        T.append(('lat_vshrn32', ['vshrn.i32 d16, q8, #16']))
        T.append(('lat_vmlal16_acc', ['vmlal.s16 q2, d0, d1']))
        # loads: 8-byte aligned or not ([m] = buf + 4), 4-register vld2, post-increment chains
        T.append(('thr_vld2_al', ['vld2.16 {d8, d9}, [%[p]]']))
        T.append(('thr_vld2_off4', ['vld2.16 {d8, d9}, [%[m]]']))
        T.append(('thr_vld2q_al', ['vld2.16 {d8-d11}, [%[p]]']))
        T.append(('thr_vld2q_off4', ['vld2.16 {d8-d11}, [%[m]]']))
        T.append(('thr_vld2_postinc', ['vld2.16 {d8, d9}, [%[q]]!']))
        # used by sim/coh_chips_armv7_asm.py: |I|, |Q| and the running maximum
        T.append(('thr_vabs_q', ['vabs.s32 q%d, q8' % i for i in range(4)]))
        T.append(('lat_vabs_q', ['vabs.s32 q8, q8']))
        T.append(('thr_vmax_d', ['vmax.u32 d%d, d16, d17' % i for i in range(8)]))
        T.append(('thr_vmax_q', ['vmax.u32 q%d, q8, q9' % i for i in range(4)]))
        T.append(('lat_vmax_d', ['vmax.u32 d16, d16, d17']))
        # used by find_peaks (2026-12-12): saturating subtract, orr, pairwise max, NEON -> core
        T.append(('lat_vqsub_q', ['vqsub.u8 q8, q8, q9']))
        T.append(('thr_vqsub_q', ['vqsub.u8 q%d, q8, q9' % i for i in range(10, 14)]))
        T.append(('lat_vorr_q', ['vorr q8, q8, q9']))
        T.append(('lat_vorr_d', ['vorr d16, d16, d17']))
        T.append(('lat_vpmax_d', ['vpmax.u32 d16, d16, d17']))
        T.append(('thr_vpmax_d', ['vpmax.u32 d%d, d16, d17' % i for i in range(18, 26)]))
        T.append(('rt_vmov_s2r', ['vmov r4, s0', 'vmov s0, r4']))     # NEON -> core -> NEON
        T.append(('thr_vcvt_vmull', ['vcvt.f32.u32 q%d, q%d' % (9 + i // 2, 9 + i // 2) if i % 2 == 0 else
                                     'vmull.s16 q%d, d16, d0[1]' % (4 + i // 2) for i in range(8)]))
    T.append(('thr_vld1_unaligned_crossline', [ldu]))
    T.append(('thr_vld1_aligned_hint', [lda]))
    T.append(('ldu_vld1_unaligned_gap0', [ldu, use]))
    T.append(('thr_vld1_postinc', [pinc]))
    T.append(('thr_vst1_postinc_stride', [pstr]))
    return T

def emit(a64):
    tab = A64 if a64 else A32
    tests = []
    for nm in tab:
        tests.append(('lat_' + nm, [nm], 1))
        tests.append(('thr_' + nm, [nm], 7 if tab[nm][1] != 'r' else 4))
    for x, y in PAIRS:
        tests.append(('pair_%s+%s' % (x, y), [x, y], 7 if 'add_r' not in (x, y) else 4))
    raws = raw_tests(a64)
    clob = ', '.join('"v%d"' % i for i in range(32)) if a64 else ', '.join('"d%d"' % i for i in range(32))
    clob += ', "x9", "x10", "x11", "x12"' if a64 else ', "r4", "r5", "r6", "r7"'
    L = ['#include <stdio.h>', '#include <string.h>', '#include <stdlib.h>', '#include <stdint.h>',
         'static int16_t buf[64] __attribute__((aligned(64)));']
    for name, names, ch in tests:
        b = body(tab, names, ch, a64)
        fn = name.replace('+', '_')
        L.append('static void t_%s(long it) { for (long i = 0; i < it; i++) __asm__ volatile(' % fn)
        L += ['    "%s\\n\\t"' % s for s in b]
        L.append('    : : [p] "r" (buf) : %s, "memory"); }' % clob)
    # raw tests: the block repeated to N instructions (rounded down to whole blocks);
    # q walks through a 4 KB buffer and is reset every pass, s is a stride
    L.append('static uint8_t big[8192] __attribute__((aligned(64)));')
    for name, blk in raws:
        reps = max(1, N // len(blk)); b = blk * reps
        L.append('static const int n_%s = %d;' % (name, len(b)))
        L.append('static void t_%s(long it) { for (long i = 0; i < it; i++) { uint8_t *q = big; __asm__ volatile(' % name)
        L += ['    "%s\\n\\t"' % s for s in b]
        L.append('    : [q] "+r" (q) : [p] "r" (buf), [u] "r" ((char *) buf + 60), [m] "r" ((char *) buf + 4), [s] "r" ((long) 48) : %s, "memory"); } }' % clob)
    tests += [(n, None, None) for n, _ in raws]
    L.append('int main(int argc, char **argv) { if (argc < 3) { puts("tests:");')
    rawn = {n: max(1, N // len(b)) * len(b) for n, b in raws}
    for name, _, _ in tests: L.append('  puts("%s %d");' % (name, rawn.get(name, N)))
    L.append('  return 0; } long it = atol(argv[2]);')
    for name, _, _ in tests:
        L.append('  if (!strcmp(argv[1], "%s")) { t_%s(it); return 0; }' % (name, name.replace('+', '_')))
    L.append('  return 1; }')
    return '\n'.join(L) + '\n'

open(sys.argv[1], 'w').write(emit(sys.argv[2] == '64'))
