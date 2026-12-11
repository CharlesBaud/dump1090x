# a53_model.py: Cortex-A53 (Pi 3) AArch32 NEON timing model, used by upsample_armv7_asm.py.
# Every figure is measured on a Pi 3B (1.2 GHz) with a53_timing.py / a53_timing.sh; the test
# name is given next to it. Update a figure here when a test refines it, and note what changed
# at the end of this file. Figures are cycles.
#
# LAT[op]    cycles from issue to when a dependent instruction can issue
# issue()    cycles the instruction holds the NEON issue slot
# DPAIR      D-register instructions that dual issue with each other (both 4-byte aligned)

LAT = {
    'vmull': 3, 'vmlal': 3, 'vmla': 3,  # lat_vmull_lane, lat_vmlal_lane, lat_vmla_q32
    'vadd': 2, 'vsub': 2,               # lat_vadd_d16, lat_vadd_q32
    'vrshr': 3,                         # lat_vrshr_q32
    'vrshrn': 3,                        # lat_vrshrn (2026-12-11)
    'vshrn': 2,                         # lat_vshrn32 (2026-12-11; was 1, a guess)
    'vcvt': 4,                          # lat_vcvt_q
    'vmov': 2,
    'vext': 2, 'vzip': 2, 'vuzp': 2, 'vtrn': 4,  # vext, vzip, vuzp: assumed like vadd; lat_vtrn8_d 4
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

def nregs(ins):
    s = ins[ins.index('{') + 1:ins.index('}')]
    import re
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
# thr_vshrn16 0.53, thr_vmovn 0.55, thr_vext16_d 0.55). Never with a Q-register instruction.
# Not pairing: vaddhn (thr_vaddhn 1.03), vqdmlal, vmull/vmlal, vcvt.
DPAIR = ('vadd', 'vsub', 'vshrn', 'vrshrn', 'vmov', 'vmovn', 'vorr', 'vext')

# Changes
# 2026-12-11  loads: two columns, aligned (8-byte) and misaligned (x2); writeback latency 4.
#             The step timed alone was 304 cycles vs 276 modelled, the gap all in the
#             misaligned, chained vld2 loads (found by timing growing prefixes of it).
# 2026-12-11  vshrn latency 1 -> 2 (measured); vrshrn added (lat 3, pairs); vtbl 3 registers
#             = 2 cycles; vzip.16 1, vzip.32 3; vext pairs.
