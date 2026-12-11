# DEMOD_2400X test tools

* `ls_coeffs.py fmax gain`: designs the 5-phase upsampler table in
  `dsp/helpers/demod2400x_coeffs.h` (least-squares fractional delay, flat to
  `fmax` MHz, every phase summing to `gain`) and prints `UPSAMPLE_ABS_SUM`.
  It exits with an error if a tap doesn't fit in int8. The current table is
  `python3 ls_coeffs.py 1.0 128`. Needs numpy.
* `gen_timing.c`: synthetic DF17 frames at known 12 MHz ticks as an SC16 file,
  for sensitivity and timestamp tests. Needs liquid-dsp:
  `gcc -O2 -o gen_timing gen_timing.c -lliquid -lm`.
* `tscheck.py`: checks the timestamps dump1090 reports for a `gen_timing` file.

Example, 2000 weak frames with a random +-100 kHz carrier offset:

```
./gen_timing weak.sc16 2000 300 100000
../dump1090 --ifile weak.sc16 --iformat SC16 --quiet --stats    # accepted frames
../dump1090 --ifile weak.sc16 --iformat SC16 --raw --mlat | python3 tscheck.py /dev/stdin
```

* `a53_timing.py` and `a53_timing.sh`: NEON instruction timing tests (result
  latencies, accumulator forwarding, pairing, loads) for an in-order core,
  AArch32 and AArch64; the Pi 3B results are in
  [NOTES-demod2400x.md](../NOTES-demod2400x.md). Need `perf`.
* `upsample_armv7_asm.py`: writes `dsp/helpers/demod2400x_upsample_armv7.h`,
  the ARMv7 asm for one 8-window upsampler step, ordered for the Cortex-A53
  by a list scheduler that uses those measured costs. Rerun it after any
  change; it prints the scheduler's cycle count per step.

Coherent second pass (`-DDEMOD_2400X_COHERENT`): `coh_samples.py`,
`coh_acq.py`, `coh_larger.py`, `coh_seg.py`, `coh_snr.py`, `coh_judge.py` and `coh_tables.py`, described in
[COHERENT-demod2400x.md](../COHERENT-demod2400x.md).
