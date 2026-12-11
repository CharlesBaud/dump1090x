# DEMOD_2400X demodulator

dump1090x (dump1090-fa release 11.1 plus this work) adds a new Mode S
demodulator for 2.4 MHz SDR input (`demod_2400x.c`, enabled with
`-DDEMOD_2400X -DUSE_MAGNITUDE` in the Makefile; the build reports version
`11.1x`, release 11.1 plus this work, unless `DUMP1090_VERSION` is set). A coherent second pass
(`-DDEMOD_2400X_COHERENT`) rescues frames that fail the CRC; see
[COHERENT-demod2400x.md](COHERENT-demod2400x.md). Both are on by default and can
be switched off when running:

* `--no-demod2400x`: the stock demodulator, exactly as upstream (stock
  converters, magnitudes in the FIFO; output byte-identical to upstream `dev`);
* `--no-coherent`: DEMOD_2400X without the coherent pass;
* `--no-soft-fix`: without the soft-decision repair of DF17/18 (from the
  coherent or the magnitude bits) and the weak-bit repair of address/parity
  replies.

For experiments, `--upsample-shape g` changes the upsampler's response: the
taps are fitted at start-up to a gain of g at 1 MHz relative to DC (a Gaussian
roll-off, g^(f^2) with f in MHz). The default, 1.0, is the built-in flat table
and the default code paths; below 1 is softer (less noise in, slower pulse
edges), above 1 sharper, up to 1.03 (the taps must fit in int8). The same fit
in Python is `sim/ls_coeffs.py 1.0 128 g`. Each kernel keeps its built-in
code unchanged and runs a second copy of its loop for these taps.
The receiver's own filter can be changed as well: on an RTL-SDR,
`--rtlsdr-bandwidth` sets the tuner bandwidth (see "RTL-SDR tuner bandwidth"
below). The option came out of testing the I/Q low-pass filter in Martin
Gronemann's Stream1090 (`-q`); the taps here are dump1090x's own fit.

In outline:

* DC removal and conversion to 12-bit I/Q in the input converter, so the
  FIFO keeps I/Q samples for later processing.
* A 5-phase polyphase FIR upsamples to 12 MHz (least-squares fractional-delay
  coefficients, all integer arithmetic), then stores an 8-bit log of the power
  (8 × log2, from the bits of a float conversion: no square root).
* A preamble metric at every 12 MHz position, and the 112 bits are decoded
  from the best of the neighbouring positions.
* The arrival time is refined by correlating the decoded chips with the
  signal, so MLAT timestamps are unbiased across sub-sample phases.
* Adaptive gain and signal level statistics behave as in the stock
  demodulator.

The heavy kernels (`iqdata_conv_*`, `upsample12`, `locate_preamble`,
`decode_bits`) are starch kernels with generic, ARM NEON (ARMv7 and AArch64)
and x86 AVX2 versions. All versions give bit-identical results, which
`starch-benchmark -V` checks, including on full-range worst-case input.

## Installing over a dump1090-fa package

On a system with the dump1090-fa package (PiAware, or the FlightAware .deb),
build with `make`, then `sudo sh install-2400x-dev.sh`. It copies the build to
`/usr/local/bin/dump1090-2400x` and adds a systemd override so the dump1090-fa
service runs it with the same settings (`/etc/default/dump1090-fa`, PiAware
location, user, JSON directory); the packaged files are not changed. Run it
again after a new build; `sudo sh uninstall-2400x-dev.sh` goes back to the
packaged decoder installed by apt-get.

For an SDRplay RSP1B instead of an RTL-SDR: install the SDRplay API (3.15),
`libsoapysdr-dev` and the SoapySDRPlay3 module, build with `make` (it should
report `SoapySDR support: yes`), then
`sudo sh install-2400x-receiver-dev.sh rsp1b` (`rsp1b-bias-t` to power a
masthead preamp). It changes only the receiver lines of
`/etc/default/dump1090-fa`, saving the RTL-SDR settings once as
`dump1090-fa.rtl`, and then runs `install-2400x-dev.sh`;
`sudo sh install-2400x-receiver-dev.sh rtl` switches back.

### RTL-SDR tuner bandwidth

dump1090x sets an RTL-SDR dongle's tuner bandwidth to 3 MHz
(`--rtlsdr-bandwidth`, default 3000000), as dump1090-fa's SoapySDR driver
already does by default. On an R820T (FlightAware Pro Stick and Pro Stick
Plus) this selects the tuner's 6 MHz filter. Stock dump1090-fa leaves it to
librtlsdr, which at 2.4 MS/s asks for 2.4 MHz, and the R820T driver maps that
to its narrow mode (about 2.3 MHz); it smears the pulses together. Measured on
a Pro Stick Plus, switching between the two every 10 s for 30 minutes: stock
dump1090-fa 11.1 +13.7% messages and +35.8% from beyond 50 NM, dump1090x +6.9% messages and +18.7% from beyond
50 NM. The wider filter also passes signals within about 3 MHz of 1090 MHz
(aircraft DME, for example) to the 8-bit ADC, so a very busy site, or a
receiver with a lot of gain and no filtering, should compare it with
`--rtlsdr-bandwidth 0` (auto, as stock), added to `EXTRA_OPTIONS` in
`/etc/default/dump1090-fa`.

## Results

A 60 s capture from a Raspberry Pi 4 with a FlightAware Pro Stick Plus
(gain 49.6 dB), with an outdoor antenna on a 3 m pole and 12 m of LMR400,
decoded by stock dump1090-fa 11.1 and by dump1090x with the same options
(`--fix`, receiver position set, `--throttle`). "+ coherent" is DEMOD_2400X with the
coherent second pass; changes are against stock. Development also used an SDRplay
recording and synthetic frames; see
[NOTES-demod2400x.md](NOTES-demod2400x.md#test-data).

| | Stock | DEMOD_2400X | Change | + coherent | Change |
|---|---|---|---|---|---|
| Usable messages | 73,146 | 84,545 | +16% | 96,370 | +32% |
| DF17 (ADS-B) | 10,352 | 11,830 | +14% | 13,823 | +34% |
| Global CPR positions | 3,510 | 3,977 | +13% | 4,692 | +34% |
| Aircraft | 136 | 139 | +3 | 155 | +19 |

Positions and tracks are timed by the wall clock, so files are decoded with
`--throttle` (at the speed they were captured). Without it the minute is
decoded in a few seconds, aircraft appear to move many times faster, some
positions fail the speed check, and the counts vary from run to run and
with CPU speed. With `--throttle` every figure repeats exactly.

The gain is concentrated in weak signals. Messages by signal strength (from the
signal byte of the Beast output; the first fraction of a second, before the
connection, is missed by all three alike):

| RSSI (dBFS) | Stock | DEMOD_2400X | Change | + coherent | Change |
|---|---|---|---|---|---|
| below −27 | 144 | 304 | +111% | 1,238 | +760% |
| −27 to −24 | 2,732 | 4,724 | +73% | 7,337 | +169% |
| −24 to −21 | 6,454 | 8,588 | +33% | 10,526 | +63% |
| −21 to −18 | 9,587 | 11,423 | +19% | 13,016 | +36% |
| −18 to −15 | 12,013 | 13,558 | +13% | 15,073 | +25% |
| −15 to −10 | 17,956 | 19,675 | +10% | 21,499 | +20% |
| −10 to −5 | 9,902 | 10,639 | +7% | 11,395 | +15% |
| above −5 | 14,018 | 15,272 | +9% | 15,851 | +13% |

Position messages by distance from the receiver:

| Distance | Stock | DEMOD_2400X | Change | + coherent | Change | Aircraft (stock / DEMOD_2400X / + coherent) |
|---|---|---|---|---|---|---|
| 0–50 km | 737 | 818 | +11% | 884 | +20% | 12 / 13 / 13 |
| 50–100 km | 1,444 | 1,583 | +10% | 1,802 | +25% | 30 / 31 / 33 |
| 100–150 km | 893 | 1,014 | +14% | 1,222 | +37% | 33 / 33 / 33 |
| 150–200 km | 438 | 527 | +20% | 658 | +50% | 20 / 23 / 24 |
| 200–250 km | 121 | 145 | +20% | 208 | +72% | 10 / 13 / 15 |
| 250–300 km | 16 | 25 | +56% | 60 | +275% | 2 / 4 / 6 |
| over 300 km | 37 | 49 | +32% | 72 | +95% | 5 / 5 / 5 |

Weak synthetic frames (2,000 DF17 frames with a random ±100 kHz carrier
offset, decoded out of 2,000): 689 (stock), 1,407 (DEMOD_2400X), 1,710
(+ coherent).
The generator and checker are in [sim/](sim/).

## Timing (MLAT)

On synthetic frames at known 12 MHz ticks, covering all 5 sub-sample
phases:

| | Stock | DEMOD_2400X |
|---|---|---|
| Bias across phases (clean) | 0 to +2 ticks | none |
| Jitter, noisy frames (σ) | 0.48 ticks | 0 (every frame on the right tick) |

One tick is 83.3 ns. Running live on the Pi 4, mlat-client stays synchronized
with about 260–270 nearby receivers, as with stock.

## CPU

Demodulation time for the 60 s capture (`--fix`):

| | Stock | DEMOD_2400X | + coherent |
|---|---|---|---|
| Raspberry Pi 5 (Cortex-A76) | 2.1 s | 3.0 s (gcc 14), 2.8 s (clang 19) | 3.8 s (gcc), 3.6 s (clang) |
| Raspberry Pi 4 (Cortex-A72) | 3.9 s | 5.9 s | 7.9 s |
| Raspberry Pi 3B (Cortex-A53, 32-bit) | 8.6 s | 18.4 s | 24.0 s |

Measured with `--no-demod2400x`, `--no-coherent` and the default. The Pi 4
runs were on three cores while the live receiver was also running on the same
Pi, so they may be slightly high. The Pi 3B times are for the first 20 s of
the capture, times 3; on a Pi 3B the default uses about 40% of one core for
demodulation (see
[NOTES-demod2400x.md](NOTES-demod2400x.md#raspberry-pi-3b)). A Pi 3B needs a
heatsink: if it overheats and throttles to 600 MHz it needs about twice the CPU
and may fall behind (`vcgencmd get_throttled` shows 0x0 if it has never
throttled), and `--no-coherent` or `--no-demod2400x` reduce the load. Live on the Pi 4,
with about 105,000 messages a minute, demodulation took about 25% of one
core before the wider coherent search (about 5% more with it, from the
captures). These results come from one receiver and a one-minute capture; longer
side-by-side runs are in progress.

If the demodulator falls behind with live input (about 2/3 of its 16 FIFO
buffers queued), each buffer goes to the stock demodulator until the queue is
down to 1/3, and each switch is logged ("DEMOD_2400X can't keep up" in the
journal). A burst of load then costs some messages instead of whole dropped
buffers. On a Pi 3B whose core was shared with two busy processes, a quarter of
the samples went to stock and 6.4% of frames were lost; with the core to
itself, or shared with one, it never fell back. File input (`--ifile`) never
falls back, so tests always run DEMOD_2400X.

## Compilers

Built with the same options as the GitHub workflow
(`make RTLSDR=yes BLADERF=yes HACKRF=yes LIMESDR=yes SOAPYSDR=yes all`,
then `make test`):

| Compiler | Target | Warnings | `make test` |
|---|---|---|---|
| gcc 14.2 | AArch64 (Pi 5) | 0 | pass (131 validations) |
| clang 19.1 | AArch64 (Pi 5) | 0 | pass (131 validations) |
| gcc 14.2 (cross) | ARMv7 | 0 | `starch-benchmark -V` passes (131), run natively on AArch64 |
| gcc 14.2 (cross) | x86-64 AVX2 | 0 | pass under qemu-x86_64 (113 validations) |
| clang 19.1 (cross) | x86-64 AVX2 | 0 | pass under qemu-x86_64 (113 validations) |
| gcc (native, MinGW) | x86-64 AVX2 | 0 | `starch-benchmark -V` passes on real hardware (113, Core i5-8300H) |
| gcc 16.2 (native, MSYS2 POSIX) | x86-64 AVX2 | 1 (Cygwin `isdigit()`, `-Wchar-subscripts`) | whole `dump1090` on real hardware: the same frames as the Pi 5 (see below) |

The gcc and clang AArch64 builds give byte-identical decoder output,
timestamps included. On x86, clang with `-ffast-math` compiles AVX2 square
roots to a reciprocal-square-root estimate (`vrsqrtps`), which QEMU computes
exactly. The kernels no longer have any floating-point square root or divide
(the bit quality's one division is an exact integer one, and the input
converter gives no mean level), but x86 correctness is still checked on real
hardware. All the AVX2 kernels, including the mirrored upsampler,
`decode_bits` and `coherent_decode`, pass `starch-benchmark -V` on real x86-64
hardware, also after the change to 8-bit log power, which made the AVX2
`upsample12` 39% faster (1.43 → 0.87 ms per call) and `locate_preamble` 47%
faster (0.38 → 0.20 ms). The ±250 kHz coherent frequency search added since
also passes on real x86-64 hardware (1.30 µs per full decode with AVX2), as
do the `weakest_bits` kernel and everything else as of version 11.2y (113
validations). The whole decoder was also run on that PC (built with MSYS2's
POSIX gcc, SDR drivers off) on 60 s of an RSP1B capture: 105,599 frames,
byte-identical to the Pi 5's, with the same counts for every repair,
including the weak-bit repair of address/parity replies (version 11.2y, as
11.1x here).
