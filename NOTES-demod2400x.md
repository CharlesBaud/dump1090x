# DEMOD_2400X development notes

What was built, why, and what was tried and dropped. Results are in
[README-demod2400x.md](README-demod2400x.md). Times are for the 60 s Pi 4
RTL-SDR capture decoded on a Raspberry Pi 5 unless stated otherwise.

## Test data

* **SDRplay RSP1B recordings**: 2.4 MHz SC16 I/Q, IFGR 30, RFGR 0, made with
  a SoapySDR Python script. The early ones (17.8 s, then 60 s), used for the
  early development and speed work, didn't set the bandwidth, so the IF
  filter was 1.536 MHz (what SoapySDRPlay picks for a 2.4 MHz sample rate),
  which smears the pulses. The later 60 s one is at 5 MHz, dump1090's SDRplay
  default; recorded a minute apart, 5 MHz decoded 2.8 times as many messages
  as 1.536 MHz. The stock SoapySDR driver fails on the RSP1B (the stream doesn't
  start, and the gain runs backwards); that is fixed separately, not on this
  branch.
* **RTL-SDR recording**: 60 s at 2.4 MHz, UC8, from the live receiver: a
  Raspberry Pi 4 with the FlightAware Pro Stick Plus (blue, internal LNA and
  SAW filter) at gain 49.6 dB, outdoor antenna on a 3 m pole, 12 m of
  LMR400. Used for the stock comparison, the later tuning and CPU figures.
* **Synthetic frames** from `sim/gen_timing.c` (based on `gen_data.c`):
  DF17 frames at known 12 MHz ticks with noise and a random carrier offset,
  for sensitivity and MLAT timestamp accuracy.
* **Live**: the same Pi 4 receiver feeding FlightAware, including MLAT.

## Signal path

1. **Input conversion** (`iqdata_conv_uc8/sc16/sc16q11`, `convert.c`).
   Converts the SDR samples to 12-bit signed I/Q and removes DC in the same
   pass. The DC filter holds its correction for blocks of 16 samples
   (`IQ_DC_BLOCK`) and updates a running mean with a time constant of 16384
   samples (about 6.8 ms; it was 4096, which let strong frames swing the
   correction: the slower filter gave DF17 +1.5% and positions +2.4% to
   +4.2% between 50 and 200 NM on the 5-minute Pi 4 capture, at the same
   CPU), so SIMD versions need no serial loop. The filter state lives in
   `convert.c` (`converter_state`) and is passed in and out (`dc_in`,
   `dc_out`), never static, which also keeps benchmark verification
   repeatable. No mean level or power is computed here. The FIFO
   holds I/Q (`magbuf_sample()`), so later stages, such as a coherent
   demodulator, can reuse it.
2. **Upsampling** (`upsample12`). A 5-phase, 8-tap polyphase FIR takes
   2.4 MHz I/Q to 12 MHz, rounds by `UPSAMPLE_SHIFT` and stores an 8-bit log
   of the power, `L ≈ 8·log2(I² + Q² + 1)` (`demod_log8()`): the bits of the
   float of P + 1, shifted right by 20, minus 127·8, i.e. 8 × the exponent plus
   the top 3 mantissa bits. No square root, and one byte per sample. Output is
   stored as 6 rows, one per 12 MHz tick within a 0.5 µs chip.
3. **Preamble search** (`locate_preamble`). In logs the ratio becomes a
   difference: `(12·L(minp) − ΣL(gaps)) / 2`, clamped to a byte, from the
   smallest of the 4 preamble pulses and the 12 gaps, i.e. the smallest pulse
   against the geometric mean of the gaps. No divide; below `PEAMBLE_THRES`
   (48) it is set to 0. Every sample counts as at least a noise floor, the
   median log power of the piece less 6 dB, so a gap in a deep noise fade
   can't lift the metric of noise.
4. **Candidates** (`demod_2400x.c`). The peaks (`find_peaks`: metric at
   least the threshold, at least the one before, above the one after) come
   as a list of positions. For each peak, the first 56 bits
   are decoded at the peak, and the peak goes on only if its preamble metric
   plus twice their quality reaches `FRAME_THRES` (270): 56 Manchester bits
   tell a frame from noise far better than 4 preamble pulses, whatever the DF.
   Then the two neighbours are decoded too, and the best quality wins
   (`bestPhase`). The second 56 bits are always decoded too, because CRC
   correction can change the DF field, including the bit that selects a
   56- or 112-bit frame. A long frame other than DF17/18 is rejected if its
   second half quality is low.
5. **Bit decoding** (`decode_bits`). Bit = 1 if the first chip of the pair is
   larger. Quality = 5.5 × the mean of min(|La − Lb|, 32) over the bits (11/16
   of the sum per byte), so at most 176: roughly the old 256·Σ|a−b| / Σ(a+b),
   so the gates keep their meaning.
6. **Coherent second pass** (`demod_2400x_coherent.c`, the `coherent_decode`
   kernel). A frame whose bits fail the CRC, if the quality of its first 56
   bits is at least `COHERENT_GATE` (96), is decoded again from the I/Q kept
   in the FIFO, using the carrier phase. If the coherent bits pass the CRC
   they replace the original ones. See [Coherent second pass](#coherent-second-pass).
7. **Output** (`emitFrame`). Scored and decoded by the stock code. Then:
   * Fine arrival time: the decoded chips are correlated with the signal at
     `pos−2 … pos+2` and the best offset is used for the MLAT timestamp. The
     correlation turns the log bytes back into magnitudes (a 256-entry table),
     so weak noisy chips don't count as much as strong ones.
   * Signal level from the I/Q, with each sample's power capped at full
     scale as the stock magnitude kernels do.
   * Adaptive gain works from the noise power only (`adaptive_noise_window()`),
     not from the messages.

## Decisions and why

| Change | Why | Effect |
|---|---|---|
| DC removal in the converter | One pass over the data; FIFO keeps clean I/Q for later use | Fixed an overlap write-offset bug on the way; 3325 → 3332 messages on the SDRplay recording |
| Always decode 112 bits | CRC correction can fix the DF bits, so length is only known after scoring | No lost long frames |
| Skip the metric divide below threshold (superseded: the 8-bit log metric has no divide) | `floor(n/d) ≥ T ⇔ n ≥ T·d`; peaks below T are never used | ~1570 → ~1490 ms (SDRplay recording) |
| AVX2 divide/sqrt corrected both ways (none left: the 8-bit log removed the upsampler's, and the input converter no longer sums a mean level) | `-ffast-math` lets the compiler use reciprocal estimates; results were one too small on real Intel hardware | Validation passes on Intel |
| Fine arrival time | Bit quality is flat over ~3 ticks on a clean pulse, so `pos` was biased (0 to +2 ticks by phase) and jittery (σ 0.88) | Exact on synthetic frames; MLAT synced with ~260 receivers live |
| Least-squares coefficients | The windowed sinc had uneven delay and gain across phases | Weak synthetic frames 1205 → 1405 |
| All phases sum to 128 | Less rounding error; still fits the overflow bound | Delay error 0.046 → 0.028 samples |
| `DATA_THRES` 80 → 65 | More messages, no extra CPU or junk tracks | +0.2% messages. Still 65 with the capped log quality, which is scaled to the old contrast; there 50, 65 and 80 give 104,924, 104,915 and 104,779 messages (RTL-SDR, 60 s) and the same 11,920 (SDRplay) |
| `UPSAMPLE_SHIFT` 5 → 4 | One more bit for weak signals; power still < 2³¹ | Results unchanged within noise |
| Mirror-symmetric upsampler (NEON, AVX2) | Phase 4−c is phase c reversed, so pairs share sums `x[k] ± x[7−k]`: half the multiplies | `upsample12` 2.48 → 1.54 ms per call |
| `decode_bits` starch kernel | Called 5 times per candidate, ~2M candidates a minute | 82 → 26 ns per call; demod 4.8 → 4.3 s |
| Adaptive gain fed | It was not called at all by the new demodulator | Same gain decisions as stock |
| Signal power capped at full scale | Clipped frames reported up to +1.1 dBFS | RSSI matches stock (mean +0.01 dB, σ 0.2 dB) |
| ARMv7 NEON: no moves out of NEON registers in the hot paths | The in-order Cortex-A53 stalls on them. `upsample12` stored each output straight to its phase row (single-lane stores, row pointers stepping on; the pattern repeats every 24 windows) instead of a scalar 5-way interleave through a buffer (since replaced by the partial transpose, below); `coherent_decode` uses the AArch64 chip method (I/Q interleaved, chip pairs folded) instead of two horizontal sums per chip | Pi 3B: `upsample12` 11.42 → 10.27 ms, `coherent_decode` 11.8 → 10.1 µs (5.5 → 4.7 at the gate); with the next row, a 20 s decode 11.95 → 11.41 s (−4.5%), same messages and aircraft. AArch64 unchanged |
| `locate_preamble` NEON: threshold test in 16-bit lanes (superseded: the 8-bit log metric has no divide, so no pre-check) | minp·(256 − T) ≥ T·(gap + 1) with the gap summed in saturating 16-bit adds can only pass wrongly, never reject wrongly; the few blocks that pass get the exact 32-bit metric, so the output is still bit-exact | At threshold 50: Pi 5 1.14 → 1.03 ms, Pi 3B 10.69 → 10.13 ms; threshold 0 (everything passes) is slower, 1.58 → 2.37 ms |
| Preamble metric without the factor 2 on `minp` (`PREAMBLE_KK`), `PEAMBLE_THRES` 50 → 28 (superseded by the 8-bit log metric, threshold 86) | Both test the same ratio `minp / (gap + 1)`, so only the threshold changes (50 ≙ 27.7); one multiply less | Candidates −7% (RTL-SDR), −9% (SDRplay); messages −0.1%, +0.07%, same aircraft; CPU −2.9%, −3.1% on the Pi 5. Threshold 24 gave the SDRplay a 26th aircraft |
| Upsampler square root within ±1 (no exact fix-ups; superseded: the 8-bit log has no square root and is exact) | Only the benchmark needed exact magnitudes | `upsample12` −10.7% on the Pi 3B (ARMv7), −6% on the Pi 5; CPU −2.8% (RTL-SDR), −3.0% (SDRplay) on the Pi 5; same aircraft and positions, messages ±1 |
| Demodulate in 32768-sample pieces (`DEMOD_BLOCK`): smaller buffers for L2, inside the demodulator | The 12 MHz data for a whole FIFO buffer was 1.3 MB; a piece's fits in L2 between upsample, preamble search and decodes. Done inside `demodulate2400x()`, as if the FIFO buffers were 32768 samples, because the FIFO itself can't shrink: the RTL-SDR, HackRF, LimeSDR and bladeRF drivers put each transfer (up to 131072 samples) into one buffer and drop what doesn't fit, and the stock demodulator would change too | Output byte-identical; CPU −4.4% (RTL-SDR), −8.4% (SDRplay) on the Pi 5 |
| 8-bit log power instead of the magnitude (`upsample12`, `locate_preamble`, `decode_bits`) | The square root (ARMv7 has no vector one) and the metric divide were the costliest steps; in logs the metric ratio is a difference. The float of P + 1 gives the log in 4 instructions; bytes halve the 12 MHz data and put 16 candidates in a NEON register. The pre-check and exact metric path go: every position gets the whole metric. Quality is capped at 32 steps per bit, or noise chips (the log of noise has a long tail) inflate weak frames' quality: twice the coherent attempts on the RTL-SDR, 8× on the SDRplay, and 3% fewer weak synthetic frames. `fineTiming` correlates magnitudes from a table, or weak frames' timestamps were ±1 tick in 4% of cases | Pi 5 demodulation −22% / −20% / −29% (RTL-SDR a / b / SDRplay 5 MHz), messages +0.6% / +0.7% / +0.1%, aircraft with 3+ messages 140 / 141 / 19 (dev 141 / 141 / 19); Pi 3B 20 s decode 11.75 → 8.96 s (−24%), messages +0.7%, aircraft 130 = 130; MLAT timestamps on synthetic frames identical to dev. Pi 3B kernels: `upsample12` 10.29 → 8.43 ms, `locate_preamble` 10.14 → 5.21 ms (any threshold), `decode_bits` 302 → 245 ns |
| ARMv7 `upsample12`: partial transpose instead of single-byte stores | With byte outputs, `vtrn.8` and `vtrn.16` on the phase registers give `[c0 c1 c2 c3]` of windows k and k + 4; `ph[4]` shifted by 8k (as 32-bit lanes) and `vtrn.32` add c4, giving each window's 5 outputs in one register (11 shuffles per 8 windows). Stored 8 bytes at a time at `5w`, overlapping, they are in tick order, and the AArch64 `vld3q_u16` split into the 6 rows is shared, replacing 40 lane stores per 8 windows. A 3-way split between registers doesn't exist (`vuzp` is 2-way), so the 248-byte stack buffer stays; it lives in L1 | Pi 3B `upsample12` 8.46 → 7.18 ms (−15%), 20 s decode 8.97 → 8.47 s (−5.6%), identical output; AArch64 unchanged |
| Coherent frequency search over ±250 kHz, in two stages | Most aircraft the coherent pass gave up on have a steady carrier 100–240 kHz off (transponders are allowed ±1 MHz); 8-bit block sums cancel at those offsets, so more bins alone can't reach them. Stage 1: 2-bit blocks, 16 wide bins 31.25 kHz apart for each 28-bit piece; stage 2: the 16 central fine bins (±30 kHz) around each piece's peak, the stronger kept. The wide bin goes into the slicing phasors, so chips are never de-rotated; regrouping is vectorised through transposed tables | Same as an exact float search over ±248 kHz. Messages +2.7% / +4.0% / +4.6% (RTL-SDR a / b, SDRplay 5 MHz), coherent rescues +26..45%, aircraft +5 / +3 / 0; demodulation CPU +7.0% / +8.6% / +2.3% on the Pi 5, +5.8% on the Pi 3B; weak synthetic frames (random ±100 kHz offsets) 1,592 → 1,710 |
| `coherent_decode` NEON rewritten for the in-order Cortex-A53 | Profiled per stage on the Pi 3B: the chip interpolation was over a third of the time, one dependent chain per chip (load, 4 multiply-accumulates, add) with a divide by 5 for its address; the searches broadcast each block before multiplying. Now the searches multiply by a register lane (`vqrdmulh` is symmetric, so the same products); chips are worked by tap set (6k mod 5 = k mod 5), coefficients in registers, 4 chips interleaved, their windows from 7 loads and `vext`, the max in the same loop; the int16 conversion narrows and transposes with `vtrn` instead of `vld4`, with only the lower clamp (nothing exceeds 2^13 − 1 after the shift). Tried and dropped: both bin vectors per pass (ARMv7 runs out of q registers: stage 1 870 → 1,260 ns), a stage-1 gate (ρ₁ separates noise poorly with 14 blocks: at no loss it keeps 88% of RTL-SDR attempts) | Bit-exact (`-V` on AArch64 and ARMv7; decoder output byte-identical). Pi 3B 12.15 → 10.81 µs full (−11%), 5.73 → 5.01 µs at the gate; Pi 5 2.23 → 2.08 µs (−7%). The full-capture CPU tables were measured before this change |
| Soft-decision repair of DF17/18 (`softRepair()`, `--no-soft-fix`; the 12-bit, 4-flip hashed search superseded by GF(2) elimination, 24 bits and 5 flips, below) | With the carrier known, `y_a > y_b` is already the best decision per bit; the noise and signal power only say how sure it is. When the CRC fails, flipping the least reliable bits finds the errors: 1–4 of the 12 weakest (`|y_a − y_b|` over the half's sum, so both halves compare; a full A/σ² log-likelihood gave 1.3% more repairs), cheapest valid DF17/18 kept, known aircraft only, marked not reliable. The same on the magnitude bits (log power contrast per bit) for frames of quality ≥ 128, for transmitters without a steady carrier. The kernel outputs the reliabilities (one store per 8 bits in NEON/AVX2). A DF pre-test (the DF bits to change must be among the weakest) and a hashed search over pairs of 2-bit sets (79 lookups instead of 793 combinations) keep the cost down. 10 bits / 3 flips, the first version, gave about two thirds of the gain. Last, assuming a DF17 from a tracked aircraft (`aprioriRepair()`): its DF and address bits set, but only where they are among the frame's 24 weakest bits (decoy and near-neighbour aircraft then never match), then the same repair on the rest. Every repair must be confident: cost ≤ 3 average bits, next-best valid repair ≥ 1 costlier. From the magnitude bits the tracked-aircraft repair flips at most 3 (`COHERENT_APRIORI_MAG_FLIPS`): with 4, one chance CRC match on RTL-SDR b gave a DF17 with a wrong altitude and position | With `--fix`, all three repairs: DF17 +8.9% / +9.5% / +38% (RTL-SDR a / b, SDRplay), global CPR positions +9.5% / +9.9% / +42% (throttled, no bad positions); demodulation CPU +5.6% (Pi 5), +5.3% (Pi 3B). Synthetic frames at 3.9 / 3.0 dB: 520 → 1,472 and 135 → 767 decoded of 3,000, none with wrong contents; `--no-soft-fix` output byte-identical to dev |
| Soft-decision repair speed-ups | Profiled on the Pi 5: the repairs cost +12% CPU, mostly finding each frame's weakest bits, the DF pre-test, recomputed costs and CRCs. Now: one frame's costs and weakest bits shared by both repairs; bit syndromes from `crc.c`'s table; the tracked-aircraft repair builds one flip table for all aircraft (an aircraft's syndrome is the frame's XOR its changed bits') and scans the aircraft before sorting, with a ceiling no weakest bit can exceed (the costs add up to at most 2 × 65536); the DF pre-test counts without stopping early (vectorised); a new starch kernel `weakest_bits`: 16-bit keys (cost × 3/8 clipped to 511, then the bit), NEON taking the minimum of 14 vectors repeatedly, generic a short sorted list. Tried and dropped: `memmove` for the list (the call costs what it saves), rebuilding the whole list per insert, a 16-bit store to mark a key taken (store-forwarding stall), plain-C repeated minimum (vectorised only on AArch64: the 32-bit build's general code has no NEON, and it was 3% slower on the Pi 3B) | Repairs' CPU 0.47 → 0.21 s on the 60 s capture (Pi 5, +12.3% → +5.6%), 0.67 → 0.43 s on the 20 s one (Pi 3B, +8.1% → +5.3%). Byte-identical output until the 9-bit keys, which change a few near-ties (3 / 4 / 0 messages on RTL-SDR a / b, SDRplay). `weakest_bits` NEON 213 / 398 ns for 12 / 24 bits against 366 / 657 generic (Cortex-A76), validated on AArch64, ARMv7 and x86 |
| Weak-bit repair of Address/Parity replies (`apRepair()`, `--no-soft-fix`) | A DF0/4/5/16/20/21 reply has no checksum of its own: its CRC is the address XOR the syndrome of any bit errors, so one bad bit gives an unknown address and the reply is dropped. If CRC ^ syndrome(bit) is in the ICAO filter for exactly one of the reply's 3 least certain bits (magnitude chip contrast, after the DF field), that bit is flipped. Only the weakest bits, because nothing else checks the result; repaired replies never add or refresh an address. Tested by agreement with the same aircraft's clean replies within 30 s; flipping the 6 strongest bits instead, as a control, matched mostly the wrong aircraft. Pairs of weak bits would add 40% more repairs at twice the error rate, so single flips only. Also required: an even spread of the bits' certainty (mean absolute deviation of their chip contrasts over the mean < 0.55); a real reply with one bad bit has one or two weak bits among confident ones, noise or overlapping replies many. On decoys this separated real from false repairs better than variance, a percentile, a count of weak bits or the bit quality | 10-minute RSP1B capture (37 dB): +15,223 replies, total messages +1.4%; the gain grows with range (about +4% of replies under 185 km, +9% beyond 300 km, +15% for aircraft with no position yet). Altitude agrees 99.3% (clean replies 99.8%), squawk 98.8% (99.9%), so about 1% of repaired replies are wrong. CPU +1.8% (whole run, Pi 5). The spread check: false decodes on decoys (alternate 10 s blocks time-reversed) 178 → 108 (RSP1B, 600 s) and 38 → 28 (RTL-SDR, 300 s), real messages −0.02%, aircraft and messages beyond 150 / 200 NM unchanged, CPU slightly lower |
| ICAO filter: refresh, and new addresses from weak 1-bit DF17 fixes (`mode_s.c`, `weakCorrection()`) | Stock adds an address only from a clean DF17, DF11 (IID 0) or DF18, so an aircraft whose frames all need a fix drops out after 60–120 s and its Address/Parity replies are lost. Now any accepted DF11/17 refreshes a listed address, and a 1-bit DF17 fix adds a new one if it passes the same test as the Address/Parity repair: the corrected bit among the frame's 3 least certain after the DF field and the frame evenly certain (`weakestBits()`, `evenlyCertain()`; the first version, among the 4 least certain bits, gave the same decoy result and 0.01% more messages) | 5-minute RTL-SDR recording: +131 messages (+0.04%), no single-message tracks; 10-minute RSP1B capture: aircraft and gaps beyond 100 NM unchanged. On the repair paths of DF17 (syndrome, coherent, magnitude, tracked-aircraft) altitude agrees 99.4–100%, as clean frames |
| Frame gate (`PEAMBLE_THRES` 64, `FRAME_THRES` 285): preamble metric + 2 × the quality of the first 56 bits at the peak, all DFs | Replaces a DF11/17/18-only rule for preambles from 70 to 85 (11.2y, 8c7ec89). Measured offline first (every candidate down to preamble 50 and quality 40 dumped with its chips, 300 s decoy capture): the combined sum beat preamble alone, quality after `bestPhase()`, counts of clean bits, contrast relative to the preamble's own level and the peak's DF bits (the DF check alone loses 2.4% of frames, as the DF is often wrong at the peak). `FRAME_THRES` trades CPU for frames through the coherent pass, which tries candidates of every DF that fail the CRC: 270 gave messages +0.6%, positions +0.7% / +1.1% at 50–100 / 100–150 NM, decoy 8, for +3.9% CPU (coherent tries +35%); 300 gave messages −0.4%, decoy 6, for −9.4%. Gating the coherent pass on the same sum loses DF17s. A NEON running sum of the quality at every position isn't worth it: `decode_bits` is 4.9% of the CPU in all, the gate about 3%, against a full 12 MHz pass | Against the DF11/17/18 rule, 5-minute Pi 4 capture: messages +0.24%, DF17 −0.1%, throttled positions the same (−0.1% / −0.1% / −0.2% / −0.2% at 0–50 / 50–100 / 100–150 / 150–200 NM), furthest aircraft 188 → 186 NM, same 110 aircraft; decoy test 11 → 7 false messages. Demodulation CPU −4.3% (Pi 5, 60 s: 3.96 → 3.79 s) |
| Soft-decision repair search by GF(2) elimination, 24 bits and up to 5 flips (`flipTableBuild()`, `flipSearch()`) | The valid repairs are the solutions of 24 linear equations over GF(2) (the frame's syndrome as the XOR of the flipped bits' syndromes). Gaussian elimination once per frame, then for each syndrome one reduction and the null space enumerated (usually 1 to 4 solutions; more than 2^6 is refused), so the cheapest valid repair and the next cheapest come out as before and the cost and margin checks are unchanged. The table search it replaces grew too fast beyond 16 bits and 4 flips. The idea is from Stream1090's erasure repair (Enrico Lorenzoni, pull request #24 to Martin Gronemann's github.com/mgrone/stream1090), rewritten here; Stream1090 has no cost or margin checks and stops at 5 flips, where its false repairs began | At 12 bits and 4 flips, byte-identical output to the table search. 24 bits and 5 flips, 10-minute RSP1B capture: +4,205 messages (+0.39%), messages beyond 150 NM +4.0%, beyond 200 NM +12%, aircraft beyond 100 / 150 NM 90 → 91, 44 → 45; decoys 108 → 110 false frames for +4,178 real; demodulation CPU unchanged within run-to-run noise (Pi 5, 42.7 → 43.2 s) |
| RTL-SDR tuner bandwidth 3 MHz (`--rtlsdr-bandwidth`, `sdr_rtlsdr.c`) | The native RTL-SDR driver never set it, so librtlsdr asks for the sample rate (2.4 MHz); the R820T driver uses its narrow mode for any request up to 2.43 MHz (1.7 + 0.35 + 0.38 MHz of its filters), about 2.33 MHz with the IF moved to about 3.0 MHz, and the 6 MHz filter above that. The narrow filter smears the 0.5 µs pulses: on the mean DF17 preamble the gap after the first pulse fills to 0.36 of its height (0.30 with the 6 MHz filter) and the second pulse peaks at 0.61 (0.66). The SoapySDR driver already defaults to 3 MHz; Stream1090 sets it too. A high-frequency boost in the upsampler taps doesn't undo the narrow filter (see Tried and dropped) | Pro Stick Plus, small antenna, 30 minutes switching every 10 s (59 cycles): dump1090x +6.9% messages (95% range +4.3 to +9.6%), +18.7% from beyond 50 NM (+10.9 to +27.1%); 1.8 MHz −2%. Stock dump1090-fa 11.1, the same way (89 cycles): +13.7% messages (+10.8 to +16.8%), +35.8% from beyond 50 NM (+24.8 to +49.7%) |
| Fall back to the stock demodulator while DEMOD_2400X is behind (live input) | When the CPU can't keep up the FIFO fills and the driver drops whole buffers, so every message in them is lost; stock decodes most of them for a third to a half of the CPU (Pi 3B 8.6 s against 24.0 s, Pi 5 2.1 against 3.8). From about 2/3 of the FIFO queued until it is down to 1/3, each buffer goes to stock, on its magnitudes (`getMagnitude()`, shared with Mode A/C and adaptive gain, made once per buffer); a switch is a gap (`MAGBUF_DISCONTINUOUS`) for the demodulator taking over, and is logged. How far behind comes from the buffer's age (its sample start time to now, less its length, in buffer lengths), so `fifo.c` is unchanged. 16 FIFO buffers instead of 12 for more slack (stock keeps 12). Not for `--ifile`: a file is read only as fast as it is demodulated, so its FIFO is always full but never drops, and tests must not fall back (`-DDEMOD_FALLBACK_TEST` allows it) | File output byte-identical to dev (default, `--modeac`, `--no-demod2400x`). Throttled 20 s on a Pi 3B core: alone, or shared with one busy loop, no fallback and the same frames; shared with two, 25% of samples on stock, 9 switches, frames −6.4%. Live on the Pi 4: no switches, 24% of a core |
| No mean level in the I/Q converters (`iqdata_conv_*`) | The converter took a square root per sample only for `mean_level`, which only the Mode A/C demodulator uses. `demodulate2400AC()` now takes level and power from the magnitudes it makes anyway (`starch_mean_power_u16()`, as the stock converters do), and only while Mode A/C is on (`--modeac`, or a client asking for it) | Converter 3.3× faster on the Pi 3B (NEON, 1.79 → 0.54 ms per 131,072 samples); demodulation CPU −5.1% (Pi 3B, 32-bit, 60 s RTL-SDR capture: 28.4 → 26.9 s). Mode S output byte-identical (RTL-SDR and RSP1B captures), `--no-demod2400x` byte-identical. Mode A/C replies 37,437 → 38,688 (RTL-SDR), 24,247 → 24,277 (RSP1B): of those gained 91% carry a code seen at least 5 times, of those lost about 70% |
| NEON upsampler: 4 windows, one phase pair per pass, no pre-allocation scheduling | 8 windows at once needs more NEON registers than ARMv7 has: on ARMv7 (half AArch64's NEON register space) the loop had 146 stack loads/stores against 17 on AArch64. Each pass now makes one pair of mirrored phases for 4 windows, each tap's sum and difference made as it is used, and GCC's scheduling before register allocation (`-fschedule-insns`) is off for `upsample12` only (`optimize` attribute): it hoists loads and brings the spills back. Either change alone is slower on one architecture; file-wide the flag makes `coh_half_neon` spill. `-mtune=cortex-a53` and ARMv8 AArch32 flags made no difference | `upsample12` per call: Pi 3B 32-bit 7.21 → 6.38 ms (−11.5%), Pi 3B 64-bit 5.16 → 4.66 ms (−9.9%), Pi 4 2.38 → 2.23 ms (−6.3%), Pi 5 1.35 → 1.30 ms (−3.8%; scheduling off alone: 1.25). Decoded output identical (RTL-SDR, RSP1B and a busier mixed capture, ARMv7 and AArch64) |
| NEON: upsampler sums shared, preamble from 3 loads, coherent argmax in NEON | Profiled on the Pi 3B (busy 5-minute capture, 64-bit): coherent search 27%, upsampler 21%, preamble search 15%. Upsampler: each tap pair's sum and difference made once per 4 windows and shared by both mirrored pairs and phase 2 (it was made again for each pair); the sums and differences of the coefficients a constant table, so the compiler reloads them from it instead of spilling them (ARMv7: 30 NEON spills in the loop instead of 41); one pointer stepped down the 6 output rows instead of 6 addresses. Preamble: 3 aligned loads per 16 positions and the shifted views by `vext`, instead of 12 overlapping loads. Coherent search: the largest of the 32 bin powers by `vmax`, then its first position, instead of a scalar scan. Tried and dropped: see "Cortex-A53 NEON timings"; also prefetching, two bit-decoder loads at once, a 16-wide skip loop, the logs after all phases (ARMv7 +42%), tap-major order. Scheduling before register allocation stays off for `upsample12` (without it, Pi 3B: 6.56 against 5.97 ms on ARMv7, 6.21 against 4.29 ms on AArch64) | Pi 3B per call, 32-bit / 64-bit: `upsample12` 6.35 → 5.97 / 4.65 → 4.29 ms, `locate_preamble` 5.27 → 4.03 / 4.27 → 3.61 ms, `coherent_decode` 12.21 → 11.86 / 9.39 → 8.66 µs; Pi 4 2.23 → 2.20 ms, 1.00 → 0.93 ms, 4.10 → 3.88 µs; Pi 5 1.19 → 1.24 ms (the out-of-order core prefers the old order), 0.50 → 0.49 ms, 2.31 → 2.22 µs, whole program unchanged (busy 60 s capture, 5.15 → 5.13 s). Busy 5-minute capture on the Pi 3B: CPU 177.9 → 167.6 s (32-bit, −5.8%), 141.6 → 130.6 s (64-bit, −7.8%), messages identical; `-V` passes on AArch64, ARMv7 and with clang |
| ARMv7 upsampler step in asm | On the Pi 3 the upsampler waited on NEON results the in-order core can't hide, and neither GCC nor clang ordered it better. One 8-window step (mirrored taps) is now generated by `sim/upsample_armv7_asm.py`: written out, then list-scheduled with costs measured on a Pi 3B (`sim/a53_timing.py`); the 5 phases put in order by `vtbl`/`vtbx` instead of 11 `vtrn` (3 cycles each); a `pld` 256 bytes ahead (load misses were 12.8% of its cycles). ARMv7 only: AArch64 keeps the C (its upsampler code unchanged). Bit-exact (`-V` on ARMv7 with GCC and clang, AArch64, x86) | Pi 3B 32-bit `upsample12` 5.975 → 4.630 ms (−22.5%); busy 5-minute capture CPU 161.9 → 154.7 s (−4.4%), output identical (GCC and clang, 32- and 64-bit). 64-bit Pi 3B, Pi 4, Pi 5 unchanged |
| ARMv7 upsampler asm: aligned loads, 3 steps | Timed alone, the asm step took 304 cycles against the 276 its scheduler expected, all of the gap in its 16 `vld2` loads (half at a 4-byte offset, which costs twice an aligned load). Each group of 4 windows now loads its samples with 2 8-byte aligned loads and makes the shifted taps with `vext`; outputs rounded to 16 bits with `vrshrn` (exact: at most 31232, checked by a `_Static_assert`); 3 steps per asm block. Costs in `sim/a53_model.py`. The input must be 8-byte aligned (FIFO buffers are; otherwise the C runs). ARMv7 only; AArch64 code unchanged. Bit-exact (`-V` on ARMv7 with GCC and clang, AArch64 with GCC and clang, x86) | Pi 3B 32-bit `upsample12` 4.63 → 4.24 ms (−8.4%; 1, 2, 6 steps a block 4.35, 4.26, 4.19 ms); busy 5-minute capture CPU 154.0 → 151.5 s (−1.6%), output identical (GCC and clang) |
| ARMv7 coherent chip filter in asm | On a Pi 3B (32-bit) the coherent half (`coh_half_neon`) was 27% of the program, and about 37% of its cycles waited on NEON results (event 0xE6), half of them in the chip filter's 4-chip loop (its loads half at a 4-byte offset). That loop, 5 steps per tap set, is now generated by `sim/coh_chips_armv7_asm.py` with the upsampler's scheduler (moved into `sim/a53_model.py`). The 4 windows of a step start 3 D registers apart, so 13 D registers hold them with no `vext`; each window's multiply-accumulates run back to back (accumulator forwarding). When the samples are 4 bytes off they are loaded aligned from 2 int16 earlier, and each window is multiplied from the 5 registers it overlaps by the taps moved 2 lanes on (I and Q stay in their lanes, so the sums are the same). Model: 58 → 43 cycles per 4 chips (aligned), 49 (4 bytes off). Also `coh_chips16_neon` splits a/b I/Q with two `vuzp` instead of four `vtrn`. ARMv7 only for the asm; AArch64 `coh_half_neon` differs only by the `vuzp`. Bit-exact (`-V` on ARMv7 with GCC and clang, AArch64 with GCC and clang, x86) | Pi 3B 32-bit `coherent_decode` 11.82 → 11.57 µs (`vuzp`) → 10.34 µs (asm), −12.6%; busy 5-minute capture CPU 151.4 → 150.8 → 146.6 s (−3.2%), output identical (GCC and clang). `vuzp` on 64-bit: `coherent_decode` −0.6% Pi 3B, −0.4% Pi 4, −2% Pi 5 |
| ARMv7 preamble search: prefetch, longer runs per row | `locate_preamble` reads the six 12 MHz rows a block at a time, so the outputs can be interleaved on store. On the Pi 3B (32-bit) about 7% of its cycles waited on loads (event 0xE7, counted with a small `perf_event_open` wrapper, as that 32-bit OS has no `perf`): the data is in L2 (just written by `upsample12`, one 32768-sample piece at a time), but six streams switching every 64 positions defeat the A53's own prefetcher. ARMv7 now uses blocks of 1024 positions (a 6 KB buffer, still in L1) and prefetches 256 bytes ahead in the row; with the longer blocks GCC also stops unrolling the loop, and its NEON stack spills fall from 72 to 32. Both are slower on AArch64 (Pi 5 +11 to +16%, Pi 4 +15 to +21% each), which keeps 64 and no prefetch: its code is unchanged. Bit-exact (`-V` on ARMv7 with GCC and clang, AArch64 with GCC and clang, x86) | Pi 3B 32-bit `locate_preamble` on a 32768-sample piece: 0.693 → 0.599 ms (−13.6%; prefetch alone −4.7%, blocks of 256 alone −10.6%, 512 0.600); load waits 6.8% → 1.2% of its cycles. Whole program, 60 s RTL-SDR recording, decoding thread: 24.56 → 23.91 s (−2.6%), output identical (GCC and clang) |
| `decode_bits`: 8 bytes at a time | The decoder calls `decode_bits` about 130,000 times a second of signal (mostly for 7 bytes, one 56-bit half), and the NEON version handled one byte per step, then moved it out of the NEON registers, which stalls an in-order core. It now takes 16 chip pairs (2 bytes) per `vld2q`, four of them per step, and three levels of pairwise adds put byte k in lane k, stored with one `vst1`; the capped contrasts add up as bytes (at most 4 × 32) before widening. The usual 7-byte call loads exactly its 112 chips (the last group a half-width load, zero-padded) and stores 7 lanes; other lengths finish with the old byte loop. For 7 bytes the quality divides by a constant, a multiply, where a variable divide is a library call on 32-bit ARM. Applies to AArch64 too (faster there as well). Bit-exact (`-V` on ARMv7 with GCC and clang, AArch64 with GCC and clang, x86) | A 7-byte call: Pi 3B 32-bit 203 → 117 ns, Pi 3B 64-bit 139 → 100 ns, Pi 4 43 → 38 ns, Pi 5 27 → 18 ns. Whole program on the Pi 3B, 60 s RTL-SDR recording, decoding thread: 32-bit 24.11 → 23.46 s (−2.7%), 64-bit 20.99 → 20.81 s (−0.9%); output identical |
| Preamble peaks as a list (`find_peaks`) | Profiled on a Pi 3B (`perf`, 60 s RTL-SDR recording, `--quiet`): the scan of the metric for peaks, 8 bytes at a time in C, was about 1.2 s on both 32-bit and 64-bit builds, the largest item outside the kernels. Only 12% of 16-byte blocks hold any position at or above the threshold (36% of 64-byte blocks; the same on RTL-SDR and RSP1B recordings), so the NEON version tests 32 positions per step and works out the peak test (`vext`-free: the neighbours are loaded one byte off) only for those that have one, as a 32-bit mask whose bits become positions. `searchFrames()` walks the list, skipping peaks inside a frame already decoded, so the frames are those of the scan. Generic keeps the 8-byte test (the Pi Zero and x86 run it). Measured with `sim/a53_model.py` and new timing tests (`vqsub` 3 cycles, `vpmax` 2, NEON to core register 1): the 32 positions with no candidate take 15.7 cycles, a dependency chain. Tried and dropped, no gain: 16-byte aligned loads with the neighbours by `vext`, prefetching 256 bytes ahead | Bit-exact (`-V` on ARMv7 and AArch64 with GCC and clang, x86). Per 32768-sample piece: Pi 3B 32-bit 376 → 137 µs, 64-bit 270 → 125 µs, Pi 5 38.8 → 13.9 µs. Whole program, decoding thread, 60 s RTL-SDR recording: Pi 3B 32-bit 19.52 → 18.65 s (−4.5%), 64-bit 17.09 → 16.56 s (−3.1%), Pi 5 4.06 → 3.96 s (−2.5%); output identical |
| Preamble noise floor (`PREAMBLE_FLOOR_MARGIN` 16), `PEAMBLE_THRES` 64 → 48, `FRAME_THRES` 285 → 270 | The gap term is a sum of logs, and the log of noise power has a long low tail: one gap sample in a deep fade pulls the sum far down and lifts the metric of noise. Every 12 MHz sample now counts as at least the median log power of the piece (every 16th sample of the first row) less 16 steps (6 dB): one `vmax` per 16-byte load, bit-exact in all three kernels (clamping the pulses too gives the same metric). Measured first offline (5 s of four recordings, peaks within 2 ticks of 1,600–9,000 known frames): at the same number of noise peaks (45,000/s, half of today's) preambles below 9 dB are found 96.0 / 99.0 / 97.3 / 97.0% of the time against 94.0 / 96.0 / 95.4 / 95.4%. With the clamp the noise peaks fall 53–69%, so both thresholds can come down. Margins 24 and threshold 56 also tried: fewer gains | Six 60 s recordings (Pi 5): messages +0.34 to +0.78%, DF17 +21 to +93 each, demodulation −2 to −6%. Pi 3B, c60 / busy2x: 32-bit 18.80 → 17.44 s (−7.2%) / 20.82 → 19.10 s (−8.3%), 64-bit 16.61 → 15.39 s (−7.3%) / 18.16 → 16.84 s (−7.3%), messages +0.46 / +0.50%. Throttled (`--fix`): 300 s RTL-SDR messages +0.47%, positions +0.17%, CPU −8.0%; 600 s RSP1B messages +0.42%, positions +0.73%, CPU −4.9%. Decoy test 9 → 8 false messages. With the clamp off (margin 255) the output is identical to before |
| Coherent clamp, and only the strongest peak tried (`COHERENT_PEAK_SPAN` 25) | The clamp at 0.9 × the mean pulse amplitude (idea from dump1090-aw by TomMuc) keeps a stronger overlapping frame from dominating. On NEON it is fused into the loops that build and read the chips, output unchanged: coherent kernel +8% instead of +15% on the Pi 3B (32-bit), slightly slower than separate loops on the Pi 5. To pay for it, the coherent pass skips a candidate with a stronger preamble peak within 25 samples at 12 MHz: 22% fewer tries. A span of 12 only breaks even (−0.6% on the Pi 3B, messages +0.74%); 50 saves more (−6.6%) but gives back more messages (+0.54% left) | Both together, 8 recordings: messages +0.70%, DF17 +1.59%, aircraft 655 → 653 (clamp alone: +0.86%, +1.78%, 655). Decode CPU, 60 s recording, Pi 3B 32-bit: −2.8% (clamp alone +2.3%) |
| No power sum in the I/Q converters (`iqdata_conv_*`) | They squared and summed every sample only for the noise figure in the statistics. `demodulate2400x()` now takes the mean power from one window of 56 samples in 64 (`windowPower()`, about 40,000 windows a minute). While the stock demodulator stands in (`demodBehind()`), `demodulate2400iq()` takes it from the magnitudes, as the stock converters do | Messages byte-identical on 4 recordings (also with `--no-demod2400x`, and with the fallback forced half of the time); noise figure within 0.1 dB. Decode CPU −0.8% (Pi 3B, 32-bit, 60 s: 17.15 → 17.02 s) |
| Adaptive gain of its own (`adaptive_noise_*()` in `adaptive.c`; `--adaptive-range` as the switch, `--target-noise-lsb`) | The stock method needs every sample's magnitude and a dynamic range target per receiver. Now: the noise is the level 5% of the `windowPower()` windows stay below (0.5 dB bins fading over 60 s), which traffic hardly moves; the gain is the lowest that brings it up to 3 LSB (8-bit receivers) or 12 LSB (12-bit): half of the extra bits lift the noise, half are headroom. It goes down a step only if the target is still reached there, from what that step was measured to be worth (measured again after an hour). No burst control: clipping costs messages of near aircraft, not range. The gain holds while the stock demodulator stands in; `--no-demod2400x` keeps the stock method | Decode CPU with adaptive gain on −6% (Pi 5: 3.94 → 3.70 s for 60 s), off unchanged; messages identical at a fixed gain. Live on an RTL-SDR: the same gain within a step or two from above and below, 1 change in 10 minutes. The 3 LSB: RTL-SDR on an outdoor antenna with a preamp, 7 gains in turn for 10 s each, 10 rounds: total messages level from 2 to 4.5 LSB; DF17 from beyond 100 NM −6% (±4) at 2 LSB, +2% (±3) at 3.3 and +4% (±3) at 4.5, against 2.5 LSB; within 50 NM −2% at 6 LSB and −3% at 8 LSB (maximum gain) |
| Coherent wide search by FFT | The first stage of the frequency search correlated each 14-block piece with 16 wide bins directly: 224 complex rotations per piece. The 16 bins are a 16-point DFT of the blocks after a half-bin rotation, so a radix-2 FFT does it with 16 + 32 rotations. It is written out in full (NEON: stages 1 and 2 on 8 and 4 lanes, a 4×4 transpose, stages 3 and 4 between registers; SSE the same with two groups per vector), and every product is rounded as in the generic version, the trivial twiddles too, so all three agree bit for bit. The peak is picked in the FFT's own order (largest power, then the lowest bin holding it), so the outputs are never put back in bin order. Also tried: an FFT for the fine stage (moves the fine grid to 3.906 kHz: −0.006% messages, 1 aircraft fewer on one recording, CPU only −0.5% more on 64-bit, nothing on 32-bit) and a phase-difference frequency estimate (−0.1 to −0.8% messages); neither kept | Wide stage per coherent try on the Pi 3B: 1.17 → 0.59 µs (32-bit), 0.97 → 0.47 µs (64-bit); whole try 6.85 → 6.09 / 5.90 → 5.24 µs (−11%). Whole program, c60 / busy2x: 32-bit 17.36 → 16.88 s (−2.8%) / 19.02 → 18.44 s (−3.0%), 64-bit 15.38 → 14.94 s (−2.8%) / 16.77 → 16.24 s (−3.1%). Rounding differs slightly from the direct search: decoded output identical on seven recordings (one try of 357,678 picked a different wide bin, with no message changed) |

### Overflow bound

Input is 12-bit (|x| ≤ 2048). Each filter output is at most
`2048·UPSAMPLE_ABS_SUM >> UPSAMPLE_SHIFT`, and the power I² + Q² must stay
below 2³¹ for signed 32-bit arithmetic, and P + 1 must stay a positive int32 for
AVX2's signed float conversion. With
`UPSAMPLE_ABS_SUM` 244 (the largest Σ|tap|, printed by `sim/ls_coeffs.py`) and
shift 4, the worst case is 1.95·10⁹. A `_Static_assert` in
`demod2400x_coeffs.h` enforces it, and the benchmark runs worst-case input.

### Bit-exactness

Generic is the reference; NEON and AVX2 must match it exactly, which
`starch-benchmark -V` checks. That means exact methods only:

* Log power in the upsampler: the integer to float conversion rounds to
  nearest in C, NEON (`vcvtq_f32_u32`) and AVX2 (`_mm256_cvtepi32_ps`) alike,
  so all versions give the same bytes. The linear mantissa is at most 0.69 of
  a step below `8·log2`; exact floor-log versions decoded no better and cost
  about as much as the square root they replaced (see "Tried and dropped").
* The preamble metric is integer sums, differences and saturations, with no
  divide. The quality is an integer sum and one exact integer division per
  call (by the number of bytes).
* No square root: the input converter gives no mean level (`mean_level`); the
  stock Mode A/C demodulator, its only user, takes level and power from the
  magnitudes instead.
* The mirror trick is exact integer arithmetic. Generic keeps the direct form.

## Tried and dropped

* **A high-frequency boost in the upsampler taps** to undo the R820T's narrow
  filter: the least-squares design (`sim/ls_coeffs.py`) with a target gain of
  1 + β(f / 1 MHz)², at gain 88 so the taps fit in int8. On 5-minute RTL-SDR
  recordings with the narrow and the 6 MHz filter, β = 0.3 and 0.6 lost 0.3–3.5%
  of messages and of messages from beyond 75 NM (β = 0 at gain 88 matched
  today's taps): the noise gain rises from 0.93 to 1.2 and 1.5, which costs more
  than the sharper pulses win. The filter has to be set in the tuner.

* **Exact floor-log mantissa** for the 8-bit log (`floor(8·log2(1 + m/32))`):
  as a `vtbl` on 5 or 4 mantissa bits, an exact quadratic
  (`(4m + ((m·(16 − m)) >> 4) + 1) >> 3`) or a 32-bit mask of 0/1
  corrections (`0x08CCCC88`, `o = (m + 2c) >> 2`); each cost about what
  dropping the square root saved (`upsample12` 1.50–1.56 ms against 1.53 ms
  with the square root, Pi 5), and decoding was the same as with the linear
  mantissa (within 45 messages a minute).
* **16-bit power for the log** (`P = SAT65535(I² + Q²) + 1`, 4-bit exponent):
  48 dB is too narrow for one fixed shift. The RTL-SDR needed it high
  (strong frames saturate), the SDRplay, 28 dB quieter, low (weak frames
  lose their resolution). The 32-bit power with a 5-bit exponent covers both.
* **Log quality without a cap**: see the 8-bit log row in "Decisions and why".
* **2.4 MHz pre-detector gate** (skip upsampling where nothing is
  happening): real frames occur at 0.75–1.25 times the mean magnitude, so a
  gate cheap enough to help misses frames.
* **Sharpened upsampler** (`coeffs.py` parameter `a`): amplifies noise more
  than it sharpens pulses; weak frames 1205 → 616 at `a = 0.1`.
* **Lower `PEAMBLE_THRES`** (old scale, with the factor 2): 50 → 40 gives +1.2% messages for +64% CPU;
  at 30, false aircraft appear. (On the log scale, 64 is used now, with the frame gate
  on the preamble and the first 56 bits together; see "Decisions and why".)
* **Upsampling only around detected preambles** (with 16-bit magnitudes): the 6-phase metric needs
  the full 12 MHz data, and a 2.4 MHz four-pulse pre-test passes 42% of
  positions (95% of 64-sample blocks); upsampling on demand for the decodes
  alone is break-even.
* **Other preamble metrics** (fewer candidates for the same messages, to
  save CPU), tried on the earlier ratio metric, before the 8-bit log. Tested
  on a 60 s RTL-SDR and a 60 s SDRplay recording:
  * Noise-floor bias in the denominator (25th percentile of the buffer):
    +0.4% messages at a third fewer candidates on both, but needs a floor
    estimate and tuning constants.
  * Sum of the 4 pulses instead of the smallest, or the second smallest:
    fewer messages at any threshold.
  * Gap sum less its largest 1 or 2 chips (stray pulses from other replies
    only add energy): up to +3.3% messages on the SDRplay, none on the
    RTL-SDR, and the detector costs ~30% more. Fewer candidates save little
    (~0.4 µs each), so no CPU gain without losing messages.
* **ARMv7 `decode_bits` with the bytes reduced together** (8 bytes narrowed
  to 8-bit lanes and summed with `vpadd`, one store): faster for long runs
  but 303 → 320 ns for the 7 bytes actually decoded.
* **ARMv7 `vtbl4` for the upsampler's 5-way interleave**: only 0.2 ms of
  the 1.37 ms the scalar interleave costs (a 4-register `vtbl` is about 8
  cycles on the Cortex-A53); storing straight to the rows replaced it, and
  with byte outputs the partial transpose replaced that.
* **Soft-decision bit flipping** (flip the weakest bits when the CRC fails):
  `--fix` already repairs any single bit, so this only helps 2-bit errors,
  at a false-decode risk. Not pursued.

## Testing

* `make test`: `cprtests` and `starch-benchmark -V`. Each kernel is checked
  against generic, including full-range worst-case input for `upsample12`
  and a 64-bit check of the generic upsampler.
* Cross-builds: ARMv7 (`ARCH=armv7l CC=arm-linux-gnueabihf-gcc
  LDFLAGS=-static`, runs natively on AArch64) and x86
  (`ARCH=x86_64 CC=x86_64-linux-gnu-gcc`, run with `qemu-x86_64 -cpu max`,
  correctness only; QEMU computes reciprocal estimates exactly, so it can't
  reproduce `-ffast-math` problems).
* Real data: stock and DEMOD_2400X on the same capture, compared message by
  message (contents, RSSI, timestamps).
* `--no-demod2400x` against upstream `dev`'s stock build: identical messages
  and 12 MHz timestamps (`--raw --mlat`) and identical statistics apart from
  the wall-clock CPR counts, for UC8, SC16 and SC16Q11 input and with
  `--modeac`.
* Sanitizers: a `-fsanitize=address,undefined` build decodes UC8, SC16 and
  SC16Q11 input in every mode (default, `--no-coherent`, `--no-demod2400x`,
  `--modeac`, adaptive gain) and runs `starch-benchmark -V` with no
  AddressSanitizer reports. UBSan reports only upstream code: `1 << df` with
  `df` 31 in `mode_s.c` and `demod_2400.c` (an `int` shift; harmless in
  practice).
* gcc and clang builds give byte-identical decoder output, timestamps
  included.
* Synthetic data: `sim/gen_timing.c`. Frames need a carrier offset: at
  exactly 0 Hz the DC filter removes part of the signal.
* Adaptive gain with `--ifile` needs a gain table; for testing, a fake R820T
  table was patched into a scratch copy of `sdr.c` (not committed).

## For reviewers

### Where to start

* `demod_2400x.c`: the demodulator (buffer handling, peak search, scoring,
  fine timing, signal level) and the hook for the coherent pass.
* `dsp/impl/demod2400x.generic.c`: the plain C reference of every kernel.
  The NEON and AVX2 files must give exactly the same results.
* `demod_2400x_coherent.c/.h` and `dsp/helpers/demod2400x_coherent.h`: the
  coherent pass, described in [COHERENT-demod2400x.md](COHERENT-demod2400x.md).

### Changes to existing upstream files

Everything is inside `#ifdef DEMOD_2400X` (or `DEMOD_2400X_COHERENT`) unless
stated.

| File | Change | Why |
|---|---|---|
| `Makefile` | Adds `-DDEMOD_2400X -DUSE_MAGNITUDE -DDEMOD_2400X_COHERENT`, the new objects, default version `11.1x` | Builds the new demodulator in |
| `dump1090.c` | Options `--no-demod2400x`, `--no-coherent` and `--no-soft-fix` (all on by default); `fifo_create()` with I/Q (16 buffers) or magnitudes (12, as upstream); `demodulate2400x()` or `demodulate2400()`; `demodBehind()`: the stock demodulator on the I/Q buffer's magnitudes while DEMOD_2400X is behind with live input | Chooses the demodulator when running; falls back instead of dropping buffers when the CPU can't keep up |
| `dump1090.h` | `Modes.demod_2400x`, `Modes.coherent`, `Modes.coherent_repair`; `MODES_MAG_BUFFERS_2400X` (16); includes `demod_2400x.h` | |
| `fifo.c/h` | Not under `#ifdef`: `fifo_create()` takes `dtype_iq`, and the buffers and overlap copy are twice as large when it is 1; `magbuf_sample()` addresses sample n (`fifo_values_per_sample` is 1 for magnitudes, as before) | The FIFO carries interleaved I/Q for DEMOD_2400X, so it (and the coherent pass) can use the phase |
| `sdr_*.c` | Not under `#ifdef`, one line each: write at `magbuf_sample(outbuf, overlap)` (the same address as before with magnitudes) | Same, for every SDR driver and `--ifile` |
| `convert.c` | I/Q converters (`convert_iq_*`, calling the `iqdata_conv_*` kernels: 12-bit signed I/Q with DC removed) beside the stock ones; `init_converter()` picks by `Modes.demod_2400x` | DC is removed once, in the converter, so the FIFO holds clean I/Q |
| `demod_2400.c` | `getMagnitude()`: the magnitudes of the I/Q buffer, made once per buffer in one array (the main loop sets `demod_magnitude` to NULL before each buffer); used by `demodulate2400AC()`, by `demodulate2400iq()` (the stock demodulator on an I/Q buffer, for the fallback) and by DEMOD_2400X's adaptive gain | Mode A/C and the fallback use the stock demodulator, which expects magnitudes; one conversion serves all three |
| `sdr_rtlsdr.c` | Not under `#ifdef`: option `--rtlsdr-bandwidth` (default 3 MHz, 0 = auto as upstream), set after the sample rate | The R820T's narrow mode, which upstream gets by default, costs messages from distant aircraft |
| `crc.c/h` | Not under `#ifdef`: `modesBitSyndrome()`, the existing single-bit syndrome table made public | The soft-decision repair XORs bit syndromes instead of recomputing CRCs |
| `stats.c/h`, `net_io.c` | Six coherent counters (`repaired`, `repaired_mag`, `repaired_known` for the soft-decision repairs); `--stats` lines and `"coherent":{...}` in `stats.json` `local`, only while the coherent pass runs; `samples_fallback` (samples demodulated by stock while DEMOD_2400X was behind), in `--stats` only | Live monitoring of the coherent pass and the fallback. Consumers that ignore unknown fields are unaffected |
| `dsp/starchgen.py` | Nine new starch functions | The kernels |
| `wisdom.*` | Kernel order for the new functions | starch picks the fastest version |
| `README.md` | A short section pointing at these documents | |

`--no-demod2400x` gives byte-identical output to upstream `dev`'s stock build
(messages and timestamps with `--raw --mlat`, for UC8, SC16 and SC16Q11 input
and with `--modeac`), and so does a build without the defines, which then
doesn't have the two options.

### Generated and derived files

* `dsp/generated/*` is produced by `python3 dsp/starchgen.py .`; review
  `dsp/starchgen.py` and `dsp/impl/*` instead.
* `dsp/helpers/demod2400x_coeffs.h` (upsampler taps) comes from
  `sim/ls_coeffs.py`; `dsp/helpers/demod2400x_coh_tables.h` (phasors) from
  `sim/coh_tables.py`.

### How to check it

* `make test`: CPR tests, and `starch-benchmark -V`, which checks every
  NEON and AVX2 kernel against generic (including worst-case input).
* Decode a recording with stock and with dump1090x and compare (see
  [Testing](#testing)); `--throttle` for positions and tracks.

### Open points

* DEMOD_2400X and the coherent pass are on by default, so that standard
  installations get the benefit without changing their configuration;
  `--no-demod2400x` gives byte-identical stock output for anyone who needs it,
  and `--no-coherent` drops the second pass. The cost is CPU: on a Pi 3B the
  default uses about 40% of one core for demodulation against 14% for stock
  (see [Raspberry Pi 3B](#raspberry-pi-3b)). A Pi 3B running it needs a
  heatsink: if it throttles to 600 MHz it needs about twice the CPU and may
  fall behind. `vcgencmd get_throttled` shows whether it has throttled (0x0 if
  never). When DEMOD_2400X falls behind with live input it hands buffers to
  the stock demodulator until it catches up, instead of dropping them.
* The default version string is `11.1x` (release 11.1 plus this work); upstream's is `unknown` (packages
  set it).
* `--dcfilter` is still not supported (as upstream), although the converters
  now remove DC anyway.
* Mode A/C (`--modeac`) with DEMOD_2400X goes through `getMagnitude()`, which
  keeps one static buffer, shared with the fallback and adaptive gain. With `--no-demod2400x` its output is identical to
  stock, and it runs clean under the sanitizers.
* Statics: `getMagnitude()`'s buffer and `demod_magnitude`, `demodBehind()`'s
  state, the coherent statistics, sample-dump
  state and `fineTiming()`'s magnitude table (filled on first use) in
  `demod_2400x.c`, and two diagnostic globals in `demod_2400x_coherent.c`.
  All are used from the demodulator thread only.
* The stock SoapySDR driver fails on an SDRplay RSP1B (the stream doesn't
  start, and the gain runs backwards); fixed here in `sdr_soapy.c`.
* Upstream code shifts `1 << df` with `df` up to 31 in `mode_s.c` and
  `demod_2400.c` (undefined for an `int`, found by UBSan); left as upstream.

## Coherent second pass

Built in with `-DDEMOD_2400X_COHERENT` (in the Makefile) and on by default;
`--no-coherent` switches it off, and the decoder is then byte-for-byte plain
DEMOD_2400X. The method, results and settings are in
[COHERENT-demod2400x.md](COHERENT-demod2400x.md); in short:

* **Why:** the normal decoder compares the power of the two chips of each bit
  and ignores the phase, so all of the noise in both chips counts against the
  decision. Correlating the chips with the carrier keeps only the noise in
  phase with it.
* **When:** only for frames that fail the CRC with a first-half quality of at
  least `COHERENT_GATE` (96), and the kernel stops early if the carrier isn't
  coherent (rho2 below `COHERENT_RHO2`, 0.6): noise, overlapping frames, and
  transmitters whose frequency or phase moves during the burst (see "What
  the carriers show" in the COHERENT doc).
* **How:** the I/Q kept in the FIFO is interpolated to complex chips at the
  position the normal decoder chose; each 56-bit half gets its own frequency
  and phase, estimated from each bit's stronger chip; then the bits are
  sliced against the carrier. The second half is decoded whatever the DF
  says. The frequency search covers ±250 kHz in two stages: 16 wide bins
  31.25 kHz apart on 2-bit blocks, for each 28-bit piece, then 16 fine bins
  4 kHz apart around each piece's peak.
* **Results** (60 s RTL-SDR capture): 84,545 → 96,370 messages (+14%), 139
  → 155 aircraft, for 3.0 → 3.8 s of demodulation on the Pi 5. Of 596,098
  attempts, 151,907 had a coherent carrier and 11,820 were rescued; rescued
  frames are timed like the others.
* **Kernel:** `coherent_decode`, a starch function with generic, NEON and
  AVX2 versions, bit-exact; 2.08 µs per full decode on the Pi 5 (0.96 µs
  when it stops at the gate), 10.8 / 5.0 µs on the Pi 3B, 1.30 / 0.61 µs
  with AVX2 on x86-64.

## Raspberry Pi 3B

A Pi 3 Model B (Rev 1.2, Cortex-A53 at 1.2 GHz) running Volumio, a 32-bit OS,
so the ARMv7 NEON kernels. A static ARMv7 build of the dev branch, decoding
the first 20 s of the Pi 4 capture (`--fix`); the messages are identical to
the Pi 5's.

| Run | Messages | Demodulation per 20 s | One core |
|---|---|---|---|
| `--no-demod2400x` (stock) | 24,345 | 2.9 s | 14% |
| `--no-coherent` | 28,126 | 6.1 s | 31% |
| default (DEMOD_2400X + coherent) | 32,025 | 8.0 s | 40% |

Kernel times on the Pi 3B (ARMv7 NEON) against the Pi 5 (AArch64 NEON):

| Kernel | Pi 3B | Pi 5 |
|---|---|---|
| `upsample12` | 7.17 ms | 1.27 ms |
| `locate_preamble` (any threshold) | 5.26 ms | 0.50 ms |
| `decode_bits` (7 bytes) | 253 ns | 26 ns |
| `coherent_decode` (full / stopped at the gate) | 10.8 / 5.0 µs | 2.08 / 0.96 µs |

So a Pi 3B can run it live, at roughly 45% of one core once USB input and
the rest are added (on the Pi 4 they add about 4 points). The upsampler and
preamble search, over half of it, cost the same whatever the traffic. Earlier
builds (square root, divide, single-byte stores) needed 63% of a core, and at
600 MHz (thermal throttling) could not keep up, so a heatsink is still
advisable. The steps that got it here are in "Decisions and why".

With throttled file input on core 3 (a test build that lets files fall back),
the 20 s of capture a:

| Core 3 shared with | Samples on stock | Switches | Frames (correct CRC) |
|---|---|---|---|
| nothing | 0 | 0 | 30,836 |
| 1 busy loop | 0 | 0 | 30,836 |
| 2 busy loops | 25% | 9 | 28,873 (−6.4%) |

So it keeps up even with half a core, and with a third it loses a few percent
of frames instead of whole buffers.

The static `dump1090` for ARMv7 needs `-lncurses`, which the cross-compiler
doesn't have; ncurses is only used by interactive mode, so the test build
linked a stub library (not committed).

## Cortex-A53 NEON timings, measured on a Pi 3B

ARM publishes no instruction timings for the Cortex-A53 (the Pi 3's core; the
A55 guide is the nearest), so they were measured with `sim/a53_timing.py` and
`sim/a53_timing.sh` (perf cycle counts, best of 3, on a 64-bit Pi OS; 32-bit
and 64-bit code gave the same figures within 0.2%). LLVM's proposed A53
scheduling model (llvm-project pull request #237525, also measured on a Pi 3)
gives most of them one cycle higher, as it counts latency differently;
rounding shifts and conversions agree, and so does the accumulator forwarding.

Cycles from an instruction to the first one that can use its result:

| Producer | Cycles |
|---|---|
| `vshll` | 1 |
| `vadd`, `vaddw` (and the like), `vshrn` | 2 |
| `vmull`, `vmlal` (the result used as an operand) | 3 |
| `vrshr`, `vrshrn` (rounding shifts) | 3 |
| `vmul.i32`, `vcvt` | 4 |
| `vld1`, `vld2` | 2 |

`vshrn` was first listed at 1: the original test's chain wasn't a true
dependency; `lat_vshrn32` (the result is part of the next one's input) gives 2.

Loads and stores take 1 cycle per 8 bytes when the address is a multiple of 8,
and twice that when it isn't: a 16-byte `vld2` 2 cycles aligned, 4 at a
4-byte offset; a 32-byte one 4 and 8. A load from a post-incremented pointer
waits about 4 cycles for the new address (`thr_vld2_postinc`).

* A `vmlal` passes its total straight to a `vmlal` on the same accumulator
  right after it (1 cycle). With 1 or 2 other instructions between them
  the second waits for the full result; with 3 or more it doesn't. So
  accumulate either straight on, or round 4 or more accumulators.
* Q-register NEON instructions issue one per cycle, and a NEON load never
  issues with NEON arithmetic: the time of a NEON loop is about its number
  of NEON instructions plus waits. A reload from the stack costs as much as
  a multiply. Integer instructions do pair with NEON.
* Two independent D-register instructions issue in one cycle (measured:
  `vadd`, `vsub`, `vadd` with `vsub`, `vorr`, `vshrn`, `vrshrn`, `vmovn`,
  `vshl`, `vmov`, `vext`, `vbsl`, `vrev`; not `vaddhn`, `vqdmlal`), but only
  if they are 4-byte aligned: in Thumb-2
  code a block that starts 2 bytes off issues one per cycle. A D with a Q
  never pairs.
* Issue cycles of the rest: `vtrn` 3 (D or Q; result after 4), `vuzp` 2,
  `vzip.8` and `vzip.16` D 1, `vzip.32` 3 (it is a `vtrn.32`), `vtbl` with
  1–2 table registers 1, with 3–4 registers 2 (result after 3), `vtbx` with
  1 register 2, with 4 registers 3; `vldm`, `vld1`, `vld2` and `vst1` 1 per
  register when 8-byte aligned. A `vcvt` doesn't hold up a following `vmull`.
* `vabs` Q 1 cycle (result after 3); `vmax` Q 1, D pairs (0.53; result after 2).
* `sim/a53_model.py` holds these figures for the asm generators, each with
  the test that measured it.

What this meant for the upsampler (all ARMv7 unless said):

* Replacing coefficients 0, ±1 and powers of two by adds, subtracts and
  shifts (decided while compiling, from the table) was slower: 0/±1 gave
  5.98 → 5.92 ms (32-bit) but 4.30 → 4.48 ms (64-bit), adding powers of two
  6.52 and 5.39 ms. Each add breaks a `vmlal` chain and waits for the
  multiply before it.
* Per-function counters (`perf record`, raw events 0xE4–0xE8) on the
  upsampler: waits for NEON results 19.5% of its cycles, load misses 3.5%,
  store and integer waits under 0.2%. The spills cost as instructions, not
  as memory traffic.
* An ARMv7 inline-asm inner step with the loads placed between the
  multiplies cut the NEON waits by a quarter but was slower overall
  (6.24 ms), as it went through memory and 4-window calls. The 8-window
  step in asm with the results in registers is what's kept (ARMv7 only,
  `sim/upsample_armv7_asm.py`): written out 5.43 ms, list-scheduled with
  the costs above 4.995 ms, the 5 phases put in order by `vtbl` instead of
  11 `vtrn` 4.78 ms, a `pld` 256 bytes ahead 4.63 ms (512 the same, 1024
  slightly slower), against 5.98 ms for the C. The scheduler's cycle
  count tracks the timings once it has the issue costs: it predicted 18
  cycles a step saved by the `vtbl` interleave, and 16 were measured.
* Timed alone (a loop on data in L1), that step took 304 cycles where the
  scheduler expected 276; timing growing prefixes of it put the whole gap in
  its loads: 16 `vld2` of 16 bytes, half of them at a 4-byte offset (twice
  the cost) and all post-incremented. Each group of 4 windows now loads its
  12 samples with 2 aligned loads and makes the shifted taps with `vext`
  (which dual issues): 274 cycles a step. The filter outputs are rounded to
  16 bits with `vrshrn` (dual issues; `vrshr` on a Q register doesn't),
  exact as they are at most 31232. 3 steps per asm block, so the C loop
  around it runs twice a block instead of 6 times. `upsample12` 4.63 →
  4.24 ms (1 step a block 4.35, 2 steps 4.26, 6 steps 4.19: 3 kept as half
  the code of 6); busy 5-minute capture CPU 154.0 → 151.5 s (−1.6%), output
  identical. The scheduler now predicts the step within 12 cycles.
* Counters on the asm step: NEON waits 28% of its cycles before the
  `vtbl` interleave and 19% after, spread evenly (no instruction over 5%);
  load misses 12.8% before the `pld`: the 512 KB input is the size of the
  Pi 3's L2.
* `-mtune=cortex-a53` changed nothing: GCC's A53 model gives every NEON
  instruction 4 cycles.

## Gotchas

* The generated starch rules don't list the headers the kernels include, so
  the Makefile makes every kernel object depend on all of `dsp/helpers/*.h`
  (any helper edit rebuilds them all). Other headers aren't covered.
* After adding a starch function or changing a wisdom file, rerun
  `python3 dsp/starchgen.py .`; the wisdom order is compiled into
  `dispatcher.c`.
* After changing the version string, run `make clean`: objects don't depend
  on the Makefile.
* starch finds `STARCH_IMPL` by regex, so implementations can't be generated
  by macros.
* The ARMv7 upsampler asm is generated: edit `sim/upsample_armv7_asm.py` (or
  the costs in `sim/a53_model.py`), then
  `python3 sim/upsample_armv7_asm.py dsp/helpers/demod2400x_upsample_armv7.h [trace.txt]`;
  trace.txt is the model's cycle-by-cycle schedule.
* The ARMv7 coherent chip filter asm likewise: `sim/coh_chips_armv7_asm.py`, run
  as `python3 sim/coh_chips_armv7_asm.py aligned dsp/helpers/demod2400x_coh_chips_armv7_aligned.h`
  and the same with `shifted`.
* Clang can't build the ARMv7 flavour as generated: `-march=armv7-a+neon-vfpv4`
  is GCC syntax. Compile `flavor.armv7a_neon_vfpv4.c` by hand with
  `-march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard` to test with clang.
* starch doesn't pass a kernel's return value to its verifier, so
  `decode_bits` returns its quality through a pointer.

## Possible next steps

* An early DF check before decoding the second half and scoring.
