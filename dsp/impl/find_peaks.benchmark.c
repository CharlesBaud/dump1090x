// Part of dump1090, a Mode S message decoder for RTLSDR devices.
//
// find_peaks.benchmark.c: starch benchmark for find_peaks. Every implementation is
// checked to be bit-exact against the plain C version (generic_generic) before it is
// timed.
//
// This file is free software: you may copy, redistribute and/or modify it
// under the terms of the GNU General Public License as published by the
// Free Software Foundation, either version 2 of the License, or (at your
// option) any later version.

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#define FP_BENCH_LEN    163840          // one 32768-sample piece: 5 metric positions per sample
#define FP_BENCH_POISON 0xA5

// A metric like the decoder's: zero below the threshold (64), with about 1.6% of the
// positions in short runs above it (the decoder's figure), plateaus and saturated
// values. With 'noise', values below the threshold too, as the kernel mustn't assume
// they are zero
static void find_peaks_make(uint8_t *m, unsigned len, unsigned seed, int noise)
{
    srand(seed);
    memset(m, 0, len);
    for (unsigned i = 1; i + 8 < len; i++) {
        if (noise)
            m[i] = (uint8_t) (rand() % 64);
        if (rand() % 1000 < 4) {
            const unsigned w = 1 + (unsigned) rand() % 7;
            const unsigned top = 64 + (unsigned) rand() % 192;
            for (unsigned k = 0; k < w; k++)
                m[i + k] = (uint8_t) (top - (unsigned) rand() % 24 * (k != w / 2));
            if (rand() % 4 == 0)
                m[i + w] = m[i + w - 1];        // a plateau
            i += w;
        }
    }
    m[100] = m[101] = 255;
    m[200] = 63; m[201] = 64; m[202] = 63;     // just at the threshold
    m[300] = 64; m[301] = 64; m[302] = 0;      // plateau: only its last position
}

void STARCH_BENCHMARK(find_peaks) (void)
{
    uint8_t *m = malloc(FP_BENCH_LEN);
    uint32_t *pos = malloc((FP_BENCH_LEN / 2 + 1) * sizeof(*pos));
    unsigned count;

    if (m && pos) {
        memset(pos, FP_BENCH_POISON, (FP_BENCH_LEN / 2 + 1) * sizeof(*pos));
        memset(&count, FP_BENCH_POISON, sizeof(count));
        for (unsigned seed = 1; seed <= 2; ++seed) {
            find_peaks_make(m, FP_BENCH_LEN, seed, 0);
            STARCH_BENCHMARK_RUN( find_peaks, m, 1, FP_BENCH_LEN - 2, 64, pos, &count );
            STARCH_BENCHMARK_RUN( find_peaks, m, 37, FP_BENCH_LEN - 21, 64, pos, &count );   // odd ends
            find_peaks_make(m, FP_BENCH_LEN, seed, 1);
            STARCH_BENCHMARK_RUN( find_peaks, m, 1, FP_BENCH_LEN - 2, 64, pos, &count );
            STARCH_BENCHMARK_RUN( find_peaks, m, 5, FP_BENCH_LEN - 2, 1, pos, &count );
            STARCH_BENCHMARK_RUN( find_peaks, m, 1, FP_BENCH_LEN - 9, 128, pos, &count );
            STARCH_BENCHMARK_RUN( find_peaks, m, 1000, 1030, 64, pos, &count );            // shorter than a step
        }
    }
    free(m);
    free(pos);
}

bool STARCH_BENCHMARK_VERIFY(find_peaks) (const uint8_t *metric, unsigned from, unsigned to, unsigned thres,
                                          uint32_t *pos, unsigned *count)
{
    const unsigned max = (to - from) / 2 + 1;
    uint32_t *ref = malloc(max * sizeof(*ref));
    unsigned ref_count;
    bool okay = true;

    if (!ref)
        return false;
    starch_find_peaks_generic_generic(metric, from, to, thres, ref, &ref_count);

    // The reference itself, against the definition, position by position
    unsigned j = 0;
    for (unsigned p = from; p <= to && okay; p++) {
        const unsigned c = metric[p];
        if (c >= thres && c >= metric[p - 1] && c > metric[p + 1]) {
            if (j >= ref_count || ref[j] != p) {
                fprintf(stderr, "reference check failed: peak at %u\n", p);
                okay = false;
            }
            j++;
        }
    }
    if (okay && j != ref_count) {
        fprintf(stderr, "reference check failed: count %u, %u peaks\n", ref_count, j);
        okay = false;
    }

    if (*count != ref_count) {
        fprintf(stderr, "verification failed: count %u, expected %u\n", *count, ref_count);
        okay = false;
    }
    for (j = 0; j < ref_count && okay; ++j) {
        if (pos[j] != ref[j]) {
            fprintf(stderr, "verification failed: entry %u: %u, expected %u\n", j, pos[j], ref[j]);
            okay = false;
        }
    }

    free(ref);
    memset(pos, FP_BENCH_POISON, max * sizeof(*pos));
    memset(count, FP_BENCH_POISON, sizeof(*count));
    return okay;
}
