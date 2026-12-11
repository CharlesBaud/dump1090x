#!/bin/bash
# a53_timing.sh [binary ...]: cycles per instruction for every test of the a53_timing.py
# builds (default ub32 ub64 in this directory), best of 3 under perf stat, on core 3.
# Build: python3 a53_timing.py ub64.c 64 && gcc -O2 -static -o ub64 ub64.c
#        python3 a53_timing.py ub32.c 32 && arm-linux-gnueabihf-gcc -O2 -static \
#            -march=armv7-a+neon-vfpv4 -mfpu=neon-vfpv4 -o ub32 ub32.c
cd "$(dirname "$0")"
IT=1000000
for b in ${@:-ub32 ub64}; do
  echo "== $b"
  ./$b x | tail -n +2 | while read t n; do
    best=
    for r in 1 2 3; do
      c=$(taskset -c 3 perf stat -x, -e cycles ./$b $t $IT 2>&1 >/dev/null | grep cycles | cut -d, -f1)
      if [ -z "$best" ] || [ "$c" -lt "$best" ]; then best=$c; fi
    done
    awk -v c=$best -v n=$((IT * n)) -v t=$t 'BEGIN { printf "%-34s %6.3f cycles/instr\n", t, c / n }'
  done
done
