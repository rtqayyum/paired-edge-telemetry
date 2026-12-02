#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Build in an HPC allocation.' >&2; exit 1; }
STACK="${TPS_STACK_ROOT:?Set TPS_STACK_ROOT to the directory containing the pinned simulator installations}"
cd "$STACK/omnetpp-6.4.0"
source setenv
cd "$STACK/inet-4.7.0"
source setenv -f
cd "$STACK/simu5g-1.8.0"
source setenv -f
cd "$HERE"
opp_makemake --make-so -f --deep -o tps -O out -I. -I"$INET_ROOT/src" -I"$SIMU5G_ROOT/src" \
    -L"$INET_ROOT/src" -lINET -L"$SIMU5G_ROOT/src" -lsimu5g
make -j"${SLURM_CPUS_PER_TASK:-4}" MODE=release
