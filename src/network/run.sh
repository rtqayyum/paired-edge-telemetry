#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Run in an HPC allocation.' >&2; exit 1; }
INI="${1:?Absolute episode INI required}"
STACK="${TPS_STACK_ROOT:?Set TPS_STACK_ROOT to the directory containing the pinned simulator installations}"
cd "$STACK/omnetpp-6.4.0"
source setenv
cd "$STACK/inet-4.7.0"
source setenv -f
cd "$STACK/simu5g-1.8.0"
source setenv -f
cd "$(dirname "$INI")"
opp_run -l "$INET_ROOT/src/INET" -l "$SIMU5G_ROOT/src/simu5g" -l "$HERE/out/gcc-release/tps" \
    -n "$HERE:$SIMU5G_ROOT/simulations:$SIMU5G_ROOT/emulation:$SIMU5G_ROOT/src:$INET_ROOT/src" \
    -u Cmdenv -f "$INI" -c Episode
