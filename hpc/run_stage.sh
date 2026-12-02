#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { printf 'Run this script through Slurm.\n' >&2; exit 1; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export TPS_HPC_ROOT="$ROOT"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$ROOT/tmp/matplotlib"
mkdir -p "$ROOT/tmp" "$ROOT/jobs" "$ROOT/logs" "$MPLCONFIGDIR"
PYTHON="${TPS_PYTHON:-$ROOT/.venv/bin/python}"
stage="${1:?Stage required}"
if [[ "$stage" == setup ]]; then
    exec "$PYTHON" hpc/setup_environment.py
fi
source hpc/worker_environment.sh
case "$stage" in
    qualify)
        "$PYTHON" -c 'import os,sys; sys.path.insert(0,"src"); from common import ROOT,save; from registration import source_hashes; save(ROOT/"jobs/qualify.json",dict(jobId=os.environ["SLURM_JOB_ID"],sources=source_hashes()))'
        bash src/network/build.sh
        "$PYTHON" -m unittest discover -s tests -v
        "$PYTHON" -u src/qualify.py
        ;;
    release) "$PYTHON" -u src/release.py ;;
    prepare) "$PYTHON" -u src/train.py --stage prepare ;;
    llm|cosmo) "$PYTHON" -u src/train.py --stage "$stage" --index "${SLURM_ARRAY_TASK_ID:?Array index required}" ;;
    freeze) "$PYTHON" -u src/confirm.py --stage freeze ;;
    test) "$PYTHON" -u src/confirm.py --stage test --index "${SLURM_ARRAY_TASK_ID:?Array index required}" ;;
    analyze) "$PYTHON" -u src/analyze.py ;;
    plots) "$PYTHON" -u src/plots.py ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
