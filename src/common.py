"""Study-owned paths, identity, atomic artifacts and HPC execution boundary."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parents[1]
LEGACY = Path(os.environ.get('TPS_ASSETS_ROOT', str(ROOT/'external')))


def config():
    return json.loads((ROOT/'configs/experiment.json').read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def require_hpc():
    if platform.system() != 'Linux' or not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run computation in an allocated HPC Slurm job; never on the Mac or login node')
    if ROOT != Path(os.environ.get('TPS_HPC_ROOT', str(ROOT))).resolve():
        raise RuntimeError('The executing source tree is not the isolated HPC study root')


def load_environment():
    environment = json.loads((ROOT/'results/setup/environment.json').read_text())
    if environment['status'] != 'ENVIRONMENT_VERIFIED':
        raise RuntimeError('The study environment has not passed setup')
    return environment
