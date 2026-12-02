# HPC reproduction

Frozen result verification needs no HPC access. These instructions concern **new computation**, not validation of the checked-in measurements.

## Dependencies

Install Python 3.9+, SUMO **1.28.0** with its Python tools, OMNeT++ **6.4.0**, INET **4.7.0**, and Simu5G **1.8.0**. Build the simulation frameworks according to their own documentation. Their source and binaries are not redistributed here.

The stack directory must contain `omnetpp-6.4.0/`, `inet-4.7.0/`, and `simu5g-1.8.0/`, each with its `setenv` script. Build llama.cpp at the revision recorded in `provenance/runtime.json` with its CPU `llama-server` target. The setup checker records the new compiled binary hash and verifies the source revision.

Inside a suitable allocated job, create the isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
```

Set these paths for your installation and export them into Slurm jobs:

```bash
export TPS_STACK_ROOT=/absolute/path/to/simulation-stack
export TPS_SUMO_HOME=/absolute/path/to/sumo
export TPS_LLAMA_CPP=/absolute/path/to/llama.cpp
export TPS_MODEL_DIR=/absolute/path/to/qwen-gguf-shards
```

`TPS_SUMO_HOME` must contain `bin/sumo`, `tools/randomTrips.py` and `data/proj/proj.db`. `TPS_LLAMA_CPP` must contain its Git checkout and `build/bin/llama-server`. `TPS_MODEL_DIR` must contain all twelve pinned official model shards. Existing matching weights can be reused; optional downloading is allocation-gated:

```bash
python tools/download_model.py --destination "$TPS_MODEL_DIR"
```

Shard sizes and SHA-256 values are verified against `provenance/model_manifest.json`. Downloads are large. Model inference is CPU-only and occurs offline during development, never per deployed task.

## Plan and submit a new run

Use a clean checkout for each new campaign. Archived published data live under `results/archive`, separate from fresh run outputs.

```bash
python src/design.py --materialize
python hpc/submit_campaign.py --partition YOUR_CPU_PARTITION
```

The second command is a dry run. It prints setup, qualification, registration, development-input preparation, LLM search, CoSMO training, confirmation freeze, testing, analysis and plotting dependencies. After reviewing the planned resources, explicitly submit with:

```bash
python hpc/submit_campaign.py --partition YOUR_CPU_PARTITION --submit
```

Default requirements reproduce the original ceilings:

| Stage | Tasks | CPU cores/task | RAM/task | Time ceiling |
| --- | ---: | ---: | ---: | --- |
| Qwen search | 12, up to 4 concurrent | 24 | 128 GiB | 48 h |
| CoSMO training | 36, up to 8 concurrent | 4 | 16 GiB | 12 h |
| Held-out testing | 36, up to 10 concurrent | 2 | 6 GiB | 12 h |

Scheduler partition limits and installed compiler/library details must suit your cluster. These scripts have been checked for Python/shell syntax and dependency planning; this release did not launch another compute campaign or claim that new hardware reproduces identical measured timing.

## Original versus portable execution

`src/controllers`, `src/search`, the mobility generator and packet-model sources retain the implementations used in the completed campaign. Integration changes are listed in `provenance/source_changes.json`. Fresh source/binary/environment registrations are generated before new held-out testing. The full six-method design is preserved; `configs/reporting_scope.json` only defines the separately exported five-method view. Original four-comparison adjusted statistics are never recomputed by filtering the presentation.

Large packet traces and `.pt` checkpoints from the original run are identified by hashes but not included. Archived per-episode measurements and selection metadata can be checked locally with `python tools/verify_results.py`.
