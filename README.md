# Paired Edge Telemetry

Code and frozen results for joint status reporting and task offloading in vehicular edge networks using paired simulator replays.

The method uses **Qwen2.5-72B-Instruct offline** to synthesize bounded reporting and dispatch programs. A matched send/hold replay supplies measured completion and signaling differences. The selected programs execute without online LLM calls. Mobility is generated with **SUMO/TraCI** and replayed in **OMNeT++/INET/Simu5G**.

![Reported completion results](results/figures/reported/01_completion.png)

## Results

The reported view contains **five methods and 1,560 held-out episodes** across 12 scenarios, three development seeds per learned method, and ten shared test environments.

| Method | Critical on time | Ordinary on time | Telemetry IPv4 bytes/s |
| --- | ---: | ---: | ---: |
| Proposed paired synthesis | 64.25% | 68.63% | 468.11 |
| CoSMO adaptation | 49.38% | 58.14% | 751.14 |
| CoupleEvo adaptation | 62.56% | 68.33% | 1055.96 |
| Power4 control | 60.36% | 65.76% | 1435.20 |
| No-pair ablation | 62.37% | 67.21% | 644.52 |

Mean telemetry is **27.37% lower than the no-pair ablation** and **67.38% lower than Power4**. These are descriptive differences. None of the three reported contrasts met the original joint completion criterion; a general superiority claim is unsupported.

**Reporting scope:** five of six methods were selected for reporting after the campaign. The complete **1,920-episode, six-method archive**, including ReEvo, remains in [`results/archive`](results/archive). Its four-comparison Holm correction and ordinary-task bounds are retained in the five-method view. The configuration and training code preserve the full original method set; the reporting scope only filters presentation.

## Verify the downloaded results

Python 3.9+ is sufficient; this command uses only the standard library and launches no simulation:

```bash
git clone https://github.com/rtqayyum/paired-edge-telemetry.git
cd paired-edge-telemetry
python3 tools/verify_results.py
```

It checks file hashes, all 36 test-batch receipts, 1,920 unique registered rows, task conservation, telemetry ceilings, aggregate means, exported policy fingerprints, the 1,560-row reporting subset, and unchanged adjusted comparisons.

To regenerate the reported JSON and plots from the frozen measurements:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tools/export_reported_results.py
python tools/plot_results.py --scope reported
python tools/plot_results.py --scope full_campaign
python -m unittest discover -s tests -v
```

The four neural mechanism tests run only in an allocated Linux/Slurm job. They are explicitly skipped on a laptop. Plotting uses existing measurements; it does not train or evaluate a controller. Regenerated SVG/PNG byte hashes may vary with plotting-library versions; the original package manifest verifies the checked-in files.

## Repository layout

```text
src/
  controllers/       Bounded program interpreter, worker bridge, CoSMO agents
  search/            Qwen transport, grammar, search algorithms, replay evaluator
  mobility/          SUMO/TraCI movement and task generation
  network/           Study-owned OMNeT++ applications, NED topology and build scripts
configs/             Complete experiment and explicit five-method reporting scope
hpc/                 Portable Slurm stage runner, setup checks and submission planner
inputs/map/          Archived OSM road extract and SUMO network with provenance
policies/            Exported validation-selected LLM programs and fingerprints
results/
  reported/          Five-method summary and 1,560 episode measurements
  archive/           Complete campaign metrics, search records and selection receipts
  figures/           Reported and full-campaign figures in PNG/SVG
provenance/          Original confirmation, pinned model/runtime and release changes
tests/               Program, generation, recovery and neural mechanism checks
tools/               Result verification, export, plotting and model download
```

## Reproduce computation on HPC

All real inference, simulation and training require an allocated Linux **Slurm** job. See [HPC reproduction](docs/HPC.md) for installation paths, pinned versions, dry-run commands and resource requirements. The default submission command **prints** the dependency chain; only `--submit` sends jobs to Slurm. Nothing submits automatically when the repository is cloned, installed or imported.

The original stack used SUMO 1.28.0, OMNeT++ 6.4.0, INET 4.7.0, Simu5G 1.8.0, PyTorch 2.5.1 CPU, and the pinned official Qwen Q4_K_M shards. Per-job LLM requirements are 24 CPU cores and 128 GiB RAM. Exact package, model, runtime and shard identities are in [`provenance`](provenance).

## Data and reproducibility limits

- Completion denominators contain **all offered tasks**, including rejected, failed and unanswered tasks. Latency is conditional on receiving a response.
- The road map, exogenous random-seed definitions, source, selected programs, measured test outcomes, development records and original adjusted comparisons are included.
- Large raw packet traces, full machine-specific server logs, neural checkpoints, simulator installations, llama.cpp binaries and model weights are **not** stored in Git. Hashes identify the archived artifacts; the provided code can generate new runs on a configured HPC system.
- The portable release changes path configuration, removes document-building dependencies and adds standalone result verification. The controller, search, grammar, worker, mobility generator and C++ packet-model implementations are unchanged; see [`provenance/source_changes.json`](provenance/source_changes.json). Reproduction runs produce new execution records and timing calibration rather than pretending to reuse original cache identities.
- Local-path comments were removed from the converted map XML. Its canonical XML elements and attributes are unchanged; original and release checksums are recorded in [`provenance/input_changes.json`](provenance/input_changes.json).
- External methods are disclosed adaptations. Measurements concern one road region, four equal-rate FCFS servers, fixed initial radio associations, finite horizons and the specified workload/fault family.

This repository contains source code and results only. Manuscripts, TeX sources, article PDFs, drafts and preview documents are excluded.

## Attribution

See [third-party notices](NOTICE.md) for the archived OpenStreetMap data and vendored JSON header. External simulation frameworks and model weights remain subject to their upstream terms and are obtained separately. No additional license for original research code is granted by this repository unless a license is added by its owner.
