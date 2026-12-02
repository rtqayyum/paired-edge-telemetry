# Registered telemetry and dispatch results

Audit: PASS. Complete fixed matrix: 1920 physical held-out episodes. All methods are reported.

| Method | Critical completion | Ordinary completion | Telemetry IP bytes/s | Response coverage |
| --- | ---: | ---: | ---: | ---: |
| proposed_paired_evidence | 64.254% | 68.633% | 468.11 | 93.517% |
| cosmo2026 | 49.382% | 58.140% | 751.14 | 94.182% |
| reevo2024 | 69.293% | 77.461% | 1514.93 | 94.455% |
| coupleevo2026 | 62.561% | 68.334% | 1055.96 | 93.896% |
| power4_control | 60.359% | 65.765% | 1435.20 | 93.591% |
| proposed_without_paired_evidence | 62.369% | 67.213% | 644.52 | 93.526% |

Latency is conditional on a response and must be read alongside coverage. The JSON summary reports the mean of responding-run means and the mean of per-run p95 values; these are not pooled latency quantiles.

Primary comparisons use the prespecified paired bootstrap and Holm adjustment. Ordinary-service guard uses simultaneous lower bounds.

- Proposed minus cosmo2026: critical difference +14.872 percentage points; adjusted p=0.13919; joint improvement criteria met: False.
- Proposed minus reevo2024: critical difference -5.039 percentage points; adjusted p=0.13919; joint improvement criteria met: False.
- Proposed minus coupleevo2026: critical difference +1.693 percentage points; adjusted p=0.87391; joint improvement criteria met: False.
- Proposed minus proposed_without_paired_evidence: critical difference +1.885 percentage points; adjusted p=0.87391; joint improvement criteria met: False.

Identical executable policy fingerprints occur across method labels. These aliases do not establish a distinct LLM policy contribution.

Results apply to the registered simulated conditions. Original-paper numbers are literature context and are not mixed with these measurements.
