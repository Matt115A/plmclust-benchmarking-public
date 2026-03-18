# Final Pipeline (Single Anchor)

This directory contains the finalized GH11 Bacillales dating workflow configured to use exactly one calibration anchor (`WP_117733071.1`) natively.

## Run
From repository root:

```bash
bash final_pipeline/run_final_pipeline.sh
```

## Optional overrides
- `PYTHON_BIN` (default: `.conda_envs/gh11_time/bin/python`)
- `THREADS` (default: `8`)
- `OUTDIR` (default: `results`)
- `POOL_FASTA` (default: `other_sequences_to_date/combined_hits_bsgh11_trimmed.fasta`)
- `REFERENCE_FASTA` (default: `reference_sequence/BsGH11.fasta`)
- `PREFIX` (default: `gh11_bacillales`)
- `REF_SELECTOR` (default: `BsGH11`)

## Locked calibration input
- `final_pipeline/calibrations.single_anchor.csv`

The runner enforces exactly one calibration row in this file.

## Expected key outputs (default `OUTDIR=results`)
- `results/gh11_bacillales.fasta`
- `results/gh11_bacillales.treefile`
- `results/patristic_to_ref.csv`
- `results/qc_flags.csv`
- `results/bacillus_time_to_ref.csv`
- `results/bacillus_time_to_ref.no_outliers.csv`
- `results/qc_sensitivity.md`
- `results/directed_evolution_time_curve.csv`
- `results/evolutionary_time_spanned_by_directed_evolution_of_BsGH11.svg`
- `results/phase_6_directed_evolution_plot_summary.md`
- `results/phase_1_summary.md`
- `results/phase_3_summary.md`
- `results/phase_4_summary.md`
- `results/phase_4_no_outliers_summary.md`
- `results/phase_5_summary.md`

## Methods
Full methods-style description is in:
- `final_pipeline/METHODS.md`

## Current scaling estimate for this dataset
Using:
- tree distance `Dcal(BsGH11, WP_117733071.1) = 1.995197` substitutions/site
- calibration prior `Tcal = 502.682753 +/- 150.248564` MYA

Implied scale:
- `251.946452` MYA per substitution/site
- `251,946,452` years per substitution/site
- approximate SD: `75,305,135` years per substitution/site
- approximate 95% interval: `[104,348,387, 399,544,517]` years per substitution/site

The interval above propagates calibration-time uncertainty (`Tcal_sd_Mya`) with fixed `Dcal`.

## Directed-evolution plot (0-10 added mutations)
The finalized runner now generates:
- `results/evolutionary_time_spanned_by_directed_evolution_of_BsGH11.svg`

Title:
- `Evolutionary time spanned by directed evolution of BsGH11`

Calculation:
- Let `m` be added amino-acid substitutions to `BsGH11`.
- Convert to substitutions/site with reference length `L`:
  - `d(m) = m / L`
- Single-anchor scale from calibration and tree distance:
  - `S = Tcal / Dcal` (MYA per substitutions/site)
- Time estimate:
  - `time(m) = d(m) * S`
- 95% CI:
  - sample `Tcal` from `Normal(Tcal_Mya, Tcal_sd_Mya)` (clipped positive),
  - map to `time(m)` via the same transform,
  - report 2.5% and 97.5% quantiles.

An integer-step table (`m=0..10`) is written to `results/directed_evolution_time_curve.csv`.
