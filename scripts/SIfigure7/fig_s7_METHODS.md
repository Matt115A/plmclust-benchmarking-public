# Finalized GH11 Bacillales Single-Anchor Pipeline

## Overview
This workflow estimates GH11 gene-lineage time to a reference sequence (`BsGH11`) for Bacillales tips using branch-length scaling on a maximum-likelihood gene tree. The finalized version is natively single-anchor: it uses exactly one calibration pair (`BsGH11` vs `WP_117733071.1`) and does not rely on multi-anchor fallback calibration sets.

This is a gene-tree dating approximation. It should not be interpreted as a species-tree divergence-time analysis.

## Inputs
- Pool GH11 FASTA: `other_sequences_to_date/combined_hits_bsgh11_trimmed.fasta`
- Reference FASTA: `reference_sequence/BsGH11.fasta`
- Locked calibration row: `final_pipeline/calibrations.single_anchor.csv`

## Core workflow
1. Phase 1 filtering (`scripts/filter_bacillales.py`)
- Retains clearly Bacillales-annotated GH11 records.
- Drops ambiguous/non-target records and very short sequences.
- Injects canonical reference sequence with ID `BsGH11`.
- Produces `results/gh11_bacillales.fasta` (default path).

2. Phase 2 alignment and tree inference (`scripts/run_phase2_logged_intelligent.sh`)
- Builds a trimmed amino-acid alignment.
- Uses the intelligent derep-support strategy:
  - support inferred on dereplicated alignment
  - final branch lengths estimated on full tip set
- Produces `results/gh11_bacillales.treefile` plus alignment/intermediate logs.

3. Phase 3 distance extraction (`scripts/patristic_to_ref.py`)
- Computes patristic distance (substitutions per site) from each tip to `BsGH11`.
- Produces `results/patristic_to_ref.csv`.

4. Phase 5 QC outlier detection (`scripts/qc_outliers.py`)
- Flags long-branch outliers based on tree structure.
- Produces `results/qc_flags.csv`.

5. Phase 4 time scaling (`scripts/calibrate_times.py`)
- Uses one fixed calibration row from `final_pipeline/calibrations.single_anchor.csv`.
- Calibration pair: `tipA=BsGH11`, `tipB=WP_117733071.1`.
- Computes `Dcal` from the inferred tree and applies scaling to each tip distance.
- Runs with and without outlier exclusion.
- Produces:
  - `results/bacillus_time_to_ref.csv`
  - `results/bacillus_time_to_ref.no_outliers.csv`
  - phase summary markdowns.

6. QC sensitivity (`scripts/qc_sensitivity.py`)
- Compares the two calibrated outputs (all tips vs outliers excluded).
- Produces `results/qc_sensitivity.md`.

7. Directed-evolution time span plot (`final_pipeline/plot_directed_evolution_time_svg.py`)
- Models the evolutionary time corresponding to adding `m` amino-acid substitutions to `BsGH11` for `m = 0..10`.
- Uses reference length `L` from `reference_sequence/BsGH11.fasta`.
- Uses the same single calibration row and tree-derived `Dcal`.
- Produces:
  - `results/directed_evolution_time_curve.csv`
  - `results/evolutionary_time_spanned_by_directed_evolution_of_BsGH11.svg`
  - `results/phase_6_directed_evolution_plot_summary.md`

## Calibration model
For each tip `i`:

- `d_i`: patristic distance from `BsGH11` to tip `i`
- `Dcal`: patristic distance between calibration tips (`BsGH11`, `WP_117733071.1`)
- `Tcal`: calibration time in MYA (fixed prior mean)

Point estimate:

`time_i = (d_i / Dcal) * Tcal`

Bootstrap uncertainty in `calibrate_times.py`:
- resamples calibration rows with replacement (single-anchor case means the same row is always selected)
- perturbs `Tcal` by Normal(`Tcal_Mya`, `Tcal_sd_Mya`) when SD is provided
- reports 2.5% and 97.5% quantiles as CI bounds.

## Directed-evolution mutation-to-time calculation (0-10 mutations)
Let `m` be added amino-acid substitutions to `BsGH11` and `L` be reference length (aa). Convert to substitutions/site:

`d(m) = m / L`

Using single-anchor scale:

`S = Tcal / Dcal`  (MYA per substitution/site)

Expected time for `m` mutations:

`time(m) = d(m) * S = (m / L) * (Tcal / Dcal)`

CI method used for the plot:
- sample `Tcal* ~ Normal(Tcal_Mya, Tcal_sd_Mya)` and clip to positive values
- transform to scale `S* = Tcal* / Dcal`
- for each `m`, compute `time*(m) = (m / L) * S*`
- use 2.5% and 97.5% quantiles of `time*(m)` as the plotted 95% CI band.

## Why this finalized version is single-anchor only
The earlier multi-prior fallback set implied strongly inconsistent substitution-rate scaling and yielded unstable, implausible MYA estimates. The finalized pipeline therefore locks calibration to one in-dataset anchor (`WP_117733071.1`) that produced coherent scaling behavior for this GH11 Bacillales dataset.

## Reproducible execution
Run from repository root:

```bash
bash final_pipeline/run_final_pipeline.sh
```

Optional environment overrides:
- `PYTHON_BIN` (default `.conda_envs/gh11_time/bin/python`)
- `THREADS` (default `8`)
- `OUTDIR` (default `results`)
- `POOL_FASTA`, `REFERENCE_FASTA`, `PREFIX`, `REF_SELECTOR`

The runner enforces that the calibration CSV contains exactly one anchor row.

## Output interpretation caveat
These MYA values are GH11 gene-lineage estimates under a branch-length scaling model. If GH11 underwent horizontal gene transfer, estimated times may reflect transfer history rather than organismal divergence time.
