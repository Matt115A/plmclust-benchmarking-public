#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$ROOT_DIR/scripts/SIfigure7"

PYTHON_BIN="${PYTHON_BIN:-python}"
THREADS="${THREADS:-8}"
REF_SELECTOR="${REF_SELECTOR:-BsGH11}"
POOL_FASTA="${POOL_FASTA:-$ROOT_DIR/data/SIfigure7/combined_hits_bsgh11_trimmed.fasta}"
REFERENCE_FASTA="${REFERENCE_FASTA:-$ROOT_DIR/data/SIfigure7/BsGH11.fasta}"
OUTDIR="${OUTDIR:-$ROOT_DIR/results/SIfigure7}"
PREFIX="${PREFIX:-fig_s7_gh11_bacillales}"
CALIBRATIONS_CSV="${CALIBRATIONS_CSV:-$ROOT_DIR/data/SIfigure7/calibrations.single_anchor.csv}"

mkdir -p "$OUTDIR"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python executable not found in PATH: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -s "$POOL_FASTA" ]]; then
  echo "Missing pool FASTA: $POOL_FASTA" >&2
  exit 1
fi
if [[ ! -s "$REFERENCE_FASTA" ]]; then
  echo "Missing reference FASTA: $REFERENCE_FASTA" >&2
  exit 1
fi
if [[ ! -s "$CALIBRATIONS_CSV" ]]; then
  echo "Missing single-anchor calibration file: $CALIBRATIONS_CSV" >&2
  exit 1
fi

cal_rows="$(tail -n +2 "$CALIBRATIONS_CSV" | wc -l | tr -d ' ')"
if [[ "$cal_rows" != "1" ]]; then
  echo "Calibration file must contain exactly one anchor row; found $cal_rows" >&2
  exit 1
fi

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

echo "[$(ts)] Phase 1: Bacillales filtering"
"$PYTHON_BIN" "$SCRIPT_DIR/filter_bacillales.py" \
  --pool-fasta "$POOL_FASTA" \
  --reference-fasta "$REFERENCE_FASTA" \
  --output-fasta "$OUTDIR/$PREFIX.fasta" \
  --summary "$OUTDIR/phase_1_summary.md" \
  --ref-selector "$REF_SELECTOR"

echo "[$(ts)] Phase 2: alignment + tree (intelligent derep support)"
THREADS="$THREADS" PYTHON_BIN="$PYTHON_BIN" UFBoot=1000 ALRT=1000 MODEL_SELECTOR=MFP \
DEREP_THRESHOLD=0.995 UFB_MAX_ITERS=300 UFB_NSTEP=50 UFB_NSTOP=100 \
  bash "$SCRIPT_DIR/run_phase2_logged_intelligent.sh" \
  "$OUTDIR/$PREFIX.fasta" "$OUTDIR" "$PREFIX" "$OUTDIR/phase2_progress.log"

TREEFILE="$OUTDIR/$PREFIX.treefile"
if [[ ! -s "$TREEFILE" ]]; then
  echo "Expected treefile not found after phase 2: $TREEFILE" >&2
  exit 1
fi

echo "[$(ts)] Phase 3: patristic distances to reference"
"$PYTHON_BIN" "$SCRIPT_DIR/patristic_to_ref.py" \
  --treefile "$TREEFILE" \
  --ref-selector "$REF_SELECTOR" \
  --output "$OUTDIR/patristic_to_ref.csv" \
  --summary "$OUTDIR/phase_3_summary.md"

echo "[$(ts)] Phase 5: outlier QC flags"
"$PYTHON_BIN" "$SCRIPT_DIR/qc_outliers.py" \
  --treefile "$TREEFILE" \
  --output "$OUTDIR/qc_flags.csv" \
  --summary "$OUTDIR/phase_5_summary.md"

echo "[$(ts)] Phase 4: single-anchor calibration (outliers retained)"
"$PYTHON_BIN" "$SCRIPT_DIR/calibrate_times.py" \
  --treefile "$TREEFILE" \
  --patristic-csv "$OUTDIR/patristic_to_ref.csv" \
  --calibrations-csv "$CALIBRATIONS_CSV" \
  --qc-flags-csv "$OUTDIR/qc_flags.csv" \
  --use-qc-flags \
  --bootstrap 1000 \
  --seed 42 \
  --output "$OUTDIR/bacillus_time_to_ref.csv" \
  --summary "$OUTDIR/phase_4_summary.md"

echo "[$(ts)] Phase 4 sensitivity: single-anchor calibration (outliers excluded)"
"$PYTHON_BIN" "$SCRIPT_DIR/calibrate_times.py" \
  --treefile "$TREEFILE" \
  --patristic-csv "$OUTDIR/patristic_to_ref.csv" \
  --calibrations-csv "$CALIBRATIONS_CSV" \
  --qc-flags-csv "$OUTDIR/qc_flags.csv" \
  --use-qc-flags \
  --exclude-outliers \
  --bootstrap 1000 \
  --seed 42 \
  --output "$OUTDIR/bacillus_time_to_ref.no_outliers.csv" \
  --summary "$OUTDIR/phase_4_no_outliers_summary.md"

echo "[$(ts)] Phase 5 sensitivity report"
"$PYTHON_BIN" "$SCRIPT_DIR/qc_sensitivity.py" \
  --all-times "$OUTDIR/bacillus_time_to_ref.csv" \
  --filtered-times "$OUTDIR/bacillus_time_to_ref.no_outliers.csv" \
  --qc-flags "$OUTDIR/qc_flags.csv" \
  --output "$OUTDIR/qc_sensitivity.md"

echo "[$(ts)] Phase 6: directed-evolution time plot (0-10 mutations)"
"$PYTHON_BIN" "$SCRIPT_DIR/fig_s7_plot_directed_evolution_time_svg.py" \
  --treefile "$TREEFILE" \
  --reference-fasta "$REFERENCE_FASTA" \
  --calibrations-csv "$CALIBRATIONS_CSV" \
  --max-mutations 10 \
  --curve-step 0.1 \
  --bootstrap 20000 \
  --seed 42 \
  --output-csv "$OUTDIR/directed_evolution_time_curve.csv" \
  --output-svg "$OUTDIR/evolutionary_time_spanned_by_directed_evolution_of_BsGH11.svg" \
  --summary "$OUTDIR/phase_6_directed_evolution_plot_summary.md"

echo "[$(ts)] Final single-anchor pipeline completed"
echo "Results directory: $OUTDIR"
