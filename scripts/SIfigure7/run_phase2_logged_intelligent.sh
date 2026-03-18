#!/usr/bin/env bash
set -euo pipefail

IN=${1:-results/gh11_bacillales.fasta}
OUTDIR=${2:-results}
PREFIX=${3:-gh11_bacillales}
LOGFILE=${4:-results/phase2_progress.log}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$(dirname "$LOGFILE")"
: > "$LOGFILE"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Starting intelligent phase 2: IN=$IN OUTDIR=$OUTDIR PREFIX=$PREFIX" | tee -a "$LOGFILE"

# `script` can be blocked in some sandboxed environments.
bash "$SCRIPT_DIR/build_gh11_tree_intelligent.sh" "$IN" "$OUTDIR" "$PREFIX" 2>&1 \
  | awk 'BEGIN{cmd="date -u +%Y-%m-%dT%H:%M:%SZ"; cmd|getline d; close(cmd); print "[" d "] Logging initialized"; fflush();}
         {cmd="date -u +%Y-%m-%dT%H:%M:%SZ"; cmd|getline d; close(cmd); print "[" d "] " $0; fflush();}' \
  | tee -a "$LOGFILE"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Intelligent phase 2 process exited" | tee -a "$LOGFILE"
