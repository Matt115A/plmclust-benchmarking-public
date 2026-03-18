#!/usr/bin/env bash
set -euo pipefail

IN=${1:-results/gh11_bacillales.fasta}
OUTDIR=${2:-results}
PREFIX=${3:-gh11_bacillales}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN=${PYTHON_BIN:-python}

THREADS=${THREADS:-8}
UFBoot=${UFBoot:-1000}
ALRT=${ALRT:-1000}
MODEL_SELECTOR=${MODEL_SELECTOR:-MFP}

# Intelligent-convergence controls
DEREP_THRESHOLD=${DEREP_THRESHOLD:-0.995}
DEREP_MIN_OVERLAP=${DEREP_MIN_OVERLAP:-120}
DEREP_TRIGGER_REDUCTION=${DEREP_TRIGGER_REDUCTION:-0.20}  # use derep support if >=20% sequences collapse
UFB_MAX_ITERS=${UFB_MAX_ITERS:-300}                        # cap UFBoot iterations to avoid runaway
UFB_NSTOP=${UFB_NSTOP:-100}
UFB_NSTEP=${UFB_NSTEP:-50}
PRESERVE_SELECTORS=${PRESERVE_SELECTORS:-BsGH11}

ALN="${OUTDIR}/${PREFIX}.aln.fasta"
TRIM="${OUTDIR}/${PREFIX}.aln.trim.fasta"
TREE="${OUTDIR}/${PREFIX}.treefile"
SUPPORT_REP_TREE="${OUTDIR}/${PREFIX}.support_rep.treefile"
REP_TRIM="${OUTDIR}/${PREFIX}.aln.trim.rep.fasta"
DEREP_MAP="${OUTDIR}/${PREFIX}.derep_map.csv"
DEREP_SUMMARY="${OUTDIR}/${PREFIX}.derep_summary.md"
SUMMARY="${OUTDIR}/phase_2_summary.md"

mkdir -p "$OUTDIR"

if ! command -v mafft >/dev/null 2>&1; then
  echo "mafft not found in PATH" >&2
  exit 1
fi
if ! command -v trimal >/dev/null 2>&1; then
  echo "trimal not found in PATH" >&2
  exit 1
fi
if command -v iqtree2 >/dev/null 2>&1; then
  IQTREE_BIN="iqtree2"
elif command -v iqtree >/dev/null 2>&1; then
  IQTREE_BIN="iqtree"
else
  echo "iqtree2/iqtree not found in PATH" >&2
  exit 1
fi
if [[ ! -s "$IN" ]]; then
  echo "Input FASTA missing or empty: $IN" >&2
  exit 1
fi
if [[ "$UFBoot" -gt 0 && "$UFBoot" -lt 1000 ]]; then
  echo "UFBoot must be 0 (disabled) or >=1000 for IQ-TREE ultrafast bootstrap" >&2
  exit 1
fi

START_TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

echo "[phase2] MAFFT alignment..."
mafft --thread "$THREADS" --maxiterate 1000 --localpair "$IN" > "$ALN"
echo "[phase2] trimAl automated1..."
trimal -in "$ALN" -out "$TRIM" -automated1

echo "[phase2] Dereplication diagnosis..."
"$PYTHON_BIN" "$SCRIPT_DIR/dereplicate_alignment.py" \
  --in-aln "$TRIM" \
  --out-aln "$REP_TRIM" \
  --map-csv "$DEREP_MAP" \
  --summary "$DEREP_SUMMARY" \
  --identity-threshold "$DEREP_THRESHOLD" \
  --min-overlap "$DEREP_MIN_OVERLAP" \
  --preserve "$PRESERVE_SELECTORS"

SEQ_COUNT=$(grep -c '^>' "$TRIM")
REP_COUNT=$(grep -c '^>' "$REP_TRIM")
REDUCTION=$(python - <<PY
n=$SEQ_COUNT
r=$REP_COUNT
print((n-r)/n if n else 0.0)
PY
)

USE_DEREP_SUPPORT=0
python - <<PY
reduction=float("$REDUCTION")
trigger=float("$DEREP_TRIGGER_REDUCTION")
import sys
sys.exit(0 if reduction >= trigger else 1)
PY
if [[ $? -eq 0 ]]; then
  USE_DEREP_SUPPORT=1
fi

FULL_PREFIX="${OUTDIR}/${PREFIX}.full"
REP_PREFIX="${OUTDIR}/${PREFIX}.rep_support"

if [[ "$USE_DEREP_SUPPORT" -eq 1 && "$UFBoot" -gt 0 ]]; then
  echo "[phase2] High redundancy detected; computing support on dereplicated alignment..."
  "$IQTREE_BIN" -redo \
    -s "$REP_TRIM" -m "$MODEL_SELECTOR" -T "$THREADS" \
    -B "$UFBoot" --alrt "$ALRT" --bnni \
    --nmax "$UFB_MAX_ITERS" --nstop "$UFB_NSTOP" --nstep "$UFB_NSTEP" \
    --prefix "$REP_PREFIX"

  REP_MODEL=$(awk -F': ' '/Best-fit model according to BIC:/{print $2; found=1; exit} END{if(!found) print "UNKNOWN"}' "${REP_PREFIX}.iqtree")
  if [[ "$REP_MODEL" == "UNKNOWN" || -z "$REP_MODEL" ]]; then
    echo "[phase2] WARNING: could not parse rep model; fallback to ${MODEL_SELECTOR}" >&2
    REP_MODEL="$MODEL_SELECTOR"
  fi

  echo "[phase2] Estimating full branch-length tree on all sequences with fixed model: ${REP_MODEL}"
  if [[ "$ALRT" -gt 0 ]]; then
    "$IQTREE_BIN" -redo \
      -s "$TRIM" -m "$REP_MODEL" -T "$THREADS" \
      --alrt "$ALRT" \
      --prefix "$FULL_PREFIX"
  else
    "$IQTREE_BIN" -redo \
      -s "$TRIM" -m "$REP_MODEL" -T "$THREADS" \
      --prefix "$FULL_PREFIX"
  fi

  cp "${FULL_PREFIX}.treefile" "$TREE"
  cp "${REP_PREFIX}.treefile" "$SUPPORT_REP_TREE"
  PHASE2_METHOD="intelligent_derep_support"
  MODEL="$REP_MODEL"
else
  echo "[phase2] Running standard IQ-TREE with bounded UFBoot iterations..."
  IQ_ARGS=(-redo -s "$TRIM" -m "$MODEL_SELECTOR" -T "$THREADS" --prefix "$FULL_PREFIX")
  if [[ "$UFBoot" -gt 0 ]]; then
    IQ_ARGS+=(-B "$UFBoot" --bnni --nmax "$UFB_MAX_ITERS" --nstop "$UFB_NSTOP" --nstep "$UFB_NSTEP")
  fi
  if [[ "$ALRT" -gt 0 ]]; then
    IQ_ARGS+=(--alrt "$ALRT")
  fi
  "$IQTREE_BIN" "${IQ_ARGS[@]}"
  cp "${FULL_PREFIX}.treefile" "$TREE"
  PHASE2_METHOD="standard_bounded"
  MODEL=$(awk -F': ' '/Best-fit model according to BIC:/{print $2; found=1; exit} END{if(!found) print "UNKNOWN"}' "${FULL_PREFIX}.iqtree")
fi

END_TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
ALN_LEN_BEFORE=$(awk '/^>/{if(seen) exit; seen=1; next} seen{gsub(/\r/, ""); l+=length($0)} END{print l+0}' "$ALN")
ALN_LEN_AFTER=$(awk '/^>/{if(seen) exit; seen=1; next} seen{gsub(/\r/, ""); l+=length($0)} END{print l+0}' "$TRIM")

MAFFT_VER=$(mafft --version 2>&1 | head -n 1 || true)
TRIMAL_VER=$(trimal 2>&1 | head -n 1 || true)
IQTREE_VER=$($IQTREE_BIN --version 2>&1 | head -n 1 || true)

cat > "$SUMMARY" <<EOF
# Phase 2 Summary - Alignment and ML Tree

- Start (UTC): $START_TS
- End (UTC): $END_TS
- Input FASTA: $IN
- Trimmed alignment: $TRIM
- Final treefile: $TREE
- Method: $PHASE2_METHOD
- Threads: $THREADS
- UFBoot replicates: $( [[ "$UFBoot" -gt 0 ]] && echo "$UFBoot" || echo "disabled" )
- aLRT replicates: $( [[ "$ALRT" -gt 0 ]] && echo "$ALRT" || echo "disabled" )
- Model selector request: $MODEL_SELECTOR
- Model used for final tree: $MODEL
- IQ-TREE binary used: $IQTREE_BIN

## Redundancy diagnostics
- Representative alignment: $REP_TRIM
- Representative map: $DEREP_MAP
- Derep summary: $DEREP_SUMMARY
- Full sequence count: $SEQ_COUNT
- Representative count: $REP_COUNT
- Reduction fraction: $REDUCTION
- Reduction trigger: $DEREP_TRIGGER_REDUCTION
- UFBoot max iterations: $UFB_MAX_ITERS
- UFBoot nstop: $UFB_NSTOP
- UFBoot nstep: $UFB_NSTEP
$( [[ -s "$SUPPORT_REP_TREE" ]] && echo "- Dereplicated support tree: $SUPPORT_REP_TREE" )

## Sanity checks
- Sequences retained: $SEQ_COUNT
- Alignment length before trimming: $ALN_LEN_BEFORE
- Alignment length after trimming: $ALN_LEN_AFTER

## Versions
- mafft: $MAFFT_VER
- trimal: $TRIMAL_VER
- iqtree: $IQTREE_VER
EOF

echo "Wrote ${TRIM}, ${TREE}, and ${SUMMARY}"
