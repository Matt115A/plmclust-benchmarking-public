#!/bin/bash
# Score 100 selected proteins with PLMClustV2

REFERENCE_FILE="data/figure3/3e/clinical_substitutions.csv"
DATA_FOLDER="data/figure3/3e/clinical_substitutions"
OUTPUT_FOLDER="results/figure3/3e/scores_100_proteins"
SELECTED_LIST="data/figure3/3e/selected_proteins_100.txt"
DEVICE="mps"
BATCH_SIZE=4

# Create output directory
mkdir -p "$OUTPUT_FOLDER"

echo "========================================="
echo "Scoring 100 Proteins with PLMClustV2"
echo "========================================="
echo "Started at: $(date)"
echo ""

# Count total proteins
TOTAL=$(wc -l < "$SELECTED_LIST")
echo "Total proteins to score: $TOTAL"
echo "Output folder: $OUTPUT_FOLDER"
echo "Device: $DEVICE"
echo "Estimated time: 2-3 hours"
echo ""

# Validate inputs
if [ ! -f "$REFERENCE_FILE" ]; then
    echo "Error: Reference file not found: $REFERENCE_FILE"
    exit 1
fi
if [ ! -d "$DATA_FOLDER" ]; then
    echo "Error: Data folder not found: $DATA_FOLDER"
    exit 1
fi
if [ ! -f "$SELECTED_LIST" ]; then
    echo "Error: Selected proteins list not found: $SELECTED_LIST"
    exit 1
fi

# Process each protein
START_TIME=$(date +%s)
COUNTER=0
FAILED=0
while IFS= read -r PROTEIN_ID; do
    COUNTER=$((COUNTER + 1))
    
    echo "[$COUNTER/$TOTAL] Processing: $PROTEIN_ID"
    
    # Find the index of this protein in the reference file
    DMS_INDEX=$(awk -F',' -v protein="$PROTEIN_ID" '$1 == protein {print NR-2; exit}' "$REFERENCE_FILE")
    
    if [ -z "$DMS_INDEX" ]; then
        echo "  ✗ Error: Could not find $PROTEIN_ID in reference file"
        FAILED=$((FAILED + 1))
        continue
    fi
    
    # Score this protein (suppress detailed output, show only summary)
    python scripts/figure3/fig_3e_compute_fitness.py \
        --DMS_reference_file_path "$REFERENCE_FILE" \
        --DMS_data_folder "$DATA_FOLDER" \
        --DMS_index $DMS_INDEX \
        --output_scores_folder "$OUTPUT_FOLDER" \
        --device "$DEVICE" \
        --batch_size $BATCH_SIZE 2>&1 | grep -E "(Processing|Loaded|Score statistics|Saved scores)"
    
    if [ $? -eq 0 ]; then
        echo "  ✓ Successfully scored $PROTEIN_ID"
    else
        echo "  ✗ Failed to score $PROTEIN_ID"
        FAILED=$((FAILED + 1))
    fi
    
    # Show progress every 10 proteins
    if [ $((COUNTER % 10)) -eq 0 ]; then
        ELAPSED=$(($(date +%s) - START_TIME))
        PER_PROTEIN=$((ELAPSED / COUNTER))
        REMAINING=$(((TOTAL - COUNTER) * PER_PROTEIN))
        echo ""
        echo "  Progress: $COUNTER/$TOTAL completed ($(($COUNTER * 100 / TOTAL))%)"
        echo "  Time elapsed: $((ELAPSED / 60))m $((ELAPSED % 60))s"
        echo "  Est. remaining: $((REMAINING / 60))m $((REMAINING % 60))s"
        echo "  Failed: $FAILED"
        echo ""
    fi
    
done < "$SELECTED_LIST"

echo "========================================="
echo "Scoring Complete!"
echo "========================================="
echo "Finished at: $(date)"
echo "Total proteins processed: $COUNTER"
echo "Successfully scored: $((COUNTER - FAILED))"
echo "Failed: $FAILED"
echo "Results saved to: $OUTPUT_FOLDER"
