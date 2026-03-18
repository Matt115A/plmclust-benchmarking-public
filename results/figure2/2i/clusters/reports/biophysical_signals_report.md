# Biophysical Signals Analysis Report

**Analysis Date**: 2026-02-15 18:44:55
**Total Proteins**: 1193
**Total Clusters**: 6
**Total Signals**: 24

## Multiple Hypothesis Testing Corrections

- **Original significant tests (p < 0.05)**: 24/24
- **Bonferroni significant tests (p < 0.05)**: 24/24
- **Benjamini-Hochberg significant tests (FDR < 0.05)**: 24/24

**Note**: Bonferroni correction controls Family-wise Error Rate (FWER), while Benjamini-Hochberg controls False Discovery Rate (FDR).

## Top Significant Signals

### Proline ratio
- **Category**: amino_acid_composition
- **Original p-value**: 9.03e-198
- **BH-corrected p-value**: 2.17e-196
- **Bonferroni-corrected p-value**: 2.17e-196
- **Effect size (η²)**: 0.541

### Protein aromaticity
- **Category**: thermodynamic_properties
- **Original p-value**: 9.03e-164
- **BH-corrected p-value**: 1.08e-162
- **Bonferroni-corrected p-value**: 2.17e-162
- **Effect size (η²)**: 0.476

### Hydrophilic amino acid ratio
- **Category**: amino_acid_composition
- **Original p-value**: 1.34e-151
- **BH-corrected p-value**: 1.07e-150
- **Bonferroni-corrected p-value**: 3.22e-150
- **Effect size (η²)**: 0.451

### Protein molecular weight
- **Category**: basic_properties
- **Original p-value**: 4.21e-134
- **BH-corrected p-value**: 2.52e-133
- **Bonferroni-corrected p-value**: 1.01e-132
- **Effect size (η²)**: 0.412

### Hydrophobic amino acid ratio
- **Category**: amino_acid_composition
- **Original p-value**: 1.93e-120
- **BH-corrected p-value**: 9.24e-120
- **Bonferroni-corrected p-value**: 4.62e-119
- **Effect size (η²)**: 0.380

### Protein sequence length
- **Category**: basic_properties
- **Original p-value**: 1.42e-115
- **BH-corrected p-value**: 5.66e-115
- **Bonferroni-corrected p-value**: 3.40e-114
- **Effect size (η²)**: 0.368

### Protein flexibility
- **Category**: structural_properties
- **Original p-value**: 1.22e-90
- **BH-corrected p-value**: 4.18e-90
- **Bonferroni-corrected p-value**: 2.93e-89
- **Effect size (η²)**: 0.303

### Predicted phosphorylation sites
- **Category**: sequence_patterns
- **Original p-value**: 4.64e-83
- **BH-corrected p-value**: 1.39e-82
- **Bonferroni-corrected p-value**: 1.11e-81
- **Effect size (η²)**: 0.282

### Acidic amino acid ratio
- **Category**: charge_properties
- **Original p-value**: 7.76e-82
- **BH-corrected p-value**: 2.07e-81
- **Bonferroni-corrected p-value**: 1.86e-80
- **Effect size (η²)**: 0.279

### Glycine ratio
- **Category**: amino_acid_composition
- **Original p-value**: 5.96e-79
- **BH-corrected p-value**: 1.43e-78
- **Bonferroni-corrected p-value**: 1.43e-77
- **Effect size (η²)**: 0.271


## Detailed Statistical Results

### Protein sequence length
- **Category**: basic_properties
- **ANOVA F-statistic**: 138.179
- **ANOVA p-value**: 1.42e-115
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 407.317
- **Kruskal-Wallis p-value**: 7.86e-86
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.368
- **Effect size interpretation**: Large

### Protein molecular weight
- **Category**: basic_properties
- **ANOVA F-statistic**: 166.284
- **ANOVA p-value**: 4.21e-134
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 487.565
- **Kruskal-Wallis p-value**: 3.86e-103
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.412
- **Effect size interpretation**: Large

### Protein isoelectric point
- **Category**: charge_properties
- **ANOVA F-statistic**: 56.617
- **ANOVA p-value**: 6.89e-53
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 209.494
- **Kruskal-Wallis p-value**: 2.64e-43
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.193
- **Effect size interpretation**: Large

### Protein charge at pH 7
- **Category**: charge_properties
- **ANOVA F-statistic**: 61.784
- **ANOVA p-value**: 2.47e-57
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 228.359
- **Kruskal-Wallis p-value**: 2.40e-47
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.207
- **Effect size interpretation**: Large

### Grand Average of Hydropathy
- **Category**: thermodynamic_properties
- **ANOVA F-statistic**: 74.133
- **ANOVA p-value**: 1.15e-67
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 281.965
- **Kruskal-Wallis p-value**: 7.53e-59
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.238
- **Effect size interpretation**: Large

### Protein aromaticity
- **Category**: thermodynamic_properties
- **ANOVA F-statistic**: 215.694
- **ANOVA p-value**: 9.03e-164
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 420.606
- **Kruskal-Wallis p-value**: 1.07e-88
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.476
- **Effect size interpretation**: Large

### Alpha helix fraction
- **Category**: structural_properties
- **ANOVA F-statistic**: 43.368
- **ANOVA p-value**: 3.80e-41
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 176.158
- **Kruskal-Wallis p-value**: 3.54e-36
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.154
- **Effect size interpretation**: Large

### Beta sheet fraction
- **Category**: structural_properties
- **ANOVA F-statistic**: 81.234
- **ANOVA p-value**: 1.97e-73
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 303.643
- **Kruskal-Wallis p-value**: 1.65e-63
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.255
- **Effect size interpretation**: Large

### Beta turn fraction
- **Category**: structural_properties
- **ANOVA F-statistic**: 85.131
- **ANOVA p-value**: 1.53e-76
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 285.987
- **Kruskal-Wallis p-value**: 1.03e-59
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.264
- **Effect size interpretation**: Large

### Protein flexibility
- **Category**: structural_properties
- **ANOVA F-statistic**: 103.382
- **ANOVA p-value**: 1.22e-90
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 376.514
- **Kruskal-Wallis p-value**: 3.41e-79
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.303
- **Effect size interpretation**: Large

### Protein instability index
- **Category**: thermodynamic_properties
- **ANOVA F-statistic**: 26.804
- **ANOVA p-value**: 9.63e-26
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 115.745
- **Kruskal-Wallis p-value**: 2.50e-23
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.101
- **Effect size interpretation**: Medium

### Hydrophobic amino acid ratio
- **Category**: amino_acid_composition
- **ANOVA F-statistic**: 145.368
- **ANOVA p-value**: 1.93e-120
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 425.426
- **Kruskal-Wallis p-value**: 9.80e-90
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.380
- **Effect size interpretation**: Large

### Hydrophilic amino acid ratio
- **Category**: amino_acid_composition
- **ANOVA F-statistic**: 194.735
- **ANOVA p-value**: 1.34e-151
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 453.430
- **Kruskal-Wallis p-value**: 8.94e-96
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.451
- **Effect size interpretation**: Large

### Charged amino acid ratio
- **Category**: amino_acid_composition
- **ANOVA F-statistic**: 68.275
- **ANOVA p-value**: 8.14e-63
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 255.517
- **Kruskal-Wallis p-value**: 3.60e-53
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.223
- **Effect size interpretation**: Large

### Acidic amino acid ratio
- **Category**: charge_properties
- **ANOVA F-statistic**: 91.870
- **ANOVA p-value**: 7.76e-82
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 310.982
- **Kruskal-Wallis p-value**: 4.36e-65
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.279
- **Effect size interpretation**: Large

### Basic amino acid ratio
- **Category**: charge_properties
- **ANOVA F-statistic**: 24.333
- **ANOVA p-value**: 2.24e-23
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 105.965
- **Kruskal-Wallis p-value**: 2.92e-21
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.093
- **Effect size interpretation**: Medium

### Glycine ratio
- **Category**: amino_acid_composition
- **ANOVA F-statistic**: 88.180
- **ANOVA p-value**: 5.96e-79
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 318.747
- **Kruskal-Wallis p-value**: 9.31e-67
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.271
- **Effect size interpretation**: Large

### Proline ratio
- **Category**: amino_acid_composition
- **ANOVA F-statistic**: 279.749
- **ANOVA p-value**: 9.03e-198
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 581.593
- **Kruskal-Wallis p-value**: 1.92e-123
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.541
- **Effect size interpretation**: Large

### Cysteine ratio
- **Category**: amino_acid_composition
- **ANOVA F-statistic**: 43.675
- **ANOVA p-value**: 2.01e-41
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 186.119
- **Kruskal-Wallis p-value**: 2.64e-38
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.155
- **Effect size interpretation**: Large

### Signal peptide probability
- **Category**: sequence_patterns
- **ANOVA F-statistic**: 13.901
- **ANOVA p-value**: 3.18e-13
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 72.097
- **Kruskal-Wallis p-value**: 3.75e-14
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.055
- **Effect size interpretation**: Small

### N-terminal charge
- **Category**: sequence_patterns
- **ANOVA F-statistic**: 9.975
- **ANOVA p-value**: 2.31e-09
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 54.271
- **Kruskal-Wallis p-value**: 1.84e-10
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.040
- **Effect size interpretation**: Small

### C-terminal charge
- **Category**: sequence_patterns
- **ANOVA F-statistic**: 8.914
- **ANOVA p-value**: 2.54e-08
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 35.179
- **Kruskal-Wallis p-value**: 1.39e-06
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.036
- **Effect size interpretation**: Small

### N-glycosylation sites
- **Category**: sequence_patterns
- **ANOVA F-statistic**: 70.379
- **ANOVA p-value**: 1.44e-64
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 228.869
- **Kruskal-Wallis p-value**: 1.87e-47
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.229
- **Effect size interpretation**: Large

### Predicted phosphorylation sites
- **Category**: sequence_patterns
- **ANOVA F-statistic**: 93.447
- **ANOVA p-value**: 4.64e-83
- **ANOVA significant**: True
- **Kruskal-Wallis H-statistic**: 309.561
- **Kruskal-Wallis p-value**: 8.81e-65
- **Kruskal-Wallis significant**: True
- **Effect size (η²)**: 0.282
- **Effect size interpretation**: Large
