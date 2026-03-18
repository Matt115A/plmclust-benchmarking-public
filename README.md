# plmclust-benchmarking

This repository contains the code and data needed to reproduce the figures in the PLM-clust manuscript.

## Quickstart, after cloning the repo

1. Install conda (Miniconda or Mambaforge).
2. From the repo root, run:

```bash
make plm-clust-manuscript
```

That command will:
- create/update a conda environment called plm-clust-manuscript;
- install conda and pip dependencies needed to reproduce the figures and data analysis in the paper;
- run the manuscript pipeline orchestrator at `scripts/run_plm_clust_manuscript.py`.

## Common targets

- Full run:

```bash
make plm-clust-manuscript
```

- Environment setup only:

```bash
make setup-conda
```

## Notes

- Long-running PLM steps can take hours depending on hardware.

## Repository Map

- `data/`: Input datasets organized by figure and sub-figure.
- `results/`: Generated outputs in the same layout and format as they appear in the paper.
- `scripts/`: Current Python scripts used to generate results.
