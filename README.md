# plmclust-benchmarking

This repository contains the code and data needed to reproduce the figures in an in-progress paper on PLM clustering benchmarking.

## Quickstart (fresh clone)

1. Install conda (Miniconda or Mambaforge).
2. From the repo root, run:

```bash
make plm-clust-manuscript
```

That command will:
- create/update the conda environment defined in `environment.yml`;
- install conda and pip dependencies (including model/tooling packages);
- run the manuscript pipeline orchestrator at `scripts/run_plm_clust_manuscript.py`.

## Common targets

- Full run:

```bash
make plm-clust-manuscript
```

- Faster run (skips known long-running steps):

```bash
make plm-clust-manuscript-fast
```

- Environment setup only:

```bash
make setup-conda
```

## Notes

- The orchestrator executes figure and supplementary scripts in manuscript order.
- A small number of steps are marked skippable if required inputs are not present in this repo checkout (for example Figure 3e scoring inputs and SI Figure 9 column map).
- Long-running PLM steps can take hours depending on hardware.

## Repository Layout

- `data/`: Input datasets organized by figure and sub-figure.
- `results/`: Generated outputs in the same layout and format as they appear in the paper.
- `scripts/`: Current Python scripts used to generate results. These will be migrated to Jupyter notebooks for easier, end-to-end reproducibility.
