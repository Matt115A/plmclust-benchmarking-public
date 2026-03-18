#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Step:
    name: str
    cmd: Sequence[str]
    requires_all: Sequence[str] = field(default_factory=tuple)
    requires_any: Sequence[str] = field(default_factory=tuple)
    tools_all: Sequence[str] = field(default_factory=tuple)
    tools_any: Sequence[str] = field(default_factory=tuple)
    skippable_if_missing: bool = False
    long_running: bool = False


STEPS: List[Step] = [
    Step("Figure 2b", ["python", "scripts/figure2/Fig_2b_plot_cazy_tsne.py"]),
    Step("Figure 2c", ["python", "scripts/figure2/Fig_2c_plot_tsne_gh1.py"]),
    Step("Figure 2d", ["python", "scripts/figure2/Fig_2d_phylogenetic_analysis.py"], tools_all=("mafft", "FastTree")),
    Step("Figure 2e", ["python", "scripts/figure2/Fig_2e_phylogenetic_analysis.py"], tools_all=("mafft", "FastTree")),
    Step("Figure 2e KDE", ["python", "scripts/figure2/Fig_2e_plot_correlation_kde.py"]),
    Step("Figure 2f", ["python", "scripts/figure2/Fig_2f_tsne_visualization.py"]),
    Step("Figure 2g", ["python", "scripts/figure2/Fig_2g_kmeansbenchmark.py"]),
    Step("Figure 2h", ["python", "scripts/figure2/Fig_2h_sequence_similarity_analysis.py"], tools_all=("mafft",)),
    Step("Figure 2i", ["python", "scripts/figure2/Fig_2i_biophysical_signals_analysis.py"]),
    Step("Figure 3b", ["python", "scripts/figure3/fig_3b_ESM2_scoring_method_testing_high_diversity.py"], long_running=True),
    Step("Figure 3d", ["python", "scripts/figure3/fig_3d_ESM2_scoring_method_testing_low_diversity.py"], long_running=True),
    Step(
        "Figure 3e scoring",
        ["bash", "scripts/figure3/fig_3e_score_100_proteins.sh"],
        requires_all=(
            "data/figure3/3e/clinical_substitutions.csv",
            "data/figure3/3e/clinical_substitutions",
            "data/figure3/3e/selected_proteins_100.txt",
        ),
        skippable_if_missing=True,
        long_running=True,
    ),
    Step(
        "Figure 3e evaluation",
        [
            "python",
            "scripts/figure3/fig_3e_evaluate_plmclustv2_results.py",
            "--scores_folder",
            "data/figure3/3e",
            "--output_dir",
            "results/figure3/3e/evaluation",
        ],
    ),
    Step("Figure 4c", ["python", "scripts/figure4/Fig_4c_tsne_visualization.py"]),
    Step("Figure 4d sequence", ["python", "scripts/figure4/Fig_4d_sequence_similarity_analysis.py"], tools_all=("mafft",)),
    Step("Figure 4d biophysical", ["python", "scripts/figure4/Fig_4d_biophysical_signals_analysis.py"]),
    Step("Figure 4e", ["python", "scripts/figure4/Fig_4e_plot_round_zero_stability.txt"]),
    Step("Figure 4f", ["python", "scripts/figure4/Fig_4f_plot_bwx.txt"]),
    Step("Figure 4g", ["python", "scripts/figure4/Fig_4g_tsne_visualization.py"]),
    Step("Figure 4h", ["python", "scripts/figure4/Fig_4h_plot_bwx.txt"]),
    Step("Figure 4i", ["python", "scripts/figure4/Fig_4i_biophysical_signals_analysis.py"]),
    Step("Figure 4j", ["python", "scripts/figure4/Fig_4j_plot_bioreactor.txt"]),
    Step("Figure 5c", ["python", "scripts/figure5/fig_5c_tsne_visualization.py"]),
    Step("Figure 5d", ["python", "scripts/figure5/fig_5d_melting-temp.py"]),
    Step("Figure 5f 2MePy", ["python", "scripts/figure5/fig_5f_plot_2MePy.txt"]),
    Step("Figure 5f CHX/CPA", ["python", "scripts/figure5/fig_5f_plot_chxcpa.txt"]),
    Step("Figure 5g biophysical", ["python", "scripts/figure5/fig_5g_biophysical_signals_analysis.py"]),
    Step("Figure 5g jitter", ["python", "scripts/figure5/fig_5g_jitter_feature_impotance.txt"]),
    Step("Figure 5h", ["python", "scripts/figure5/fig_5h_tsne_visualization.py"]),
    Step("Figure 5i CHX/CPA", ["python", "scripts/figure5/fig_5i_it1_plot_cpachx.txt"]),
    Step("Figure 5i 2MePy", ["python", "scripts/figure5/fig_5i_it1_plot_mepy.txt"]),
    Step("Figure 5j", ["python", "scripts/figure5/fig_5j_plot_comparative_activity.py"]),
    Step("Figure 5k", ["python", "scripts/figure5/fig_5k_msa_analysis.py"], tools_any=("mafft", "muscle")),
    Step("Figure 6a model", ["python", "scripts/figure6/fig_6a_final_model_analysis.py"], long_running=True),
    Step("Figure 6a plots", ["python", "scripts/figure6/fig_6a_create_final_plots.py"]),
    Step("Figure 6b", ["python", "scripts/figure6/fig_6b_cross_model_viz_batched.py"], long_running=True),
    Step("Figure 6c", ["python", "scripts/figure6/fig_6c_ppl_comparison_protbert_fixed.py"], long_running=True),
    Step("SI Figure 2", ["python", "scripts/SIfigure2/fig_s2_plot_distances.py"]),
    Step("SI Figure 3 compare", ["python", "scripts/SIfigure3/fig_s3_compare_similarity.py"], long_running=True),
    Step("SI Figure 3 plots", ["python", "scripts/SIfigure3/fig_s3_plot_similarity_pairs.py"]),
    Step("SI Figure 4", ["python", "scripts/SIfigure4/fig_s4_melting-temp.py"]),
    Step("SI Figure 5", ["python", "scripts/SIfigure5/fig_s5_partials.py"]),
    Step("SI Figure 6", ["python", "scripts/SIfigure6/fig_s6_melting-temp.py"]),
    Step(
        "SI Figure 7",
        ["bash", "scripts/SIfigure7/fig_s7_run_final_pipeline.sh"],
        tools_all=("mafft",),
        tools_any=("iqtree", "iqtree2"),
        long_running=True,
    ),
    Step("SI Figure 8", ["python", "scripts/SIfigure8/fig_s8_similarity_grid.py"]),
    Step(
        "SI Figure 9",
        ["python", "scripts/SIfigure9/fig_s9_melting-temp.py"],
        requires_all=("data/SIfigure9/column-map.csv",),
        skippable_if_missing=True,
    ),
    Step("SI Figure 10", ["python", "scripts/SIfigure10/fig_s10_ppl_comparison_50_families.py"], long_running=True),
]


def missing_requirements(step: Step) -> List[str]:
    missing: List[str] = []

    for rel in step.requires_all:
        if not (ROOT / rel).exists():
            missing.append(f"missing input: {rel}")

    if step.requires_any:
        if not any((ROOT / rel).exists() for rel in step.requires_any):
            missing.append("missing one-of inputs: " + ", ".join(step.requires_any))

    for tool in step.tools_all:
        if shutil.which(tool) is None:
            missing.append(f"missing executable: {tool}")

    if step.tools_any:
        if not any(shutil.which(tool) is not None for tool in step.tools_any):
            missing.append("missing one-of executables: " + ", ".join(step.tools_any))

    return missing


def run_step(step: Step) -> int:
    print(f"\n=== {step.name} ===")
    print("$ " + " ".join(step.cmd))
    proc = subprocess.run(step.cmd, cwd=ROOT)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Run manuscript figure scripts end-to-end.")
    parser.add_argument("--skip-long", action="store_true", help="Skip known long-running steps.")
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on first failed step.",
    )
    parser.add_argument(
        "--strict-skips",
        action="store_true",
        help="Treat skippable missing-input/tool conditions as failures.",
    )
    args = parser.parse_args()

    successes: List[str] = []
    failures: Dict[str, str] = {}
    skips: Dict[str, str] = {}

    for step in STEPS:
        if args.skip_long and step.long_running:
            skips[step.name] = "skipped by --skip-long"
            print(f"\n=== {step.name} ===")
            print("Skipping long-running step")
            continue

        missing = missing_requirements(step)
        if missing:
            reason = "; ".join(missing)
            if step.skippable_if_missing and not args.strict_skips:
                skips[step.name] = reason
                print(f"\n=== {step.name} ===")
                print(f"Skipping: {reason}")
                continue

            failures[step.name] = reason
            print(f"\n=== {step.name} ===")
            print(f"Cannot run: {reason}")
            if args.fail_fast:
                break
            continue

        rc = run_step(step)
        if rc == 0:
            successes.append(step.name)
            continue

        failures[step.name] = f"exit code {rc}"
        if args.fail_fast:
            break

    print("\n================ Manuscript Run Summary ================")
    print(f"Succeeded: {len(successes)}")
    print(f"Skipped:   {len(skips)}")
    print(f"Failed:    {len(failures)}")

    if skips:
        print("\nSkipped steps:")
        for name, reason in skips.items():
            print(f"- {name}: {reason}")

    if failures:
        print("\nFailed steps:")
        for name, reason in failures.items():
            print(f"- {name}: {reason}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
