#!/usr/bin/env python3
"""
Run ML-paper-grade controls for Figure 2g.
Controls:
  2) Feature-wise shuffling (destroys structure, preserves per-feature marginals)
  3) Covariance-matched Gaussian null
  6) Subsample stability (cluster stability under data perturbation)
"""

import os
import glob
import sys
import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib.pyplot as plt

# Ensure repo root is on sys.path for module imports
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.figure2.Fig_2g_kmeansbenchmark import (
    EmbeddingCache,
    load_sequences,
    assess_clustering_reproducibility,
)


def load_embeddings_from_cache(headers, sequences, cache_dir="embeddings/esm2"):
    cache = EmbeddingCache(cache_dir=cache_dir)
    embeddings = []
    missing = 0
    for seq in sequences:
        emb = cache.get_embedding(seq)
        if emb is None:
            missing += 1
        else:
            embeddings.append(emb)
    if missing:
        raise RuntimeError(
            f"Missing {missing} embeddings in cache. Run Fig_2g_kmeansbenchmark.py first to populate cache."
        )
    return np.array(embeddings)


def feature_shuffle_embeddings(embeddings, seed=42):
    rng = np.random.default_rng(seed)
    shuffled = embeddings.copy()
    for dim in range(shuffled.shape[1]):
        rng.shuffle(shuffled[:, dim])
    return shuffled


def gaussian_cov_embeddings(embeddings, seed=42):
    rng = np.random.default_rng(seed)
    mu = embeddings.mean(axis=0)
    cov = np.cov(embeddings, rowvar=False)
    # Regularize covariance for numerical stability
    eps = 1e-6 * np.trace(cov) / cov.shape[0]
    cov_reg = cov + np.eye(cov.shape[0]) * eps
    return rng.multivariate_normal(mu, cov_reg, size=embeddings.shape[0])


def jaccard_same_cluster(labels_a, labels_b):
    n = len(labels_a)
    sim_a = np.zeros((n, n), dtype=bool)
    sim_b = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            sim_a[i, j] = labels_a[i] == labels_a[j]
            sim_b[i, j] = labels_b[i] == labels_b[j]
    intersection = np.sum(sim_a & sim_b)
    union = np.sum(sim_a | sim_b)
    return intersection / union if union > 0 else 0.0


def subsample_stability(embeddings, k_values, n_runs=10, subsample_frac=0.8, random_seeds=None):
    if random_seeds is None:
        random_seeds = list(range(42, 42 + n_runs))

    results = {
        "k_values": k_values,
        "n_runs": n_runs,
        "random_seeds": random_seeds,
        "subsample_frac": subsample_frac,
        "summary_stats": {},
    }

    n_samples = embeddings.shape[0]
    subsample_size = max(2, int(n_samples * subsample_frac))

    for k in tqdm(k_values, desc="Subsample stability - k values"):
        runs = []
        for run_idx in range(n_runs):
            seed = random_seeds[run_idx]
            rng = np.random.default_rng(seed)
            idx = rng.choice(n_samples, size=subsample_size, replace=False)
            km = KMeans(n_clusters=k, random_state=seed, n_init=10)
            labels = km.fit_predict(embeddings[idx])
            runs.append((idx, labels))

        ari_vals = []
        nmi_vals = []
        jacc_vals = []

        for i in range(n_runs):
            idx_i, labels_i = runs[i]
            for j in range(i + 1, n_runs):
                idx_j, labels_j = runs[j]
                common = np.intersect1d(idx_i, idx_j)
                if common.size < 2:
                    continue
                map_i = {idx_i[m]: m for m in range(len(idx_i))}
                map_j = {idx_j[m]: m for m in range(len(idx_j))}
                li = np.array([labels_i[map_i[x]] for x in common])
                lj = np.array([labels_j[map_j[x]] for x in common])

                ari_vals.append(adjusted_rand_score(li, lj))
                nmi_vals.append(normalized_mutual_info_score(li, lj))
                jacc_vals.append(jaccard_same_cluster(li, lj))

        if ari_vals:
            results["summary_stats"][k] = {
                "ari_mean": float(np.mean(ari_vals)),
                "ari_std": float(np.std(ari_vals)),
                "nmi_mean": float(np.mean(nmi_vals)),
                "nmi_std": float(np.std(nmi_vals)),
                "jaccard_mean": float(np.mean(jacc_vals)),
                "jaccard_std": float(np.std(jacc_vals)),
            }
        else:
            results["summary_stats"][k] = {
                "ari_mean": 0.0,
                "ari_std": 0.0,
                "nmi_mean": 0.0,
                "nmi_std": 0.0,
                "jaccard_mean": 0.0,
                "jaccard_std": 0.0,
            }

    return results


def save_summary_stats(results, out_csv, label):
    rows = []
    for k in results["k_values"]:
        stats = results["summary_stats"][k]
        rows.append({
            "k": k,
            "control": label,
            "ari_mean": stats["ari_mean"],
            "ari_std": stats["ari_std"],
            "nmi_mean": stats["nmi_mean"],
            "nmi_std": stats["nmi_std"],
            "jaccard_mean": stats["jaccard_mean"],
            "jaccard_std": stats["jaccard_std"],
        })
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def plot_stability_by_k(results, out_png, title_prefix):
    k_values = results["k_values"]
    stats = results["summary_stats"]

    ari_means = [stats[k]["ari_mean"] for k in k_values]
    ari_stds = [stats[k]["ari_std"] for k in k_values]
    nmi_means = [stats[k]["nmi_mean"] for k in k_values]
    nmi_stds = [stats[k]["nmi_std"] for k in k_values]
    jacc_means = [stats[k]["jaccard_mean"] for k in k_values]
    jacc_stds = [stats[k]["jaccard_std"] for k in k_values]

    ari_cvs = [ari_stds[i] / ari_means[i] if ari_means[i] > 0 else 0.0 for i in range(len(k_values))]
    nmi_cvs = [nmi_stds[i] / nmi_means[i] if nmi_means[i] > 0 else 0.0 for i in range(len(k_values))]

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    axes[0, 0].errorbar(k_values, ari_means, yerr=ari_stds, marker="o", capsize=5)
    axes[0, 0].set_xlabel("Number of clusters (k)")
    axes[0, 0].set_ylabel("Adjusted Rand Index (mean ± std)")
    axes[0, 0].set_title(f"{title_prefix} - ARI Stability")
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].errorbar(k_values, nmi_means, yerr=nmi_stds, marker="o", capsize=5, color="orange")
    axes[0, 1].set_xlabel("Number of clusters (k)")
    axes[0, 1].set_ylabel("Normalized Mutual Information (mean ± std)")
    axes[0, 1].set_title(f"{title_prefix} - NMI Stability")
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(k_values, ari_cvs, marker="o", label="ARI CV", color="blue")
    axes[1, 0].plot(k_values, nmi_cvs, marker="s", label="NMI CV", color="orange")
    axes[1, 0].set_xlabel("Number of clusters (k)")
    axes[1, 0].set_ylabel("Coefficient of Variation")
    axes[1, 0].set_title(f"{title_prefix} - CV Across k")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    combined = [(ari_means[i] + nmi_means[i]) / 2 for i in range(len(k_values))]
    axes[1, 1].plot(k_values, combined, marker="o", color="green", linewidth=2)
    axes[1, 1].set_xlabel("Number of clusters (k)")
    axes[1, 1].set_ylabel("Combined Stability (ARI + NMI) / 2")
    axes[1, 1].set_title(f"{title_prefix} - Combined Stability")
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()

def plot_overlay_metrics(baseline_csv, control_csvs, out_png, title_prefix="Stability Overlay"):
    baseline = pd.read_csv(baseline_csv)

    def _load(label, path):
        df = pd.read_csv(path)
        df = df.copy()
        df["label"] = label
        return df

    parts = [_load("Data", baseline_csv)]
    for label, path in control_csvs:
        parts.append(_load(label, path))

    all_df = pd.concat(parts, ignore_index=True)

    metrics = [
        ("ari_mean", "ari_std", "Adjusted Rand Index"),
        ("nmi_mean", "nmi_std", "Normalized Mutual Information"),
        ("jaccard_mean", "jaccard_std", "Jaccard Similarity"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    for ax, (mean_col, std_col, title) in zip(axes, metrics):
        for label, df in all_df.groupby("label"):
            ax.errorbar(
                df["k"],
                df[mean_col],
                yerr=df[std_col],
                marker="o",
                capsize=3,
                linewidth=2,
                label=label,
            )
        ax.set_title(title)
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Stability (mean ± std)")
    axes[0].legend()
    fig.suptitle(title_prefix)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


def run():
    target = "2g"
    start_time = datetime.datetime.now()

    fasta_paths = sorted(glob.glob(os.path.join("data", "figure2", "2g", "*.fasta")))
    if not fasta_paths:
        raise ValueError("No FASTA files found in data/figure2/2g/")

    headers, sequences = [], []
    for fp in fasta_paths:
        hdrs, seqs = load_sequences(fp)
        headers.extend(hdrs)
        sequences.extend(seqs)

    embeddings = load_embeddings_from_cache(headers, sequences)
    n_samples = embeddings.shape[0]

    k_values = list(range(2, min(21, n_samples)))
    n_runs = 10
    random_seeds = list(range(42, 42 + n_runs))

    results_dir = os.path.join("results", "figure2", "2g")
    os.makedirs(results_dir, exist_ok=True)

    # Control 2: Feature-wise shuffling
    shuffled_embeddings = feature_shuffle_embeddings(embeddings, seed=42)
    feature_shuffle_results = assess_clustering_reproducibility(
        shuffled_embeddings, k_values, n_runs=n_runs, random_seeds=random_seeds, algorithm="kmeans"
    )
    fs_csv = os.path.join(results_dir, "stability_metrics_feature_shuffle_2g.csv")
    save_summary_stats(feature_shuffle_results, fs_csv, "feature_shuffle")
    fs_png = os.path.join(results_dir, "stability_by_k_feature_shuffle_2g.png")
    plot_stability_by_k(feature_shuffle_results, fs_png, "Feature Shuffle")

    # Control 3: Covariance-matched Gaussian
    gaussian_embeddings = gaussian_cov_embeddings(embeddings, seed=42)
    gaussian_results = assess_clustering_reproducibility(
        gaussian_embeddings, k_values, n_runs=n_runs, random_seeds=random_seeds, algorithm="kmeans"
    )
    gauss_csv = os.path.join(results_dir, "stability_metrics_gaussian_cov_2g.csv")
    save_summary_stats(gaussian_results, gauss_csv, "gaussian_cov")
    gauss_png = os.path.join(results_dir, "stability_by_k_gaussian_cov_2g.png")
    plot_stability_by_k(gaussian_results, gauss_png, "Gaussian Cov")

    # Control 6: Subsample stability
    subsample_results = subsample_stability(
        embeddings, k_values, n_runs=n_runs, subsample_frac=0.8, random_seeds=random_seeds
    )
    subsample_csv = os.path.join(results_dir, "stability_metrics_subsample_2g.csv")
    save_summary_stats(subsample_results, subsample_csv, "subsample_0.8")
    subsample_png = os.path.join(results_dir, "stability_by_k_subsample_2g.png")
    plot_stability_by_k(subsample_results, subsample_png, "Subsample 0.8")

    # Write brief report
    report_path = os.path.join(results_dir, "controls_expected_report_2g.txt")
    end_time = datetime.datetime.now()
    with open(report_path, "w") as f:
        f.write("Figure 2g Expected Controls Report\n")
        f.write("=================================\n\n")
        f.write(f"Run start: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Run end:   {end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Duration:  {end_time - start_time}\n\n")
        f.write(f"Sequences: {n_samples}\n")
        f.write(f"k values: {k_values}\n")
        f.write(f"n_runs: {n_runs}\n")
        f.write(f"subsample_frac: 0.8\n\n")
        f.write("Outputs:\n")
        f.write(f"  - {fs_csv}\n")
        f.write(f"  - {gauss_csv}\n")
        f.write(f"  - {subsample_csv}\n")
        f.write(f"  - {report_path}\n")
        f.write(f"  - {fs_png}\n")
        f.write(f"  - {gauss_png}\n")
        f.write(f"  - {subsample_png}\n")

    # Overlay plot vs test data
    baseline_csv = os.path.join(results_dir, "stability_metrics_2g.csv")
    overlay_png = os.path.join(results_dir, "stability_overlay_2g.png")
    if os.path.exists(baseline_csv):
        plot_overlay_metrics(
            baseline_csv,
            [
                ("Feature Shuffle", fs_csv),
                ("Gaussian Cov", gauss_csv),
                ("Subsample 0.8", subsample_csv),
            ],
            overlay_png,
        )
    else:
        print(f"Warning: baseline metrics not found at {baseline_csv}; skipping overlay plot.")

    print("Expected controls complete.")
    print(f"Outputs saved under: {results_dir}")


if __name__ == "__main__":
    run()
