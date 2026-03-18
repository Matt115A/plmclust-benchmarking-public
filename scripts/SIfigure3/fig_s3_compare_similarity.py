import argparse
import os
import hashlib
import json
import pickle
import sqlite3
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from Bio import SeqIO, pairwise2
import esm


def interpolate_sorted(values, target_len):
    if values.shape[0] == target_len:
        return values
    source_len = values.shape[0]
    device = values.device
    x = torch.linspace(0, 1, source_len, device=device)
    xnew = torch.linspace(0, 1, target_len, device=device)
    inds = torch.searchsorted(x, xnew, right=False)
    inds = torch.clamp(inds, 1, source_len - 1)
    x0 = x[inds - 1]
    x1 = x[inds]
    w = (xnew - x0) / (x1 - x0)
    y0 = values[inds - 1]
    y1 = values[inds]
    return y0 + (y1 - y0) * w.unsqueeze(-1)


def swe_embedding(residue_embeddings, projections, reference_points):
    slice_res = residue_embeddings @ projections.T
    slice_ref = reference_points @ projections.T
    res_sorted, _ = torch.sort(slice_res, dim=0)
    ref_sorted, _ = torch.sort(slice_ref, dim=0)
    res_interp = interpolate_sorted(res_sorted, ref_sorted.shape[0])
    distances = torch.abs(ref_sorted - res_interp).mean(dim=0)
    return distances


class EmbeddingCache:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    sequence_hash TEXT PRIMARY KEY,
                    sequence TEXT NOT NULL,
                    mean_embedding BLOB NOT NULL,
                    swe_embedding BLOB NOT NULL,
                    swe_last8_embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sequence_hash ON embeddings(sequence_hash)")

    @staticmethod
    def _hash_sequence(sequence):
        return hashlib.sha256(sequence.encode("utf-8")).hexdigest()

    def get(self, sequence):
        sequence_hash = self._hash_sequence(sequence)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT mean_embedding, swe_embedding, swe_last8_embedding FROM embeddings WHERE sequence_hash = ?",
                (sequence_hash,),
            )
            row = cursor.fetchone()
            if not row:
                return None, None, None
            return pickle.loads(row[0]), pickle.loads(row[1]), pickle.loads(row[2])

    def set(self, sequence, mean_embedding, swe_embedding, swe_last8_embedding):
        sequence_hash = self._hash_sequence(sequence)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO embeddings (sequence_hash, sequence, mean_embedding, swe_embedding, swe_last8_embedding) VALUES (?, ?, ?, ?, ?)",
                (
                    sequence_hash,
                    sequence,
                    pickle.dumps(mean_embedding),
                    pickle.dumps(swe_embedding),
                    pickle.dumps(swe_last8_embedding),
                ),
            )


def load_fasta(fasta_path):
    records = list(SeqIO.parse(str(fasta_path), "fasta"))
    headers = [rec.id for rec in records]
    sequences = [str(rec.seq) for rec in records]
    return headers, sequences


def compute_embeddings(headers, sequences, device, batch_size, cache_dir, swe_ref_points, swe_seed):
    cache = EmbeddingCache(
        cache_dir / f"esm2_650_swe_rand_ref{swe_ref_points}_seed{swe_seed}_last8.db"
    )

    mean_embeddings = [None] * len(sequences)
    swe_embeddings = [None] * len(sequences)
    swe_last8_embeddings = [None] * len(sequences)
    missing_indices = []
    missing_headers = []
    missing_sequences = []

    for idx, seq in enumerate(sequences):
        mean_emb, swe_emb, swe_last8_emb = cache.get(seq)
        if mean_emb is not None and swe_emb is not None and swe_last8_emb is not None:
            mean_embeddings[idx] = mean_emb
            swe_embeddings[idx] = swe_emb
            swe_last8_embeddings[idx] = swe_last8_emb
        else:
            missing_indices.append(idx)
            missing_headers.append(headers[idx])
            missing_sequences.append(seq)

    if missing_sequences:
        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        model.eval().to(device)
        batch_converter = alphabet.get_batch_converter()

        embed_dim = 1280
        num_slices = embed_dim
        gen = torch.Generator(device=device)
        gen.manual_seed(swe_seed)
        projections = torch.randn((num_slices, embed_dim), generator=gen, device=device)
        projections = torch.nn.functional.normalize(projections, dim=1)
        reference_points = torch.randn((swe_ref_points, embed_dim), generator=gen, device=device)

        for start in range(0, len(missing_sequences), batch_size):
            batch = list(zip(missing_headers[start:start + batch_size], missing_sequences[start:start + batch_size]))
            labels, strs, tokens = batch_converter(batch)
            tokens = tokens.to(device)

            with torch.no_grad():
                out = model(tokens, repr_layers=[26, 27, 28, 29, 30, 31, 32, 33], return_contacts=False)
                reps_final = out["representations"][33]
                reps_last8 = torch.stack(
                    [out["representations"][layer] for layer in range(26, 34)],
                    dim=0,
                ).mean(dim=0)

                for offset, seq in enumerate(strs):
                    token_len = len(seq)
                    rep_final = reps_final[offset, 1:token_len + 1]
                    rep_last8 = reps_last8[offset, 1:token_len + 1]
                    mean_emb = rep_final.mean(0).cpu().numpy().astype(np.float32)
                    swe_emb = swe_embedding(rep_final, projections, reference_points).cpu().numpy().astype(np.float32)
                    swe_last8_emb = swe_embedding(
                        rep_last8, projections, reference_points
                    ).cpu().numpy().astype(np.float32)
                    global_idx = missing_indices[start + offset]
                    mean_embeddings[global_idx] = mean_emb
                    swe_embeddings[global_idx] = swe_emb
                    swe_last8_embeddings[global_idx] = swe_last8_emb
                    cache.set(missing_sequences[start + offset], mean_emb, swe_emb, swe_last8_emb)

            del out, reps_final, reps_last8, tokens
            if device == "mps":
                torch.mps.empty_cache()

    if (
        any(emb is None for emb in mean_embeddings)
        or any(emb is None for emb in swe_embeddings)
        or any(emb is None for emb in swe_last8_embeddings)
    ):
        raise RuntimeError("Missing embeddings after cache fill; rerun to resume.")

    mean_embeddings = np.stack(mean_embeddings)
    swe_embeddings = np.stack(swe_embeddings)
    swe_last8_embeddings = np.stack(swe_last8_embeddings)
    return mean_embeddings, swe_embeddings, swe_last8_embeddings, len(missing_sequences) == 0


def cosine_similarity_pairs(embeddings, pairs):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    emb_norm = embeddings / norms
    i_idx = pairs[:, 0]
    j_idx = pairs[:, 1]
    return np.sum(emb_norm[i_idx] * emb_norm[j_idx], axis=1)


def sample_pairs(rng, n_sequences, n_pairs):
    pairs = np.empty((n_pairs, 2), dtype=np.int64)
    for i in range(n_pairs):
        a = rng.integers(0, n_sequences)
        b = rng.integers(0, n_sequences)
        while b == a:
            b = rng.integers(0, n_sequences)
        pairs[i, 0] = a
        pairs[i, 1] = b
    return pairs


def sequence_identity(seq_a, seq_b):
    alignment = pairwise2.align.globalxx(seq_a, seq_b, one_alignment_only=True)[0]
    aligned_a, aligned_b = alignment.seqA, alignment.seqB
    matches = sum(1 for a, b in zip(aligned_a, aligned_b) if a == b)
    return matches / len(aligned_a)


def spearman_corr(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    xr = x.argsort().argsort().astype(np.float64)
    yr = y.argsort().argsort().astype(np.float64)
    return pearson_corr(xr, yr)


def pearson_corr(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    x = x - x.mean()
    y = y - y.mean()
    denom = (np.sqrt((x * x).sum()) * np.sqrt((y * y).sum()))
    if denom == 0:
        return float("nan")
    return float((x * y).sum() / denom)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", default="data/SIfigure3/Fig_s3_GH1_sequences.fasta")
    parser.add_argument("--cache-dir", default="results/SIfigure3/embeddings_cache")
    parser.add_argument("--results-dir", default="results/SIfigure3")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=50000)
    parser.add_argument("--seq-pairs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--swe-ref-points", type=int, default=16)
    parser.add_argument("--swe-seed", type=int, default=7)
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu", "cuda"],
        default=os.environ.get("PLMCLUST_DEVICE", "auto"),
        help="Device selection (default: auto or PLMCLUST_DEVICE).",
    )
    args = parser.parse_args()

    def mps_ok():
        try:
            _ = torch.tensor([0.0], device="mps")
            return True, None
        except Exception as exc:
            return False, exc

    mps_available = torch.backends.mps.is_available()
    mps_ok_flag, mps_exc = mps_ok()

    if args.device == "auto":
        if mps_available or mps_ok_flag:
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    else:
        device = args.device
        if device == "mps" and not (mps_available or mps_ok_flag):
            print(
                f"Warning: torch reports MPS unavailable (available={mps_available}, test_ok={mps_ok_flag}); "
                "falling back to CPU so the script can run.",
                flush=True,
            )
            device = "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA, but torch.cuda.is_available() is False.")

    print(f"Using device: {device}", flush=True)
    print(f"Using device: {device}", flush=True)

    fasta_path = Path(args.fasta)
    cache_dir = Path(args.cache_dir)
    results_dir = Path(args.results_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    headers, sequences = load_fasta(fasta_path)

    mean_embeddings, swe_embeddings, swe_last8_embeddings, from_cache = compute_embeddings(
        headers,
        sequences,
        device=device,
        batch_size=args.batch_size,
        cache_dir=cache_dir,
        swe_ref_points=args.swe_ref_points,
        swe_seed=args.swe_seed,
    )

    rng = np.random.default_rng(args.seed)
    n_sequences = len(sequences)

    pairs = sample_pairs(rng, n_sequences, args.pairs)
    swe_sims = cosine_similarity_pairs(swe_embeddings, pairs)
    swe_last8_sims = cosine_similarity_pairs(swe_last8_embeddings, pairs)
    mean_sims = cosine_similarity_pairs(mean_embeddings, pairs)

    rand_embeddings = rng.normal(size=mean_embeddings.shape).astype(np.float32)
    rand_sims = cosine_similarity_pairs(rand_embeddings, pairs)

    seq_pairs = pairs[: args.seq_pairs]
    seq_identity = np.array([
        sequence_identity(sequences[i], sequences[j]) for i, j in seq_pairs
    ])
    swe_seq_sims = swe_sims[: args.seq_pairs]
    swe_last8_seq_sims = swe_last8_sims[: args.seq_pairs]
    mean_seq_sims = mean_sims[: args.seq_pairs]
    rand_seq_sims = rand_sims[: args.seq_pairs]

    metrics = {
        "n_sequences": n_sequences,
        "pairs": int(args.pairs),
        "seq_pairs": int(args.seq_pairs),
        "device": device,
        "from_cache": from_cache,
        "paper_method": "ESM2-650 + SWE pooling + cosine similarity",
        "uht_method": "ESM2-650 mean pooled final layer + cosine similarity",
        "swe_ref_points": int(args.swe_ref_points),
        "swe_seed": int(args.swe_seed),
        "corr_paper_vs_uht_pearson": pearson_corr(swe_sims, mean_sims),
        "corr_paper_vs_uht_spearman": spearman_corr(swe_sims, mean_sims),
        "corr_paper_last8_vs_uht_pearson": pearson_corr(swe_last8_sims, mean_sims),
        "corr_paper_last8_vs_uht_spearman": spearman_corr(swe_last8_sims, mean_sims),
        "corr_paper_vs_seq_pearson": pearson_corr(swe_seq_sims, seq_identity),
        "corr_paper_vs_seq_spearman": spearman_corr(swe_seq_sims, seq_identity),
        "corr_paper_last8_vs_seq_pearson": pearson_corr(swe_last8_seq_sims, seq_identity),
        "corr_paper_last8_vs_seq_spearman": spearman_corr(swe_last8_seq_sims, seq_identity),
        "corr_uht_vs_seq_pearson": pearson_corr(mean_seq_sims, seq_identity),
        "corr_uht_vs_seq_spearman": spearman_corr(mean_seq_sims, seq_identity),
        "corr_rand_vs_seq_pearson": pearson_corr(rand_seq_sims, seq_identity),
        "corr_rand_vs_seq_spearman": spearman_corr(rand_seq_sims, seq_identity),
        "swe_similarity_mean": float(np.mean(swe_sims)),
        "swe_last8_similarity_mean": float(np.mean(swe_last8_sims)),
        "mean_similarity_mean": float(np.mean(mean_sims)),
        "rand_similarity_mean": float(np.mean(rand_sims)),
    }

    metrics_path = results_dir / "similarity_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    sample_path = results_dir / "pairwise_sample.csv"
    with open(sample_path, "w", encoding="utf-8") as handle:
        handle.write("i,j,sim_paper,sim_paper_last8,sim_uht,sim_rand,seq_identity\n")
        for idx, (i, j) in enumerate(seq_pairs):
            handle.write(
                f"{i},{j},{swe_seq_sims[idx]:.6f},{swe_last8_seq_sims[idx]:.6f},{mean_seq_sims[idx]:.6f},"
                f"{rand_seq_sims[idx]:.6f},{seq_identity[idx]:.6f}\n"
            )

    print(f"Saved metrics to {metrics_path}")
    print(f"Saved sample pairs to {sample_path}")


if __name__ == "__main__":
    main()
