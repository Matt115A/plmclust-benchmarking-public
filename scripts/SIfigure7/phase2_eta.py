#!/usr/bin/env python3
"""Estimate Phase 2 runtime progress from IQ-TREE log."""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path


def parse_log(log_path: Path) -> None:
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    total_models = None
    for ln in lines:
        m = re.search(r"ModelFinder will test up to\s+(\d+)\s+protein models", ln)
        if m:
            total_models = int(m.group(1))
            break

    # Strictly capture ModelFinder table rows with model id + model name + -LnL column.
    model_rows: list[tuple[dt.datetime, int]] = []
    rx = re.compile(
        r"^\[(?P<ts>[^\]]+)\]\s+(?P<idx>\d+)\s+\S+\s+(?P<lnl>\d+\.\d+)\s+\d+\s+\d+\.\d+"
    )
    for ln in lines:
        m = rx.match(ln.strip())
        if not m:
            continue
        try:
            ts = dt.datetime.strptime(m.group("ts"), "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue
        model_rows.append((ts, int(m.group("idx"))))

    if not model_rows:
        print("No ModelFinder rows detected yet.")
        return

    start_t = model_rows[0][0]
    end_t, end_idx = model_rows[-1]
    elapsed_s = max((end_t - start_t).total_seconds(), 1.0)

    print(f"log: {log_path}")
    print(f"modelfinder_latest_index: {end_idx}")
    if total_models:
        pct = 100.0 * end_idx / total_models
        print(f"modelfinder_progress: {end_idx}/{total_models} ({pct:.1f}%)")
        if end_idx > 1:
            rate = (end_idx - 1) / elapsed_s
            remaining_s = max((total_models - end_idx) / max(rate, 1e-9), 0.0)
            eta = end_t + dt.timedelta(seconds=remaining_s)
            print(f"modelfinder_elapsed_min: {elapsed_s/60:.1f}")
            print(f"modelfinder_est_remaining_min: {remaining_s/60:.1f}")
            print(f"modelfinder_est_finish_utc: {eta.strftime('%Y-%m-%dT%H:%M:%SZ')}")

    # Heuristic stage hint:
    if any("UFBoot" in ln or "ultrafast bootstrap" in ln.lower() for ln in lines):
        print("stage_hint: post-model tree support (bootstrap) appears in log.")
    else:
        print("stage_hint: model search (ModelFinder) still active or no bootstrap logs yet.")


def main() -> None:
    parse_log(Path("results/SIfigure7/phase2_progress.log"))


if __name__ == "__main__":
    main()
