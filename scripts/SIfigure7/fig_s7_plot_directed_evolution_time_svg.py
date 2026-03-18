#!/usr/bin/env python3
"""Plot expected evolutionary time spanned by adding 0-10 mutations to BsGH11."""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from ete3 import Tree


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--treefile", default="results/SIfigure7/fig_s7_gh11_bacillales.treefile")
    p.add_argument("--reference-fasta", default="data/SIfigure7/BsGH11.fasta")
    p.add_argument("--calibrations-csv", default="data/SIfigure7/calibrations.single_anchor.csv")
    p.add_argument("--max-mutations", type=int, default=10)
    p.add_argument("--curve-step", type=float, default=0.1)
    p.add_argument("--bootstrap", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output-csv",
        default="results/SIfigure7/directed_evolution_time_curve.csv",
        help="Per-mutation summary table for integer mutations.",
    )
    p.add_argument(
        "--output-svg",
        default="results/SIfigure7/evolutionary_time_spanned_by_directed_evolution_of_BsGH11.svg",
    )
    p.add_argument(
        "--summary",
        default="results/SIfigure7/phase_6_directed_evolution_plot_summary.md",
    )
    return p.parse_args()


def sxy(
    x: float,
    y: float,
    *,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    w: int,
    h: int,
    ml: int,
    mr: int,
    mt: int,
    mb: int,
) -> tuple[float, float]:
    px = ml + (x - x0) / (x1 - x0) * (w - ml - mr)
    py = h - mb - (y - y0) / (y1 - y0) * (h - mt - mb)
    return px, py


def get_single_anchor(cal_path: Path) -> pd.Series:
    cal = pd.read_csv(cal_path)
    if len(cal) != 1:
        raise ValueError(f"Expected exactly one calibration row in {cal_path}, found {len(cal)}")
    required = {"tipA", "tipB", "Tcal_Mya", "Tcal_sd_Mya", "label"}
    missing = required - set(cal.columns)
    if missing:
        raise ValueError(f"Missing calibration columns: {sorted(missing)}")
    return cal.iloc[0]


def main() -> None:
    args = parse_args()
    tree = Tree(str(args.treefile), format=1)
    cal = get_single_anchor(Path(args.calibrations_csv))

    tip_a = str(cal["tipA"])
    tip_b = str(cal["tipB"])
    tcal = float(cal["Tcal_Mya"])
    tcal_sd = float(cal["Tcal_sd_Mya"])
    dcal = float(tree.get_distance(tip_a, tip_b))
    if dcal <= 0:
        raise ValueError(f"Dcal must be > 0, got {dcal}")

    ref_record = next(SeqIO.parse(str(args.reference_fasta), "fasta"))
    protein_len = len(ref_record.seq)
    if protein_len <= 0:
        raise ValueError("Reference sequence length must be > 0")

    rng = np.random.default_rng(args.seed)
    t_samples = rng.normal(loc=tcal, scale=tcal_sd, size=args.bootstrap)
    t_samples = np.clip(t_samples, 1e-9, None)
    scale_samples = t_samples / dcal
    scale_mean = float(np.mean(scale_samples))
    scale_low = float(np.quantile(scale_samples, 0.025))
    scale_high = float(np.quantile(scale_samples, 0.975))

    x_curve = np.arange(0.0, args.max_mutations + args.curve_step / 2, args.curve_step)
    d_curve = x_curve / protein_len
    y_curve_mean = d_curve * scale_mean
    y_curve_low = d_curve * scale_low
    y_curve_high = d_curve * scale_high

    x_points = np.arange(0, args.max_mutations + 1, 1, dtype=float)
    d_points = x_points / protein_len
    y_points_mean = d_points * scale_mean
    y_points_low = d_points * scale_low
    y_points_high = d_points * scale_high

    out_df = pd.DataFrame(
        {
            "mutations_added": x_points.astype(int),
            "subs_per_site": d_points,
            "time_Mya": y_points_mean,
            "time_low": y_points_low,
            "time_high": y_points_high,
            "protein_length_aa": protein_len,
            "Dcal_subs_per_site": dcal,
            "Tcal_Mya": tcal,
            "Tcal_sd_Mya": tcal_sd,
        }
    )
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    w, h = 1200, 820
    ml, mr, mt, mb = 90, 30, 70, 90
    x0, x1 = 0.0, float(args.max_mutations)
    y0 = 0.0
    y1 = float(y_curve_high.max()) * 1.05
    if y1 <= 0:
        y1 = 1.0

    ci_upper = []
    ci_lower = []
    for x, y in zip(x_curve, y_curve_high):
        px, py = sxy(x, y, x0=x0, x1=x1, y0=y0, y1=y1, w=w, h=h, ml=ml, mr=mr, mt=mt, mb=mb)
        ci_upper.append((px, py))
    for x, y in zip(x_curve[::-1], y_curve_low[::-1]):
        px, py = sxy(x, y, x0=x0, x1=x1, y0=y0, y1=y1, w=w, h=h, ml=ml, mr=mr, mt=mt, mb=mb)
        ci_lower.append((px, py))
    ci_points = ci_upper + ci_lower
    ci_path = " ".join(f"{px:.2f},{py:.2f}" for px, py in ci_points)

    line_path = []
    for x, y in zip(x_curve, y_curve_mean):
        px, py = sxy(x, y, x0=x0, x1=x1, y0=y0, y1=y1, w=w, h=h, ml=ml, mr=mr, mt=mt, mb=mb)
        line_path.append(f"{'M' if not line_path else 'L'} {px:.2f} {py:.2f}")
    line_d = " ".join(line_path)

    lines: list[str] = []
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">')
    lines.append('<rect width="100%" height="100%" fill="white"/>')
    lines.append(
        '<text x="600.0" y="34" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" '
        'font-size="23" fill="#111">Evolutionary time spanned by directed evolution of BsGH11</text>'
    )

    x_axis_y = h - mb
    y_axis_x = ml
    lines.append(f'<line x1="{ml}" y1="{x_axis_y}" x2="{w-mr}" y2="{x_axis_y}" stroke="#222" stroke-width="2"/>')
    lines.append(f'<line x1="{y_axis_x}" y1="{mt}" x2="{y_axis_x}" y2="{h-mb}" stroke="#222" stroke-width="2"/>')

    for i in range(6):
        xv = x0 + (x1 - x0) * i / 5
        px, _ = sxy(xv, y0, x0=x0, x1=x1, y0=y0, y1=y1, w=w, h=h, ml=ml, mr=mr, mt=mt, mb=mb)
        lines.append(f'<line x1="{px:.2f}" y1="{x_axis_y}" x2="{px:.2f}" y2="{x_axis_y+7}" stroke="#222" stroke-width="1"/>')
        lines.append(
            f'<text x="{px:.2f}" y="{x_axis_y+26}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="13" fill="#222">{xv:.1f}</text>'
        )
    for i in range(6):
        yv = y0 + (y1 - y0) * i / 5
        _, py = sxy(x0, yv, x0=x0, x1=x1, y0=y0, y1=y1, w=w, h=h, ml=ml, mr=mr, mt=mt, mb=mb)
        lines.append(f'<line x1="{y_axis_x-7}" y1="{py:.2f}" x2="{y_axis_x}" y2="{py:.2f}" stroke="#222" stroke-width="1"/>')
        lines.append(
            f'<text x="{y_axis_x-10}" y="{py+4:.2f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="13" fill="#222">{yv:.1f}</text>'
        )

    lines.append(
        f'<text x="{(ml + (w-mr))/2:.2f}" y="{h-28}" text-anchor="middle" '
        'font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#111">added amino-acid substitutions</text>'
    )
    lines.append(
        f'<text transform="translate(24,{(mt + (h-mb))/2:.2f}) rotate(-90)" text-anchor="middle" '
        'font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#111">time (MYA)</text>'
    )

    lines.append(f'<polygon points="{ci_path}" fill="#86a3c3" opacity="0.28"/>')
    lines.append(f'<path d="{line_d}" fill="none" stroke="#295f9a" stroke-width="2.6"/>')

    for x, y, lo, hi in zip(x_points, y_points_mean, y_points_low, y_points_high):
        px, py = sxy(x, y, x0=x0, x1=x1, y0=y0, y1=y1, w=w, h=h, ml=ml, mr=mr, mt=mt, mb=mb)
        _, py_lo = sxy(x, lo, x0=x0, x1=x1, y0=y0, y1=y1, w=w, h=h, ml=ml, mr=mr, mt=mt, mb=mb)
        _, py_hi = sxy(x, hi, x0=x0, x1=x1, y0=y0, y1=y1, w=w, h=h, ml=ml, mr=mr, mt=mt, mb=mb)
        lines.append(f'<line x1="{px:.2f}" y1="{py_hi:.2f}" x2="{px:.2f}" y2="{py_lo:.2f}" stroke="#6f7780" stroke-width="1.2" opacity="0.55"/>')
        lines.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.0" fill="#295f9a" opacity="0.9"/>')

    lx, ly = w - 390, mt + 12
    lines.append(f'<rect x="{lx}" y="{ly}" width="360" height="94" fill="white" stroke="#d0d0d0"/>')
    lines.append(f'<rect x="{lx+15}" y="{ly+16}" width="22" height="11" fill="#86a3c3" opacity="0.35"/>')
    lines.append(
        f'<text x="{lx+46}" y="{ly+25}" font-family="Helvetica,Arial,sans-serif" font-size="13" fill="#222">'
        "95% CI from calibration uncertainty</text>"
    )
    lines.append(f'<line x1="{lx+15}" y1="{ly+42}" x2="{lx+37}" y2="{ly+42}" stroke="#295f9a" stroke-width="2.6"/>')
    lines.append(
        f'<text x="{lx+46}" y="{ly+46}" font-family="Helvetica,Arial,sans-serif" font-size="13" fill="#222">'
        "Expected time (mean)</text>"
    )
    lines.append(f'<line x1="{lx+26}" y1="{ly+56}" x2="{lx+26}" y2="{ly+79}" stroke="#6f7780" stroke-width="1.2" opacity="0.55"/>')
    lines.append(f'<circle cx="{lx+26}" cy="{ly+67}" r="3.0" fill="#295f9a" opacity="0.9"/>')
    lines.append(
        f'<text x="{lx+46}" y="{ly+71}" font-family="Helvetica,Arial,sans-serif" font-size="13" fill="#222">'
        "Integer mutation points + CI bars</text>"
    )

    subtitle = (
        f"Length={protein_len} aa; Dcal={dcal:.6f}; "
        f"Tcal={tcal:.3f}±{tcal_sd:.3f} MYA"
    )
    lines.append(
        f'<text x="{w/2:.1f}" y="{h-8}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" '
        f'font-size="12" fill="#444">{html.escape(subtitle)}</text>'
    )

    lines.append("</svg>")
    out_svg = Path(args.output_svg)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary_lines = [
        "# Phase 6 Summary - Directed Evolution Time Plot",
        "",
        f"- Treefile: `{args.treefile}`",
        f"- Reference FASTA: `{args.reference_fasta}`",
        f"- Calibrations CSV: `{args.calibrations_csv}`",
        f"- Calibration label: `{cal['label']}`",
        f"- Calibration pair: `{tip_a}` vs `{tip_b}`",
        f"- `Dcal` (subs/site): `{dcal:.6f}`",
        f"- `Tcal` (MYA): `{tcal:.6f}`",
        f"- `Tcal_sd` (MYA): `{tcal_sd:.6f}`",
        f"- Reference protein length (aa): `{protein_len}`",
        f"- Max mutations plotted: `{args.max_mutations}`",
        f"- Bootstrap draws for CI: `{args.bootstrap}`",
        f"- Output CSV: `{args.output_csv}`",
        f"- Output SVG: `{args.output_svg}`",
    ]
    Path(args.summary).write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_csv}, {out_svg}, and {args.summary}")


if __name__ == "__main__":
    main()
