"""Audit a T008 diagnostic summary and render dependency-free SVG figures."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reid_fbh.experiments.t008_diagnostic import paired_bootstrap_mean


POSITIONS = ("upper", "random", "lower")
STRENGTHS = ("s15", "s30", "s45")
RATIOS = (15, 30, 45)
COLORS = {"upper": "#d1495b", "random": "#edae49", "lower": "#00798c"}


def load_query_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("per-query CSV is empty")
    actual = [int(row["query_index"]) for row in rows]
    if actual != list(range(len(rows))):
        raise ValueError("per-query CSV indices are not contiguous and ordered")
    return rows


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def mean(values: list[float]) -> float:
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("means require non-empty finite values")
    return sum(values) / len(values)


def recompute_core(
    rows: list[dict[str, Any]],
    *,
    bootstrap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    clean = [float(row["clean_ap"]) for row in rows]
    condition_delta = {}
    gaps = {}
    condition_bootstrap = {}
    gap_bootstrap = {}
    for position in POSITIONS:
        for strength in STRENGTHS:
            name = f"{position}_{strength}"
            condition = [float(row[f"{name}_ap"]) for row in rows]
            differences = [left - right for left, right in zip(clean, condition)]
            condition_delta[name] = mean(differences)
            if bootstrap is not None:
                condition_bootstrap[name] = paired_bootstrap_mean(
                    differences,
                    seed=int(bootstrap["seed"]),
                    resamples=int(bootstrap["resamples"]),
                    confidence=float(bootstrap["confidence"]),
                )
    for strength in STRENGTHS:
        lower = [float(row[f"lower_{strength}_ap"]) for row in rows]
        upper = [float(row[f"upper_{strength}_ap"]) for row in rows]
        differences = [left - right for left, right in zip(lower, upper)]
        gaps[strength] = mean(differences)
        if bootstrap is not None:
            gap_bootstrap[strength] = paired_bootstrap_mean(
                differences,
                seed=int(bootstrap["seed"]),
                resamples=int(bootstrap["resamples"]),
                confidence=float(bootstrap["confidence"]),
            )
    result = {
        "queries": len(rows),
        "condition_delta_mAP": condition_delta,
        "upper_minus_lower_gap": gaps,
    }
    if bootstrap is not None:
        result["condition_bootstrap"] = condition_bootstrap
        result["upper_minus_lower_bootstrap"] = gap_bootstrap
    return result


def hypothesis_decision(summary: dict[str, Any]) -> dict[str, Any]:
    details = {}
    all_positive = True
    significant = []
    pair_agreement_pass = True
    for strength in STRENGTHS:
        result = summary["upper_lower_gap"][strength]
        interval = result["paired_ap_bootstrap"]
        gap = float(interval["mean"])
        excludes_zero = float(interval["lower"]) > 0.0 or float(interval["upper"]) < 0.0
        positive_pairs = sum(
            float(pair["mean_difference"]) > 0.0
            for pair in result["per_pair_gap"].values()
        )
        all_positive = all_positive and gap > 0.0
        if excludes_zero:
            significant.append(strength)
            pair_agreement_pass = pair_agreement_pass and positive_pairs >= 4
        details[strength] = {
            "gap": gap,
            "ci95": [float(interval["lower"]), float(interval["upper"])],
            "ci_excludes_zero": excludes_zero,
            "positive_pairs": positive_pairs,
            "total_pairs": len(result["per_pair_gap"]),
        }
    supported = all_positive and len(significant) >= 2 and pair_agreement_pass
    return {
        "classification": "supports_H1" if supported else "does_not_meet_H1_support_rule",
        "all_three_gaps_positive": all_positive,
        "significant_strengths": significant,
        "at_least_two_significant_strengths": len(significant) >= 2,
        "pair_agreement_passes_at_significant_strengths": pair_agreement_pass,
        "details": details,
    }


def verify_recomputation(summary: dict[str, Any], recomputed: dict[str, Any]) -> None:
    expected_queries = int(summary["counts"]["query"])
    if recomputed["queries"] != expected_queries:
        raise ValueError("query count differs between summary and per-query CSV")
    for name, observed in recomputed["condition_delta_mAP"].items():
        expected = float(summary["condition_analysis"][name]["delta_query_weighted_mAP"])
        if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"condition delta mismatch for {name}: {observed} != {expected}")
    for strength, observed in recomputed["upper_minus_lower_gap"].items():
        expected = float(
            summary["upper_lower_gap"][strength]["paired_ap_bootstrap"]["mean"]
        )
        if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"upper/lower gap mismatch for {strength}")
    for name, observed in recomputed.get("condition_bootstrap", {}).items():
        expected = summary["condition_analysis"][name]["paired_ap_bootstrap"]
        for field in ("mean", "lower", "upper"):
            if not math.isclose(
                float(observed[field]), float(expected[field]), rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(f"condition bootstrap mismatch for {name}.{field}")
    for strength, observed in recomputed.get("upper_minus_lower_bootstrap", {}).items():
        expected = summary["upper_lower_gap"][strength]["paired_ap_bootstrap"]
        for field in ("mean", "lower", "upper"):
            if not math.isclose(
                float(observed[field]), float(expected[field]), rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(f"gap bootstrap mismatch for {strength}.{field}")


def svg_text(x: float, y: float, value: str, **attrs: str) -> str:
    options = " ".join(f'{key.replace("_", "-")}="{html.escape(str(val))}"' for key, val in attrs.items())
    return f'<text x="{x:.1f}" y="{y:.1f}" {options}>{html.escape(value)}</text>'


def render_aggregate_svg(summary: dict[str, Any]) -> str:
    width, height = 960, 560
    left, top, plot_w, plot_h = 90, 95, 780, 360
    max_y = 0.36

    def x_at(index: int) -> float:
        return left + index * plot_w / 2

    def y_at(value: float) -> float:
        return top + plot_h * (1.0 - value / max_y)

    label = f"T008 {summary.get('experiment_id', 'diagnostic')} {summary.get('split', 'split')}"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(50, 42, f"{label}: query-weighted mAP degradation", font_size="24", font_family="sans-serif", font_weight="600"),
        svg_text(50, 68, "Same E001 checkpoint and clean gallery; only query occlusion changes", font_size="14", font_family="sans-serif", fill="#555"),
    ]
    for tick in range(0, 37, 5):
        value = tick / 100
        y = y_at(value)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e6e6e6"/>')
        parts.append(svg_text(left - 12, y + 5, f"{tick}%", text_anchor="end", font_size="12", font_family="sans-serif", fill="#555"))
    for index, ratio in enumerate(RATIOS):
        x = x_at(index)
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#f0f0f0"/>')
        parts.append(svg_text(x, top + plot_h + 28, f"{ratio}%", text_anchor="middle", font_size="14", font_family="sans-serif"))
    for position in POSITIONS:
        values = [float(summary["condition_analysis"][f"{position}_{strength}"]["delta_query_weighted_mAP"]) for strength in STRENGTHS]
        points = " ".join(f"{x_at(i):.1f},{y_at(value):.1f}" for i, value in enumerate(values))
        color = COLORS[position]
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="4"/>')
        for i, value in enumerate(values):
            parts.append(f'<circle cx="{x_at(i):.1f}" cy="{y_at(value):.1f}" r="6" fill="{color}"/>')
            parts.append(svg_text(x_at(i), y_at(value) - 12, f"{value * 100:.1f}", text_anchor="middle", font_size="12", font_family="sans-serif", fill=color))
    legend_x = 250
    for index, position in enumerate(POSITIONS):
        x = legend_x + index * 180
        parts.append(f'<line x1="{x}" y1="510" x2="{x + 30}" y2="510" stroke="{COLORS[position]}" stroke-width="4"/>')
        parts.append(svg_text(x + 40, 515, position, font_size="14", font_family="sans-serif"))
    parts.append(svg_text(left + plot_w / 2, 548, "Occluded image-height ratio", text_anchor="middle", font_size="14", font_family="sans-serif"))
    parts.append("</svg>")
    return "\n".join(parts)


def render_pair_gap_svg(summary: dict[str, Any]) -> str:
    width, height = 960, 600
    left, top, plot_w, plot_h = 90, 100, 780, 380
    min_y, max_y = -0.16, 0.25

    def x_at(index: int) -> float:
        return left + index * plot_w / 2

    def y_at(value: float) -> float:
        return top + plot_h * (max_y - value) / (max_y - min_y)

    pair_names = sorted(summary["upper_lower_gap"]["s15"]["per_pair_gap"])
    palette = ("#264653", "#2a9d8f", "#8ab17d", "#e9c46a", "#f4a261", "#e76f51")
    label = f"T008 {summary.get('experiment_id', 'diagnostic')} {summary.get('split', 'split')}"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(50, 42, f"{label}: upper-minus-lower AP gap by camera pair", font_size="24", font_family="sans-serif", font_weight="600"),
        svg_text(50, 68, "Positive means upper occlusion is more damaging than matched-area lower occlusion", font_size="14", font_family="sans-serif", fill="#555"),
    ]
    for tick in (-15, -10, -5, 0, 5, 10, 15, 20, 25):
        value = tick / 100
        y = y_at(value)
        stroke = "#555" if tick == 0 else "#e6e6e6"
        width_line = 2 if tick == 0 else 1
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{stroke}" stroke-width="{width_line}"/>')
        parts.append(svg_text(left - 12, y + 5, f"{tick}%", text_anchor="end", font_size="12", font_family="sans-serif", fill="#555"))
    for index, ratio in enumerate(RATIOS):
        x = x_at(index)
        parts.append(svg_text(x, top + plot_h + 28, f"{ratio}%", text_anchor="middle", font_size="14", font_family="sans-serif"))
    for pair_index, pair in enumerate(pair_names):
        values = [float(summary["upper_lower_gap"][strength]["per_pair_gap"][pair]["mean_difference"]) for strength in STRENGTHS]
        points = " ".join(f"{x_at(i):.1f},{y_at(value):.1f}" for i, value in enumerate(values))
        color = palette[pair_index]
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for i, value in enumerate(values):
            parts.append(f'<circle cx="{x_at(i):.1f}" cy="{y_at(value):.1f}" r="5" fill="{color}"/>')
    for index, pair in enumerate(pair_names):
        x = 120 + (index % 3) * 250
        y = 535 + (index // 3) * 28
        parts.append(f'<line x1="{x}" y1="{y - 5}" x2="{x + 30}" y2="{y - 5}" stroke="{palette[index]}" stroke-width="3"/>')
        parts.append(svg_text(x + 40, y, pair, font_size="14", font_family="sans-serif"))
    parts.append("</svg>")
    return "\n".join(parts)


def markdown_report(summary: dict[str, Any], audit: dict[str, Any]) -> str:
    lines = [
        f"# T008 {summary['experiment_id']} {summary['split']} diagnostic",
        "",
        f"- Run status: `{summary['status']}`",
        f"- Source commit: `{summary['git']['commit']}`",
        f"- Dirty worktree: `{str(summary['git']['dirty']).lower()}`",
        f"- Queries/gallery: `{summary['counts']['query']}/{summary['counts']['gallery']}`",
        f"- Clean query-weighted Rank-1/mAP: `{summary['clean']['query_weighted']['rank1']:.6f}` / `{summary['clean']['query_weighted']['mAP']:.6f}`",
        f"- Pre-registered dev decision: `{audit['hypothesis']['classification']}`",
        "",
        "| Condition | ΔRank-1 | ΔmAP | 95% paired-bootstrap CI for ΔmAP |",
        "|---|---:|---:|---:|",
    ]
    for strength in STRENGTHS:
        for position in POSITIONS:
            name = f"{position}_{strength}"
            analysis = summary["condition_analysis"][name]
            interval = analysis["paired_ap_bootstrap"]
            lines.append(
                f"| {name} | {analysis['delta_query_weighted_rank1']:.6f} | "
                f"{analysis['delta_query_weighted_mAP']:.6f} | "
                f"[{interval['lower']:.6f}, {interval['upper']:.6f}] |"
            )
    lines.extend([
        "",
        "## Upper-minus-lower primary contrast",
        "",
        "| Strength | Gap | 95% CI | Positive pairs |",
        "|---|---:|---:|---:|",
    ])
    for strength in STRENGTHS:
        detail = audit["hypothesis"]["details"][strength]
        lines.append(
            f"| {strength} | {detail['gap']:.6f} | "
            f"[{detail['ci95'][0]:.6f}, {detail['ci95'][1]:.6f}] | "
            f"{detail['positive_pairs']}/{detail['total_pairs']} |"
        )
    lines.extend([
        "",
        "## Evidence boundary",
        "",
        "This is a dev diagnostic with artificial horizontal query occlusion and one E001 checkpoint. "
        "It does not establish rider/vehicle semantics, natural-occlusion validity, method effectiveness, or novelty.",
        "",
    ])
    return "\n".join(lines)


def run(summary_path: Path, per_query_path: Path, output_dir: Path) -> int:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = load_query_rows(per_query_path)
    recomputed = recompute_core(rows, bootstrap=summary["config"]["bootstrap"])
    verify_recomputation(summary, recomputed)
    hypothesis = hypothesis_decision(summary)
    audit = {
        "schema_version": 1,
        "status": "pass",
        "source_summary": portable_path(summary_path),
        "source_per_query": portable_path(per_query_path),
        "core_statistics_recomputed_from_csv": True,
        "bootstrap_intervals_recomputed_from_csv": True,
        "recomputed": recomputed,
        "hypothesis": hypothesis,
        "evidence_status": "preliminary_dirty_run" if summary["git"]["dirty"] else "clean_run",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "aggregate_deltas.svg").write_text(
        render_aggregate_svg(summary), encoding="utf-8"
    )
    (output_dir / "per_pair_upper_lower_gap.svg").write_text(
        render_pair_gap_svg(summary), encoding="utf-8"
    )
    (output_dir / "report.md").write_text(
        markdown_report(summary, audit), encoding="utf-8"
    )
    print(
        f"T008 {summary['experiment_id']} {summary['split']} report audit passed"
    )
    print(f"hypothesis: {hypothesis['classification']}")
    print(f"evidence status: {audit['evidence_status']}")
    print(f"output: {output_dir.resolve()}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "t008" / "D001" / "summary.json",
    )
    parser.add_argument(
        "--per-query",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "t008" / "D001" / "per_query_ap.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "t008" / "D001" / "report",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run(args.summary.resolve(), args.per_query.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
