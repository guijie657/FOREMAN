"""Generate preregistered summary tables and paired statistical tests."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
from scipy import stats


EXPECTED_VARIANTS = ("baseline", "augmented", "foreman")
METRICS = ("precision", "recall", "mAP50", "mAP50_95")


def _write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _holm(pvalues: Sequence[float]) -> List[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda index: pvalues[index])
    adjusted = [math.nan] * m
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * float(pvalues[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def _paired_test(deltas: Sequence[float]) -> Dict[str, object]:
    values = np.asarray(deltas, dtype=float)
    n = int(values.size)
    if n < 2:
        raise ValueError("At least two paired seeds are required")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    sem = sd / math.sqrt(n)
    critical = float(stats.t.ppf(0.975, n - 1))
    t_result = stats.ttest_1samp(values, popmean=0.0, alternative="two-sided")
    nonzero = values[values != 0]
    if nonzero.size == 0:
        wilcoxon_stat, wilcoxon_p = 0.0, 1.0
    else:
        wilcoxon = stats.wilcoxon(values, alternative="two-sided", method="auto")
        wilcoxon_stat, wilcoxon_p = float(wilcoxon.statistic), float(wilcoxon.pvalue)
    return {
        "n_seeds": n,
        "mean_delta": mean,
        "sd_delta": sd,
        "ci95_low": mean - critical * sem,
        "ci95_high": mean + critical * sem,
        "cohens_dz": mean / sd if sd > 0 else math.inf,
        "wins": int((values > 0).sum()),
        "ties": int((values == 0).sum()),
        "losses": int((values < 0).sum()),
        "t_stat": float(t_result.statistic),
        "p_t_two_sided": float(t_result.pvalue),
        "wilcoxon_stat": wilcoxon_stat,
        "p_wilcoxon_two_sided": wilcoxon_p,
    }


def analyze(results_path: Path, output_dir: Path) -> None:
    with results_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    if len(ok_rows) != len(rows):
        failed = len(rows) - len(ok_rows)
        raise ValueError(f"Matrix is incomplete: {failed} rows are not status=ok")

    values: Dict[tuple, Dict[str, float]] = {}
    metrics_by_key: Dict[tuple, Dict[str, float]] = {}
    for row in ok_rows:
        key = (int(row["seed"]), int(row["shots"]), str(row["variant"]))
        if key in metrics_by_key:
            raise ValueError(f"Duplicate matrix row: {key}")
        metrics_by_key[key] = {metric: float(row[metric]) for metric in METRICS}
        values.setdefault((key[0], key[1]), {})[key[2]] = float(row["mAP50_95"])

    seeds = sorted({int(row["seed"]) for row in ok_rows})
    shots = sorted({int(row["shots"]) for row in ok_rows})
    expected = len(seeds) * len(shots) * len(EXPECTED_VARIANTS)
    if len(ok_rows) != expected:
        raise ValueError(f"Expected {expected} complete rows, found {len(ok_rows)}")
    for seed in seeds:
        for shot in shots:
            found = set(values.get((seed, shot), {}))
            if found != set(EXPECTED_VARIANTS):
                raise ValueError(f"Missing variants for seed={seed}, shots={shot}: {found}")

    summary_rows: List[Dict[str, object]] = []
    for variant in EXPECTED_VARIANTS:
        for shot in shots:
            group = [metrics_by_key[(seed, shot, variant)] for seed in seeds]
            item: Dict[str, object] = {
                "scope": f"{shot}-shot",
                "shots": shot,
                "variant": variant,
                "n_seeds": len(seeds),
            }
            for metric in METRICS:
                metric_values = np.asarray([row[metric] for row in group], dtype=float)
                item[f"{metric}_mean"] = float(metric_values.mean())
                item[f"{metric}_sd"] = float(metric_values.std(ddof=1))
            summary_rows.append(item)
        item = {
            "scope": "overall_seed_mean",
            "shots": "5/10/20 mean",
            "variant": variant,
            "n_seeds": len(seeds),
        }
        for metric in METRICS:
            seed_means = [
                np.mean([metrics_by_key[(seed, shot, variant)][metric] for shot in shots])
                for seed in seeds
            ]
            item[f"{metric}_mean"] = float(np.mean(seed_means))
            item[f"{metric}_sd"] = float(np.std(seed_means, ddof=1))
        summary_rows.append(item)

    comparisons = [
        ("foreman", "augmented", "primary"),
        ("foreman", "baseline", "secondary"),
        ("augmented", "baseline", "descriptive"),
    ]
    test_rows: List[Dict[str, object]] = []
    difference_rows: List[Dict[str, object]] = []
    for treatment, control, role in comparisons:
        comparison_rows: List[Dict[str, object]] = []
        for shot in shots:
            deltas = [
                values[(seed, shot)][treatment] - values[(seed, shot)][control]
                for seed in seeds
            ]
            for seed, delta in zip(seeds, deltas):
                difference_rows.append(
                    {
                        "comparison": f"{treatment}_vs_{control}",
                        "scope": f"{shot}-shot",
                        "seed": seed,
                        "shots": shot,
                        "delta_mAP50_95": delta,
                    }
                )
            comparison_rows.append(
                {
                    "comparison": f"{treatment}_vs_{control}",
                    "role": role,
                    "scope": f"{shot}-shot",
                    "shots": shot,
                    **_paired_test(deltas),
                }
            )

        overall_deltas = [
            float(
                np.mean(
                    [
                        values[(seed, shot)][treatment] - values[(seed, shot)][control]
                        for shot in shots
                    ]
                )
            )
            for seed in seeds
        ]
        for seed, delta in zip(seeds, overall_deltas):
            difference_rows.append(
                {
                    "comparison": f"{treatment}_vs_{control}",
                    "scope": "overall_seed_mean",
                    "seed": seed,
                    "shots": "5/10/20 mean",
                    "delta_mAP50_95": delta,
                }
            )
        overall = {
            "comparison": f"{treatment}_vs_{control}",
            "role": role,
            "scope": "overall_seed_mean",
            "shots": "5/10/20 mean",
            **_paired_test(overall_deltas),
        }

        if role == "primary":
            overall["multiplicity_family"] = "single_preregistered_primary_endpoint"
            overall["p_t_report"] = overall["p_t_two_sided"]
            overall["p_wilcoxon_report"] = overall["p_wilcoxon_two_sided"]
            adjusted_t = _holm([float(row["p_t_two_sided"]) for row in comparison_rows])
            adjusted_w = _holm([float(row["p_wilcoxon_two_sided"]) for row in comparison_rows])
            for row, p_t, p_w in zip(comparison_rows, adjusted_t, adjusted_w):
                row["multiplicity_family"] = "three_per_shot_secondary_tests"
                row["p_t_report"] = p_t
                row["p_wilcoxon_report"] = p_w
        elif role == "secondary":
            family = [overall, *comparison_rows]
            adjusted_t = _holm([float(row["p_t_two_sided"]) for row in family])
            adjusted_w = _holm([float(row["p_wilcoxon_two_sided"]) for row in family])
            for row, p_t, p_w in zip(family, adjusted_t, adjusted_w):
                row["multiplicity_family"] = "four_secondary_tests"
                row["p_t_report"] = p_t
                row["p_wilcoxon_report"] = p_w
        else:
            for row in [overall, *comparison_rows]:
                row["multiplicity_family"] = "descriptive_only"
                row["p_t_report"] = row["p_t_two_sided"]
                row["p_wilcoxon_report"] = row["p_wilcoxon_two_sided"]

        test_rows.append(overall)
        test_rows.extend(comparison_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "paper_summary.csv", summary_rows)
    _write_csv(output_dir / "statistical_tests.csv", test_rows)
    _write_csv(output_dir / "paired_differences.csv", difference_rows)
    manifest = {
        "input": str(results_path.resolve()),
        "complete_rows": len(ok_rows),
        "seeds": seeds,
        "shots": shots,
        "variants": list(EXPECTED_VARIANTS),
        "primary_endpoint": "mAP50_95",
        "primary_comparison": "foreman_vs_augmented",
        "primary_scope": "overall seed-level mean across 5/10/20-shot",
        "independence_rule": "each seed is one paired unit; shot levels are averaged within seed",
        "test": "two-sided paired t-test; two-sided Wilcoxon reported as robustness check",
        "multiplicity": "Holm correction for per-shot and secondary families",
    }
    (output_dir / "statistics_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"[DONE] paper summary: {output_dir / 'paper_summary.csv'}")
    print(f"[DONE] statistical tests: {output_dir / 'statistical_tests.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a completed FOREMAN main matrix")
    parser.add_argument("--results", required=True)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = Path(args.results).resolve()
    output = Path(args.output_dir).resolve() if args.output_dir else results.parent
    analyze(results, output)
