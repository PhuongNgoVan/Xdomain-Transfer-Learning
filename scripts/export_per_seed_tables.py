"""Export unified, GitHub-publishable per-seed metrics & cost CSVs into `reports/phase2/tables/`.

Read-only over `results/phase2/`. Never modifies completed runs or frozen configs/data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.zs.infer import _atomic_csv

METRICS_COLUMNS = [
    "experiment_group",
    "run_id",
    "backbone",
    "direction",
    "method",
    "fraction",
    "seed",
    "lr",
    "run_mode",
    "protocol_version",
    "split",
    "label_view",
    "map_method",
    "dev_selection_score",
    "n_eval",
    "macro_f1",
    "weighted_f1",
    "accuracy",
    "f1_per_class",
    "ids_sha256",
]

COST_COLUMNS = [
    "experiment_group",
    "run_id",
    "backbone",
    "direction",
    "method",
    "fraction",
    "seed",
    "lr",
    "total_params",
    "trainable_params",
    "train_seconds",
    "gpu_hours",
    "peak_vram_mb",
    "gpu_name",
    "n_gpus",
    "trunc_rate",
    "actual_update_steps",
    "effective_precision",
]


def _discover_run_roots(results_phase2_dir: Path) -> List[tuple[str, Path, Path]]:
    """Return `(experiment_group, phase2_runs_csv_path, runs_dir_path)` tuples."""
    if not results_phase2_dir.is_dir():
        return []
    discovered: List[tuple[str, Path, Path]] = []
    for group_dir in sorted(results_phase2_dir.iterdir()):
        if not group_dir.is_dir() or group_dir.name == "01_gpu_smoke_test":
            continue
        if group_dir.name == "02_visobert_lr_sweep_10pct":
            # Exclude dev-only LR sweep from main per-seed evaluation exports.
            continue
        for csv_name in ("phase2_runs.csv", "vsfc_ext_runs.csv"):
            for csv_path in sorted(group_dir.rglob(csv_name)):
                if csv_path.parent.name == "sweep":
                    continue
                runs_dir = csv_path.parent / "runs"
                if runs_dir.is_dir():
                    discovered.append((group_dir.name, csv_path, runs_dir))
    return discovered


def export_per_seed_tables(
    results_phase2_dir: Path = Path("results/phase2"),
    out_dir: Path = Path("reports/phase2/tables"),
) -> Dict[str, Any]:
    """Collect per-seed metric rows and per-run cost/parameter telemetry into `reports/phase2/tables/`."""
    metric_frames: List[pd.DataFrame] = []
    cost_rows: List[Dict[str, Any]] = []
    seen_runs: set[tuple[str, str]] = set()

    for group_name, csv_path, runs_dir in _discover_run_roots(results_phase2_dir):
        try:
            df = pd.read_csv(csv_path, keep_default_na=False)
        except pd.errors.EmptyDataError:
            continue
        if df.empty or "run_id" not in df.columns:
            continue
        df = df.copy()
        df["experiment_group"] = group_name
        for col in METRICS_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        metric_frames.append(df.loc[:, METRICS_COLUMNS])

        # Extract one cost row per unique run_id in this group
        run_meta_rows = (
            df.loc[:, ["run_id", "backbone", "direction", "method", "fraction", "seed", "lr"]]
            .drop_duplicates(subset=["run_id"])
            .to_dict("records")
        )
        for rm in run_meta_rows:
            rid = str(rm["run_id"])
            if (group_name, rid) in seen_runs:
                continue
            cost_file = runs_dir / rid / "cost.json"
            if not cost_file.is_file():
                continue
            seen_runs.add((group_name, rid))
            cdata = json.loads(cost_file.read_text(encoding="utf-8"))
            cost_rows.append(
                {
                    "experiment_group": group_name,
                    "run_id": rid,
                    "backbone": rm["backbone"],
                    "direction": rm["direction"],
                    "method": rm["method"],
                    "fraction": rm["fraction"],
                    "seed": rm["seed"],
                    "lr": rm["lr"],
                    "total_params": cdata.get("total_params"),
                    "trainable_params": cdata.get("trainable_params"),
                    "train_seconds": cdata.get("train_seconds"),
                    "gpu_hours": cdata.get("gpu_hours"),
                    "peak_vram_mb": cdata.get("peak_vram_mb"),
                    "gpu_name": cdata.get("gpu_name"),
                    "n_gpus": cdata.get("n_gpus"),
                    "trunc_rate": cdata.get("trunc_rate"),
                    "actual_update_steps": cdata.get("actual_update_steps"),
                    "effective_precision": cdata.get("effective_precision"),
                }
            )

    if not metric_frames:
        raise ValueError(f"No completed Phase 2 runs found under {results_phase2_dir}")

    metrics_df = pd.concat(metric_frames, ignore_index=True).sort_values(
        ["experiment_group", "backbone", "direction", "fraction", "method", "seed", "split", "label_view", "map_method"]
    )
    cost_df = pd.DataFrame(cost_rows, columns=COST_COLUMNS).sort_values(
        ["experiment_group", "backbone", "direction", "fraction", "method", "seed"]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_out = out_dir / "per_seed_metrics_phase2.csv"
    cost_out = out_dir / "per_seed_cost_phase2.csv"
    _atomic_csv(metrics_df, metrics_out)
    _atomic_csv(cost_df, cost_out)
    return {
        "metrics_path": metrics_out,
        "cost_path": cost_out,
        "n_metric_rows": int(len(metrics_df)),
        "n_cost_rows": int(len(cost_df)),
        "groups": sorted(set(metrics_df["experiment_group"].astype(str))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/phase2"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/phase2/tables"))
    args = parser.parse_args()
    res = export_per_seed_tables(args.results_dir, args.out_dir)
    print(
        f"Exported {res['n_metric_rows']} metric rows & {res['n_cost_rows']} run cost rows "
        f"across {res['groups']} -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
