"""Lock Task 10 LLRD & LoRA hyperparameters strictly on dev sweeps (`phase2-v1`)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from src.common.hashing import sha256_file
from src.transfer.llrd import llrd_run_overrides, parse_llrd_method
from src.transfer.lora import lora_run_overrides, parse_lora_method
from src.transfer.models import artifact_path
from src.transfer.protocol import canonical_digest, load_phase2_config, should_extend_lora_epochs
from src.transfer.run import atomic_json
from src.transfer.subsets import load_phase2_target_splits
from src.zs.infer import _atomic_csv


def _load_and_verify_p1_selection(p1_selection_path: Path, cfg: Mapping[str, Any]) -> Dict[str, Any]:
    p1_path = Path(p1_selection_path)
    if not p1_path.is_file():
        raise FileNotFoundError(f"Missing P1 selection file: {p1_path}")
    p1 = json.loads(p1_path.read_text(encoding="utf-8"))
    if p1.get("protocol_version") != cfg["protocol_version"]:
        raise ValueError("P1 selection protocol_version mismatch")
    if p1.get("protocol_hash") != canonical_digest(cfg):
        raise ValueError("P1 selection protocol_hash mismatch")
    return p1


def _expected_sweep_settings(method: str, lr: float, epochs: int, cfg: Mapping[str, Any]) -> Dict[str, Any]:
    base = {**cfg["training"], "lr": float(lr), "epochs": int(epochs)}
    decay = parse_llrd_method(method, cfg)
    if decay is not None:
        return {**base, **llrd_run_overrides(decay)}
    rank = parse_lora_method(method, cfg)
    if rank is not None:
        return {**base, **lora_run_overrides(rank, cfg["sweeps"]["lora"])}
    raise ValueError(f"Unsupported Task 10 sweep method: {method!r}")


def select_phase2_p2_hparams(
    results_dir: str | Path,
    p1_selection_path: str | Path,
    out: Optional[str | Path] = None,
    config_path: str | Path = "configs/transfer.yaml",
    *,
    allow_pending_extension: bool = False,
) -> Dict[str, Any]:
    """Validate complete Task 10 dev-only sweep runs and lock `selection_p2_hparams.json`."""
    cfg = load_phase2_config(config_path)
    p1 = _load_and_verify_p1_selection(Path(p1_selection_path), cfg)

    root = Path(results_dir)
    csv_path = root / "phase2_runs.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing sweep phase2_runs.csv: {csv_path}")
    if list((root / "runs").glob("*/predictions_test.csv")):
        raise ValueError("predictions_test.csv detected in Task 10 sweep directory")

    frame = pd.read_csv(csv_path, keep_default_na=False)
    if frame.empty:
        raise ValueError("Empty phase2_runs.csv in Task 10 sweep directory")
    if not frame.run_mode.eq("sweep").all():
        raise ValueError("Non-sweep rows detected in Task 10 sweep phase2_runs.csv")
    if not frame.split.eq("dev").all():
        raise ValueError("test rows detected in Task 10 sweep")
    if not frame.backbone.eq("ViSoBERT").all() or not frame.fraction.astype(int).eq(10).all() or not frame.seed.astype(int).eq(0).all():
        raise ValueError("Task 10 sweep must contain only ViSoBERT at fraction=10, seed=0")
    if set(frame.protocol_version) != {cfg["protocol_version"]}:
        raise ValueError("Mixed/missing protocol_version in Task 10 sweep")
    if "max_examples" in frame and not frame.max_examples.eq("").all():
        raise ValueError("Truncated sweep cannot select research hyperparameters")
    if frame.git_commit.nunique() != 1:
        raise ValueError("Mixed git_commit in Task 10 sweep")

    run_details: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    code_hashes = set()
    for row in frame.itertuples(index=False):
        run_id = str(row.run_id)
        if run_id in run_details:
            _, prev_metrics = run_details[run_id]
            run_details[run_id] = (run_details[run_id][0], prev_metrics)
            continue
        run_dir = root / "runs" / run_id
        completion = json.loads((run_dir / "completion.json").read_text(encoding="utf-8"))
        artifacts = completion.get("artifacts", {})
        required = {"config.yaml", "metadata.json", "metrics.json", "predictions_dev.csv", "cost.json"}
        if (
            completion.get("complete") is not True
            or not required.issubset(artifacts)
            or (run_dir / "predictions_test.csv").exists()
            or any(
                not artifact_path(run_dir, p).is_file() or sha256_file(artifact_path(run_dir, p)) != digest
                for p, digest in artifacts.items()
            )
        ):
            raise ValueError(f"Incomplete/tampered Task 10 sweep artifacts: {run_id}")

        effective = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        if effective.get("protocol_cfg") != cfg:
            raise ValueError(f"Sweep does not match locked protocol_cfg: {run_id}")
        eff_epochs = int(effective["settings"]["epochs"])
        expected_settings = _expected_sweep_settings(str(row.method), float(row.lr), eff_epochs, cfg)
        if effective.get("settings") != expected_settings:
            raise ValueError(f"Sweep settings mismatch for {run_id}: {effective.get('settings')} != {expected_settings}")

        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        if metrics.get("test_metrics") is not None or not np.isclose(
            float(metrics["dev_selection_score"]), float(row.dev_selection_score), rtol=0.0, atol=1e-12
        ):
            raise ValueError(f"Sweep score/test isolation mismatch for {run_id}")

        provenance = json.loads((root / "work" / run_id / "provenance.json").read_text(encoding="utf-8"))
        if provenance.get("fingerprint") != completion.get("fingerprint"):
            raise ValueError(f"Sweep fingerprint mismatch for {run_id}")
        hooks = provenance.get("effective", {}).get("hooks", {})
        method_str = str(row.method)
        if method_str.startswith("seq-llrd-") and not hooks.get("optimizer"):
            raise ValueError(f"LLRD sweep run missing optimizer hook provenance: {run_id}")
        if method_str.startswith("seq-lora-") and not hooks.get("adapter"):
            raise ValueError(f"LoRA sweep run missing adapter hook provenance: {run_id}")

        code_hashes.add(canonical_digest(provenance["source_code_sha256"]))
        run_details[run_id] = (eff_epochs, metrics)

    if len(code_hashes) != 1:
        raise ValueError("Mixed source_code_sha256 in Task 10 sweep")

    grid = frame.copy()
    grid["effective_epochs"] = [run_details[str(rid)][0] for rid in grid["run_id"]]

    base_epochs = int(cfg["training"]["epochs"])
    decay_grid = [float(x) for x in cfg["sweeps"]["llrd"]["decay_grid"]]
    lora_cfg = cfg["sweeps"]["lora"]
    rank_grid = [int(x) for x in lora_cfg["rank_grid"]]
    lora_lr_grid = [float(x) for x in lora_cfg["lr_grid"]]

    selected: Dict[str, Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []
    pending_extensions: List[Dict[str, Any]] = []

    for direction in ("SA", "SB"):
        domain_all = grid.loc[grid.direction.eq(direction)]
        if domain_all.empty:
            raise ValueError(f"Missing Task 10 sweep rows for direction {direction}")
        if domain_all.data_hash.nunique() != 1 or domain_all.ids_sha256.nunique() != 1:
            raise ValueError(f"Mixed/missing data_hash or ids_sha256 for {direction}")

        seq_p1 = p1["selected"][f"ViSoBERT/{direction}/seq"]
        if str(domain_all["data_hash"].iloc[0]) != str(seq_p1["data_hash"]):
            raise ValueError(f"Data hash mismatch between P1 selection and Task 10 sweep for {direction}")
        seq_lr = float(seq_p1["lr"])
        view = cfg["directions"][direction]["dev_selection_view"]
        domain = domain_all.loc[domain_all.label_view.eq(view) & domain_all.map_method.eq("none")].copy()

        # 1. Select LLRD decay (at locked Seq LR, epochs=10)
        llrd_all = domain.loc[domain.method.str.startswith("seq-llrd-")].copy()
        expected_llrd_methods = {f"seq-llrd-d{d:g}": d for d in decay_grid}
        if (
            len(llrd_all) != len(expected_llrd_methods)
            or set(llrd_all["method"].tolist()) != set(expected_llrd_methods.keys())
            or not (llrd_all["effective_epochs"] == base_epochs).all()
            or not np.allclose(llrd_all["lr"].astype(float).to_numpy(), seq_lr, rtol=0.0, atol=1e-12)
        ):
            raise ValueError(f"Incomplete/invalid LLRD sweep grid for {direction}")
        llrd_all["decay"] = [expected_llrd_methods[str(m)] for m in llrd_all["method"]]
        llrd_all["dev_score_f"] = llrd_all["dev_selection_score"].astype(float)
        if not np.isfinite(llrd_all["dev_score_f"].to_numpy()).all():
            raise ValueError(f"Nonfinite dev_selection_score in LLRD sweep for {direction}")
        llrd_win = llrd_all.sort_values(["dev_score_f", "decay"], ascending=[False, True]).iloc[0]
        llrd_rec = {
            "backbone": "ViSoBERT",
            "direction": direction,
            "family": "llrd",
            "method": str(llrd_win["method"]),
            "decay": float(llrd_win["decay"]),
            "r": None,
            "lora_alpha": None,
            "lr": float(llrd_win["lr"]),
            "epochs": base_epochs,
            "extended_to_15": False,
            "dev_selection_score": float(llrd_win["dev_score_f"]),
            "ep10_best_epoch": float(run_details[str(llrd_win["run_id"])][1]["best_epoch"]),
            "ep10_run_id": str(llrd_win["run_id"]),
            "ep10_dev_selection_score": float(llrd_win["dev_score_f"]),
            "data_hash": str(llrd_win["data_hash"]),
            "ids_sha256": str(llrd_win["ids_sha256"]),
            "run_id": str(llrd_win["run_id"]),
            "grid_edge": bool(float(llrd_win["decay"]) in (min(decay_grid), max(decay_grid))),
        }
        selected[f"ViSoBERT/{direction}/llrd"] = llrd_rec
        records.append(llrd_rec)

        # 2. Select LoRA (r in {8, 16} x lr in {1e-4, 3e-4, 5e-4}) + unconverged 15-epoch extension
        lora_all = domain.loc[domain.method.str.startswith("seq-lora-")].copy()
        lora_base = lora_all.loc[lora_all["effective_epochs"] == base_epochs].copy()
        expected_lora_pairs = {(f"seq-lora-r{r}", lr_val) for r in rank_grid for lr_val in lora_lr_grid}
        actual_lora_pairs = {(str(r.method), float(r.lr)) for r in lora_base.itertuples(index=False)}
        if len(lora_base) != len(expected_lora_pairs) or actual_lora_pairs != expected_lora_pairs:
            raise ValueError(f"Incomplete/duplicate LoRA 10-epoch sweep grid for {direction}: {actual_lora_pairs}")
        lora_base["r"] = [int(parse_lora_method(str(m), cfg)) for m in lora_base["method"]]
        lora_base["lr_f"] = lora_base["lr"].astype(float)
        lora_base["dev_score_f"] = lora_base["dev_selection_score"].astype(float)
        if not np.isfinite(lora_base["dev_score_f"].to_numpy()).all():
            raise ValueError(f"Nonfinite dev_selection_score in LoRA sweep for {direction}")
        lora_win10 = lora_base.sort_values(["dev_score_f", "lr_f", "r"], ascending=[False, True, True]).iloc[0]

        win10_id = str(lora_win10["run_id"])
        win10_metrics = run_details[win10_id][1]
        best_ep10 = int(round(float(win10_metrics["best_epoch"])))
        early_stop10 = bool(win10_metrics["early_stopped"])
        should_ext, target_epochs = should_extend_lora_epochs(best_ep10, early_stop10, cfg)

        lora_extra = lora_all.loc[lora_all["effective_epochs"] != base_epochs].copy()
        win10_r = int(lora_win10["r"])
        win10_lr = float(lora_win10["lr_f"])
        win10_method = str(lora_win10["method"])

        if not should_ext:
            if not lora_extra.empty:
                raise ValueError(f"Unexpected extended-epoch LoRA runs for {direction} when extension rule did not trigger")
            final_id = win10_id
            final_score = float(lora_win10["dev_score_f"])
            final_epochs = base_epochs
            extended = False
        else:
            matches_ext = lora_extra.loc[
                lora_extra["method"].eq(win10_method)
                & (lora_extra["effective_epochs"] == int(target_epochs))
                & np.isclose(lora_extra["lr"].astype(float).to_numpy(), win10_lr, rtol=0.0, atol=1e-12)
            ]
            if len(lora_extra) != len(matches_ext) or len(matches_ext) > 1:
                raise ValueError(f"Unexpected extra extended-epoch LoRA sweep runs for {direction}")
            if matches_ext.empty:
                if allow_pending_extension:
                    pending_extensions.append(
                        {
                            "direction": direction,
                            "family": "lora",
                            "method": win10_method,
                            "r": win10_r,
                            "lr": win10_lr,
                            "epochs": int(target_epochs),
                            "ep10_run_id": win10_id,
                            "ep10_best_epoch": float(win10_metrics["best_epoch"]),
                            "ep10_early_stopped": early_stop10,
                            "ep10_dev_selection_score": float(lora_win10["dev_score_f"]),
                        }
                    )
                    continue
                raise ValueError(
                    f"Missing required {target_epochs}-epoch confirmation sweep for {direction}/{win10_method}/lr={win10_lr:g}"
                )
            ext_row = matches_ext.iloc[0]
            final_id = str(ext_row["run_id"])
            final_score = float(ext_row["dev_selection_score"])
            final_epochs = int(target_epochs)
            extended = True

        lora_rec = {
            "backbone": "ViSoBERT",
            "direction": direction,
            "family": "lora",
            "method": win10_method,
            "decay": None,
            "r": win10_r,
            "lora_alpha": int(lora_cfg["alpha_multiplier"]) * win10_r,
            "lr": win10_lr,
            "epochs": final_epochs,
            "extended_to_15": extended,
            "dev_selection_score": final_score,
            "ep10_best_epoch": float(win10_metrics["best_epoch"]),
            "ep10_run_id": win10_id,
            "ep10_dev_selection_score": float(lora_win10["dev_score_f"]),
            "data_hash": str(lora_win10["data_hash"]),
            "ids_sha256": str(lora_win10["ids_sha256"]),
            "run_id": final_id,
            "grid_edge": bool(win10_lr in (min(lora_lr_grid), max(lora_lr_grid))),
        }
        selected[f"ViSoBERT/{direction}/lora"] = lora_rec
        records.append(lora_rec)

    if pending_extensions:
        return {
            "status": "pending_extension",
            "protocol_version": cfg["protocol_version"],
            "protocol_hash": canonical_digest(cfg),
            "pending_extensions": pending_extensions,
            "selected_partial": selected,
        }

    result = {
        "status": "locked",
        "protocol_version": cfg["protocol_version"],
        "protocol_hash": canonical_digest(cfg),
        "p1_selection_sha256": sha256_file(p1_selection_path),
        "tie_breakers": {"llrd": "smaller_decay", "lora": "smaller_lr_then_smaller_r"},
        "pending_extensions": [],
        "selected": selected,
    }
    atomic_json(Path(out) if out else root / "selection_p2_hparams.json", result)
    _atomic_csv(pd.DataFrame(records), root / "p2_hparam_selection.csv")
    return result


def validate_p2_selection_lock(
    p2_selection_path: str | Path,
    *,
    cfg: Mapping[str, Any],
    backbone: str,
    direction: str,
    method: str,
    lr: float,
    epochs_override: Optional[int] = None,
    clean_dir: str | Path = "data/clean",
    subsets_dir: str | Path = "data/stratified_subsets",
    fraction: int = 10,
    seed: int = 0,
) -> Dict[str, Any]:
    """Validate that a Task 10 `main` run strictly obeys `selection_p2_hparams.json`."""
    sel_path = Path(p2_selection_path)
    if not sel_path.is_file():
        raise FileNotFoundError(f"Missing P2 selection lock file: {sel_path}")
    payload = json.loads(sel_path.read_text(encoding="utf-8"))
    if payload.get("status") != "locked":
        raise ValueError(f"P2 selection file is not locked: {payload.get('status')!r}")
    if payload.get("protocol_version") != cfg["protocol_version"] or payload.get("protocol_hash") != canonical_digest(cfg):
        raise ValueError("Locked P2 hyperparameter selection does not match protocol")

    if parse_llrd_method(method, cfg) is not None:
        family = "llrd"
    elif parse_lora_method(method, cfg) is not None:
        family = "lora"
    else:
        raise ValueError(f"--p2-selection-path is only valid for seq-llrd-* / seq-lora-*, got {method!r}")

    key = f"{backbone}/{direction}/{family}"
    selected_map = payload.get("selected") or {}
    if key not in selected_map:
        raise KeyError(f"Missing {key!r} in locked P2 selection")
    rec = selected_map[key]

    if str(rec["method"]) != str(method):
        raise ValueError(f"Locked P2 method mismatch for {key}: expected {rec['method']!r}, got {method!r}")
    if not math.isclose(float(rec["lr"]), float(lr), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Locked P2 lr mismatch for {key}: expected {rec['lr']}, got {lr}")

    effective_epochs = int(cfg["training"]["epochs"] if epochs_override is None else epochs_override)
    if int(rec["epochs"]) != effective_epochs:
        raise ValueError(
            f"Locked P2 epochs mismatch for {key}: expected {rec['epochs']}, got {effective_epochs}"
        )

    target_domain = cfg["directions"][direction]["target"]
    _, _, _, split_meta = load_phase2_target_splits(
        target_domain,
        int(fraction),
        int(seed),
        clean_dir=clean_dir,
        subsets_dir=subsets_dir,
        include_test=False,
    )
    actual_data_hash = canonical_digest(split_meta["source_files_sha256"])
    if str(rec["data_hash"]) != actual_data_hash:
        raise ValueError(f"Locked P2 data_hash mismatch for {key}: {rec['data_hash']} != {actual_data_hash}")
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/phase2/task10_sweep")
    parser.add_argument("--p1-selection-path", required=True)
    parser.add_argument("--out")
    parser.add_argument("--config", default="configs/transfer.yaml")
    parser.add_argument("--allow-pending-extension", action="store_true")
    args = parser.parse_args()
    result = select_phase2_p2_hparams(
        args.results_dir,
        args.p1_selection_path,
        out=args.out,
        config_path=args.config,
        allow_pending_extension=args.allow_pending_extension,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
