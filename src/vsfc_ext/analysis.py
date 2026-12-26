"""Paired exploratory analysis and 5-table CSV + Markdown export for UIT-VSFC extension."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.common.constants import EMOTIONS7, LABELS3, NEUESC_ORIG_TO_LABEL3
from src.common.textnorm import normalize_text
from src.transfer.protocol import VSMEC_V5_SCORE_LABELS, bootstrap_seed_sd_ratio
from src.transfer.run import score_view
from src.seq.analysis import paired_gain
from src.vsfc_ext.protocol import EXPECTED_SEEDS, load_vsfc_ext_config
from src.zs.infer import _atomic_csv
from src.zs.views import VIEW_LABELS, strict_mask


def _load_test_predictions_by_run_id(root_dir: Path, run_ids: Sequence[str]) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for run_id in run_ids:
        pred_path = root_dir / "runs" / run_id / "predictions_test.csv"
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing predictions_test.csv for {run_id}: {pred_path}")
        out[run_id] = pd.read_csv(pred_path)
    return out


def _select_unique_runs(
    df: pd.DataFrame,
    *,
    direction: str,
    method: str,
    fraction: int = 10,
    seeds: Sequence[int] = EXPECTED_SEEDS,
) -> Dict[int, str]:
    sub = df.loc[
        df["direction"].eq(direction)
        & df["method"].eq(method)
        & df["fraction"].astype(int).eq(int(fraction))
        & df["split"].eq("test")
    ]
    by_seed: Dict[int, str] = {}
    for seed in seeds:
        rids = sorted(set(sub.loc[sub["seed"].astype(int).eq(int(seed)), "run_id"].astype(str)))
        if len(rids) != 1:
            raise ValueError(
                f"Expected exactly 1 run_id for {direction}/{method}/f{fraction}/s{seed}, got {rids}"
            )
        by_seed[int(seed)] = rids[0]
    return by_seed


def _extract_neuesc_toxic_ids(raw_neuesc_full: Optional[Path], clean_dir: Path) -> Optional[set[int]]:
    if raw_neuesc_full is None or not Path(raw_neuesc_full).is_file():
        return None
    raw_df = pd.read_csv(raw_neuesc_full, keep_default_na=False)
    clean_df = pd.read_csv(Path(clean_dir) / "neuesc_100.csv", keep_default_na=False)
    raw_df = raw_df.copy()
    if "id" not in raw_df.columns:
        raw_df["id"] = range(len(raw_df))
    merged = clean_df.merge(raw_df[["id", "text", "sentiment"]], on="id", how="left", suffixes=("_clean", "_raw"))
    if merged["sentiment"].isna().any():
        return None
    match_ok = (
        merged["text_clean"].astype(str).map(normalize_text)
        == merged["text_raw"].astype(str).map(normalize_text)
    ).all()
    if not match_ok:
        return None
    orig_int = pd.to_numeric(merged["sentiment"], errors="coerce").astype(int)
    if not (orig_int.map(NEUESC_ORIG_TO_LABEL3) == merged["label"].astype(int)).all():
        return None
    test_toxic = merged.loc[merged["subset"].eq("test") & (orig_int == 3), "id"].astype(int)
    return set(test_toxic.tolist())


def _filter_prediction_for_view(
    pred_df: pd.DataFrame,
    view: str,
    map_method: str,
    toxic_ids: Optional[set[int]] = None,
) -> Tuple[pd.DataFrame, Tuple[int, ...], np.ndarray, np.ndarray, str]:
    if view == "V3-NEU":
        return pred_df, (0, 1, 2), pred_df["y_true3"].to_numpy(int), pred_df["y_pred3_sum"].to_numpy(int), "none"
    if view == "V3-NEU-noToxic":
        if toxic_ids is None:
            raise ValueError("toxic_ids required for V3-NEU-noToxic")
        sub = pred_df.loc[~pred_df["id"].astype(int).isin(toxic_ids)].copy().reset_index(drop=True)
        return sub, (0, 1, 2), sub["y_true3"].to_numpy(int), sub["y_pred3_sum"].to_numpy(int), "none"
    if view == "V7-VSMEC":
        return pred_df, tuple(range(7)), pred_df["y_true7"].to_numpy(int), pred_df["y_pred7"].to_numpy(int), "none"
    if view == "V5-VSMEC":
        return pred_df, VSMEC_V5_SCORE_LABELS, pred_df["y_true7"].to_numpy(int), pred_df["y_pred7"].to_numpy(int), "none"
    if view == "V3-VSMEC":
        col = "y_pred3_argmax" if map_method == "argmax" else "y_pred3_sum"
        return pred_df, (0, 1, 2), pred_df["y_true3"].to_numpy(int), pred_df[col].to_numpy(int), map_method
    if view == "V3-VSMEC-strict":
        sub = pred_df.loc[strict_mask(pred_df["y_true7"].to_numpy())].copy().reset_index(drop=True)
        col = "y_pred3_argmax" if map_method == "argmax" else "y_pred3_sum"
        return sub, (0, 2), sub["y_true3"].to_numpy(int), sub[col].to_numpy(int), map_method
    raise ValueError(f"Unsupported view: {view!r}")


def _score_arm_seed_df(pred_df: pd.DataFrame, view: str, map_method: str, toxic_ids: Optional[set[int]]) -> Dict[str, Any]:
    if view == "V3-NEU-noToxic":
        sub, labels, _, _, _ = _filter_prediction_for_view(pred_df, view, map_method, toxic_ids)
        return score_view(sub, "V3-NEU", "none")
    return score_view(pred_df, view, map_method)


def _mean_sd(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), (float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)


def _build_arm_payload(
    preds_by_seed: Mapping[int, pd.DataFrame],
    seeds: Sequence[int],
    view: str,
    map_method: str,
    toxic_ids: Optional[set[int]],
) -> Tuple[Dict[str, Any], Tuple[int, ...]]:
    ref_ids = None
    ref_true = None
    labels_tuple: Tuple[int, ...] = ()
    pred_rows: List[np.ndarray] = []
    for seed in seeds:
        sub, labels_tuple, yt, yp, _ = _filter_prediction_for_view(preds_by_seed[seed], view, map_method, toxic_ids)
        cur_ids = sub["id"].to_numpy(dtype=np.int64)
        if ref_ids is None:
            ref_ids = cur_ids
            ref_true = yt
        else:
            if not np.array_equal(cur_ids, ref_ids) or not np.array_equal(yt, ref_true):
                raise ValueError(f"Mismatched test IDs/labels across seeds for view={view}/{map_method}")
        pred_rows.append(yp)
    return {"ids": ref_ids, "y_true": ref_true, "preds": np.vstack(pred_rows), "seeds": list(seeds)}, labels_tuple


def _per_class_rows(
    *,
    target_domain: str,
    arm_label: str,
    preds_by_seed: Mapping[int, pd.DataFrame],
    seeds: Sequence[int],
    view: str,
    map_method: str,
    toxic_ids: Optional[set[int]],
) -> List[Dict[str, Any]]:
    labels_info: Sequence[Tuple[int, str]]
    if view in ("V7-VSMEC", "V5-VSMEC"):
        n_cls = 7 if view == "V7-VSMEC" else 5
        labels_info = [(i, EMOTIONS7[i]) for i in range(n_cls)]
    elif view == "V3-VSMEC-strict":
        # Strict VSMEC exports per-class F1 strictly for negative (0) and positive (2).
        labels_info = [(0, LABELS3[0]), (2, LABELS3[2])]
    else:
        labels_info = [(i, LABELS3[i]) for i in range(3)]

    scores_per_class: Dict[int, List[float]] = {cid: [] for cid, _ in labels_info}
    label_ids = [cid for cid, _ in labels_info]
    for seed in seeds:
        _, _, yt, yp, _ = _filter_prediction_for_view(preds_by_seed[seed], view, map_method, toxic_ids)
        vals = f1_score(yt, yp, labels=label_ids, average=None, zero_division=0)
        for cid, val in zip(label_ids, vals):
            scores_per_class[cid].append(float(val))

    out = []
    for cid, cname in labels_info:
        mean_v, sd_v = _mean_sd(scores_per_class[cid])
        out.append(
            {
                "target_domain": target_domain,
                "arm": arm_label,
                "label_view": view,
                "map_method": map_method,
                "n_seeds": len(seeds),
                "class_id": cid,
                "class_name": cname,
                "f1_mean": mean_v,
                "f1_sd": sd_v,
            }
        )
    return out


def analyze_vsfc_extension(
    results_dir: Union[str, Path],
    core10_dir: Union[str, Path],
    *,
    config_path: Union[str, Path] = "configs/vsfc_source_transfer.yaml",
    clean_dir: Union[str, Path] = "data/clean",
    raw_neuesc_full: Optional[Union[str, Path]] = None,
    out_tables_dir: Optional[Union[str, Path]] = None,
    report_md_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Generate the 5 exploratory CSV tables and Markdown summary comparing UIT-VSFC transfer vs 10% baselines."""
    cfg = load_vsfc_ext_config(config_path)
    res_root = Path(results_dir).resolve()
    core_root = Path(core10_dir).resolve()
    tables_dir = Path(out_tables_dir).resolve() if out_tables_dir is not None else (res_root / "tables")
    report_path = Path(report_md_path).resolve() if report_md_path is not None else (res_root / "visobert_vsfc_source_10pct.md")

    s1_csv = res_root / "vsfc_stage1_runs.csv"
    s2_csv = res_root / "vsfc_ext_runs.csv"
    core_csv = core_root / "phase2_runs.csv"
    for p in (s1_csv, s2_csv, core_csv):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required runs CSV: {p}")

    s1_df = pd.read_csv(s1_csv, keep_default_na=False)
    s2_df = pd.read_csv(s2_csv, keep_default_na=False)
    core_df = pd.read_csv(core_csv, keep_default_na=False)
    seeds = list(cfg["stage1_vsfc"]["seeds"])

    # 1. Stage-1 in-domain UIT-VSFC metrics table (dev & test per seed + Mean/SD rows)
    s1_rows: List[Dict[str, Any]] = []
    for split in ("dev", "test"):
        sub = s1_df.loc[s1_df["split"].eq(split)].sort_values("seed")
        if sorted(sub["seed"].astype(int).tolist()) != seeds:
            raise ValueError(f"Incomplete Stage-1 seeds for split={split}: {sub['seed'].tolist()}")
        for _, r in sub.iterrows():
            f1s = json.loads(str(r["f1_per_class"]))
            s1_rows.append(
                {
                    "row_type": "per_seed",
                    "split": split,
                    "seed": int(r["seed"]),
                    "run_id": r["run_id"],
                    "n_eval": int(r["n_eval"]),
                    "macro_f1": float(r["macro_f1"]),
                    "macro_f1_sd": np.nan,
                    "weighted_f1": float(r["weighted_f1"]),
                    "accuracy": float(r["accuracy"]),
                    "f1_neg": float(f1s[0]),
                    "f1_neu": float(f1s[1]),
                    "f1_pos": float(f1s[2]),
                }
            )
        mf1_m, mf1_sd = _mean_sd(sub["macro_f1"].astype(float).tolist())
        wf1_m, _ = _mean_sd(sub["weighted_f1"].astype(float).tolist())
        acc_m, _ = _mean_sd(sub["accuracy"].astype(float).tolist())
        f1_mat = np.array([json.loads(str(x)) for x in sub["f1_per_class"]], dtype=float)
        s1_rows.append(
            {
                "row_type": "summary_mean_sd",
                "split": split,
                "seed": "mean_sd",
                "run_id": "ALL_5_SEEDS",
                "n_eval": int(sub["n_eval"].iloc[0]),
                "macro_f1": mf1_m,
                "macro_f1_sd": mf1_sd,
                "weighted_f1": wf1_m,
                "accuracy": acc_m,
                "f1_neg": float(f1_mat[:, 0].mean()),
                "f1_neu": float(f1_mat[:, 1].mean()),
                "f1_pos": float(f1_mat[:, 2].mean()),
            }
        )
    s1_table = pd.DataFrame(s1_rows)
    _atomic_csv(s1_table, tables_dir / "vsfc_stage1_indomain_metrics.csv")

    # 2. Manifest table across all 15 runs
    manifest_rows: List[Dict[str, Any]] = []
    for _, r in s1_df.loc[s1_df["split"].eq("test")].sort_values("seed").iterrows():
        rid = str(r["run_id"])
        meta = json.loads((res_root / "runs" / rid / "metadata.json").read_text(encoding="utf-8"))
        metrics = json.loads((res_root / "runs" / rid / "metrics.json").read_text(encoding="utf-8"))
        cost = json.loads((res_root / "runs" / rid / "cost.json").read_text(encoding="utf-8"))
        manifest_rows.append(
            {
                "stage": "stage1_source",
                "direction": "VSFC3",
                "seed": int(r["seed"]),
                "lr": float(r["lr"]),
                "run_id": rid,
                "primary_view": "V3-VSFC",
                "dev_selection_score": float(r["dev_selection_score"]),
                "test_macro_f1": float(r["macro_f1"]),
                "test_accuracy": float(r["accuracy"]),
                "best_epoch": metrics.get("best_epoch"),
                "actual_update_steps": metrics.get("actual_update_steps"),
                "train_seconds": cost.get("train_seconds"),
                "gpu_hours": cost.get("gpu_hours"),
                "peak_vram_mb": cost.get("peak_vram_mb"),
                "ids_sha256": meta["data_provenance"]["ids_sha256"],
                "source_encoder_sha256": "",
            }
        )

    sc_ids = _select_unique_runs(s2_df, direction="SC", method="seq-vsfc", fraction=10, seeds=seeds)
    sd_ids = _select_unique_runs(s2_df, direction="SD", method="seq-vsfc", fraction=10, seeds=seeds)
    for direction, rid_map, prim_view in (("SC", sc_ids, "V3-NEU"), ("SD", sd_ids, "V7-VSMEC")):
        for seed in seeds:
            rid = rid_map[seed]
            meta = json.loads((res_root / "runs" / rid / "metadata.json").read_text(encoding="utf-8"))
            metrics = json.loads((res_root / "runs" / rid / "metrics.json").read_text(encoding="utf-8"))
            cost = json.loads((res_root / "runs" / rid / "cost.json").read_text(encoding="utf-8"))
            row_df = s2_df.loc[
                s2_df["run_id"].eq(rid) & s2_df["split"].eq("test") & s2_df["label_view"].eq(prim_view)
            ].iloc[0]
            manifest_rows.append(
                {
                    "stage": "stage2_target",
                    "direction": direction,
                    "seed": seed,
                    "lr": float(row_df["lr"]),
                    "run_id": rid,
                    "primary_view": prim_view,
                    "dev_selection_score": float(row_df["dev_selection_score"]),
                    "test_macro_f1": float(row_df["macro_f1"]),
                    "test_accuracy": float(row_df["accuracy"]),
                    "best_epoch": metrics.get("best_epoch"),
                    "actual_update_steps": metrics.get("actual_update_steps"),
                    "train_seconds": cost.get("train_seconds"),
                    "gpu_hours": cost.get("gpu_hours"),
                    "peak_vram_mb": cost.get("peak_vram_mb"),
                    "ids_sha256": meta["data_provenance"]["ids_sha256"],
                    "source_encoder_sha256": meta["source_ckpt_provenance"].get("encoder_sha256", ""),
                }
            )
    manifest_df = pd.DataFrame(manifest_rows)
    _atomic_csv(manifest_df, tables_dir / "vsfc_ext_manifest_15runs.csv")

    # 3. Load test predictions for SC/SD and 10% baselines (DFT & Seq from SA/SB)
    sc_preds_by_id = _load_test_predictions_by_run_id(res_root, list(sc_ids.values()))
    sd_preds_by_id = _load_test_predictions_by_run_id(res_root, list(sd_ids.values()))
    sa_dft_ids = _select_unique_runs(core_df, direction="SA", method="dft", fraction=10, seeds=seeds)
    sa_seq_ids = _select_unique_runs(core_df, direction="SA", method="seq", fraction=10, seeds=seeds)
    sb_dft_ids = _select_unique_runs(core_df, direction="SB", method="dft", fraction=10, seeds=seeds)
    sb_seq_ids = _select_unique_runs(core_df, direction="SB", method="seq", fraction=10, seeds=seeds)
    core_preds_by_id = _load_test_predictions_by_run_id(
        core_root,
        list(sa_dft_ids.values()) + list(sa_seq_ids.values()) + list(sb_dft_ids.values()) + list(sb_seq_ids.values()),
    )

    sc_preds = {s: sc_preds_by_id[sc_ids[s]] for s in seeds}
    sd_preds = {s: sd_preds_by_id[sd_ids[s]] for s in seeds}
    sa_dft_preds = {s: core_preds_by_id[sa_dft_ids[s]] for s in seeds}
    sa_seq_preds = {s: core_preds_by_id[sa_seq_ids[s]] for s in seeds}
    sb_dft_preds = {s: core_preds_by_id[sb_dft_ids[s]] for s in seeds}
    sb_seq_preds = {s: core_preds_by_id[sb_seq_ids[s]] for s in seeds}

    raw_full_path = Path(raw_neuesc_full) if raw_neuesc_full is not None else Path("data/raw/NEU_ESC_full.csv")
    toxic_ids = _extract_neuesc_toxic_ids(raw_full_path, Path(clean_dir))

    neuesc_views: List[Tuple[str, str]] = [("V3-NEU", "none")]
    if toxic_ids is not None:
        sample_df = next(iter(sc_preds.values()))
        non_toxic_n = int((~sample_df["id"].astype(int).isin(toxic_ids)).sum())
        if len(sample_df) == 6613:
            assert non_toxic_n == 6438, f"Expected 6438 non-toxic NEU-ESC test rows, got {non_toxic_n}"
        if non_toxic_n > 0:
            neuesc_views.append(("V3-NEU-noToxic", "none"))

    vsmec_views: List[Tuple[str, str]] = [
        ("V7-VSMEC", "none"),
        ("V5-VSMEC", "none"),
        ("V3-VSMEC", "sum"),
        ("V3-VSMEC", "argmax"),
        ("V3-VSMEC-strict", "sum"),
        ("V3-VSMEC-strict", "argmax"),
    ]

    # 4. Summary table, Per-class table & Exploratory Contrast table
    summary_rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []
    contrast_rows: List[Dict[str, Any]] = []

    stat_cfg = cfg["statistics"]
    boot_n = int(stat_cfg["boot"])
    boot_seed = int(stat_cfg["boot_seed"])
    ci_level = float(stat_cfg["ci"])

    groups = [
        (
            "neuesc",
            "SC",
            neuesc_views,
            [
                ("dft_10", "DFT (Target 10%)", sa_dft_preds),
                ("seq_vsmec_10", "Seq (Source: UIT-VSMEC)", sa_seq_preds),
                ("seq_vsfc_10", "Seq (Source: UIT-VSFC)", sc_preds),
            ],
        ),
        (
            "vsmec",
            "SD",
            vsmec_views,
            [
                ("dft_10", "DFT (Target 10%)", sb_dft_preds),
                ("seq_neuesc_10", "Seq (Source: NEU-ESC)", sb_seq_preds),
                ("seq_vsfc_10", "Seq (Source: UIT-VSFC)", sd_preds),
            ],
        ),
    ]

    for tgt_domain, vsfc_dir, views_list, arms in groups:
        for view, mapping in views_list:
            for arm_key, arm_label, arm_preds in arms:
                seed_metrics = [_score_arm_seed_df(arm_preds[s], view, mapping, toxic_ids) for s in seeds]
                mf1_m, mf1_sd = _mean_sd([m["macro_f1"] for m in seed_metrics])
                wf1_m, wf1_sd = _mean_sd([m["weighted_f1"] for m in seed_metrics])
                acc_m, acc_sd = _mean_sd([m["accuracy"] for m in seed_metrics])
                summary_rows.append(
                    {
                        "target_domain": tgt_domain,
                        "vsfc_direction": vsfc_dir,
                        "arm": arm_key,
                        "arm_label": arm_label,
                        "label_view": view,
                        "map_method": mapping,
                        "n_seeds": len(seeds),
                        "n_eval": int(seed_metrics[0]["n_eval"]),
                        "macro_f1_mean": mf1_m,
                        "macro_f1_sd": mf1_sd,
                        "weighted_f1_mean": wf1_m,
                        "weighted_f1_sd": wf1_sd,
                        "accuracy_mean": acc_m,
                        "accuracy_sd": acc_sd,
                    }
                )
                per_class_rows.extend(
                    _per_class_rows(
                        target_domain=tgt_domain,
                        arm_label=arm_key,
                        preds_by_seed=arm_preds,
                        seeds=seeds,
                        view=view,
                        map_method=mapping,
                        toxic_ids=toxic_ids,
                    )
                )

            # Paired exploratory contrasts against DFT and against old-source Seq
            new_arm_payload, labels_tuple = _build_arm_payload(arms[2][2], seeds, view, mapping, toxic_ids)
            for ref_idx, cname in ((0, "seq_vsfc_minus_dft"), (1, "seq_vsfc_minus_seq_old")):
                ref_key, _, ref_preds = arms[ref_idx]
                ref_arm_payload, _ = _build_arm_payload(ref_preds, seeds, view, mapping, toxic_ids)
                est = paired_gain(ref_arm_payload, new_arm_payload, labels_tuple, seeds, boot=boot_n, seed=boot_seed, ci=ci_level)
                sd_ratio = bootstrap_seed_sd_ratio(ref_arm_payload, new_arm_payload, labels_tuple, seeds, boot=boot_n, boot_seed=boot_seed, ci=ci_level)
                contrast_rows.append(
                    {
                        "target_domain": tgt_domain,
                        "vsfc_direction": vsfc_dir,
                        "fraction": 10,
                        "contrast": cname,
                        "ref_arm": ref_key,
                        "new_arm": arms[2][0],
                        "label_view": view,
                        "map_method": mapping,
                        "n_seeds": len(seeds),
                        "seeds": ",".join(str(s) for s in seeds),
                        "ref_macro_f1": est["base_f1"],
                        "new_macro_f1": est["seq_f1"],
                        "ref_sd": est["base_std"],
                        "new_sd": est["seq_std"],
                        "delta_point": est["point"],
                        "ci_lo": est["ci_lo"],
                        "ci_hi": est["ci_hi"],
                        "se": est["se"],
                        "n_seed_pos": est["n_seed_pos"],
                        "p_boot": est["p_boot"],
                        "sd_ratio_defined": sd_ratio["defined"],
                        "sd_ratio_point": sd_ratio["point"],
                        "sd_ratio_ci_lo": sd_ratio["ci_lo"],
                        "sd_ratio_ci_hi": sd_ratio["ci_hi"],
                        "primary": False,
                        "exploratory": True,
                        "p_holm": np.nan,
                        "significant": None,
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    contrasts_df = pd.DataFrame(contrast_rows)
    _atomic_csv(summary_df, tables_dir / "vsfc_ext_10pct_summary.csv")
    _atomic_csv(per_class_df, tables_dir / "vsfc_ext_10pct_per_class_f1.csv")
    _atomic_csv(contrasts_df, tables_dir / "vsfc_ext_10pct_contrasts.csv")

    # 5. Markdown summary report
    s1_test = s1_table.loc[(s1_table["row_type"] == "summary_mean_sd") & (s1_table["split"] == "test")].iloc[0]
    lines = [
        "# Thực nghiệm Mở rộng Miền nguồn UIT-VSFC (10% Dữ liệu đích, `phase2-vsfc-ext-v1`)",
        "",
        f"- **Pha 1 (`ViSoBERT` trên `UIT-VSFC` 100% test, n=5 seeds):** Macro-F1 = `{s1_test['macro_f1']:.4f}` (SD `{s1_test['macro_f1_sd']:.4f}`), Accuracy = `{s1_test['accuracy']:.4f}`.",
        "- **Chế độ kiểm định:** Toàn bộ chênh lệch là **thăm dò** (`primary=False`, `exploratory=True`, `p_holm=NaN`, Bootstrap ghép cặp `10.000` mẫu).",
        "",
        "## Hiệu năng tại mức 10% (`Mean ± SD`, 5 seeds)",
        "",
    ]
    for _, row in summary_df.iterrows():
        if (row["target_domain"] == "neuesc" and row["label_view"] == "V3-NEU") or (
            row["target_domain"] == "vsmec" and row["label_view"] in ("V7-VSMEC", "V5-VSMEC", "V3-VSMEC-strict") and row["map_method"] in ("none", "sum")
        ):
            lines.append(
                f"- `{row['target_domain']}` / `{row['arm_label']}` (`{row['label_view']}`, `{row['map_method']}`): "
                f"Macro-F1 = `{row['macro_f1_mean']:.4f} ± {row['macro_f1_sd']:.4f}` | Acc = `{row['accuracy_mean']:.4f}`"
            )
    lines.extend(["", "## Chênh lệch ghép cặp thăm dò (95% Bootstrap CI)", ""])
    for _, row in contrasts_df.iterrows():
        if (row["target_domain"] == "neuesc" and row["label_view"] in ("V3-NEU", "V3-NEU-noToxic")) or (
            row["target_domain"] == "vsmec" and row["map_method"] in ("none", "sum")
        ):
            lines.append(
                f"- `{row['vsfc_direction']}` `{row['contrast']}` (`{row['label_view']}/{row['map_method']}`): "
                f"`{row['delta_point']:+.4f}` [{row['ci_lo']:+.4f}, {row['ci_hi']:+.4f}] (`p_boot={row['p_boot']:.4f}`, exploratory)"
            )
    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")

    return {
        "tables_dir": tables_dir,
        "report_path": report_path,
        "stage1_table": s1_table,
        "manifest_df": manifest_df,
        "summary_df": summary_df,
        "per_class_df": per_class_df,
        "contrasts_df": contrasts_df,
    }
