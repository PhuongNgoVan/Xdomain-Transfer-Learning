"""Stage-1 (UIT-VSFC) and Stage-2 (SC/SD 10%) execution with provenance and SKIP."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, Mapping, Optional, Union

import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
import yaml

from src.common.hashing import sha256_file
from src.common.seed import set_seed
from src.transfer.models import artifact_path, count_model_parameters, file_hashes
from src.transfer.protocol import canonical_digest, compute_dev_selection_score
from src.transfer.run import atomic_json, hook_identity, required_views, score_view
from src.transfer.trainer import Phase2Trainer
from src.plm.model_ckpt import Stage1Classifier, _find_encoder_weight_file
from src.vsfc_ext.data import load_vsfc_stage1_splits, load_vsfc_stage2_target_data
from src.vsfc_ext.protocol import (
    build_vsfc_stage1_run_id,
    build_vsfc_stage2_run_id,
    compute_vsfc_ext_cfg_hash8,
    load_vsfc_ext_config,
)
from src.zs.infer import _atomic_csv, _git_commit, _prediction_frame
from src.zs.mapping import validate_probabilities

TOKENIZER_MARKER_FILES = (
    "tokenizer.json",
    "sentencepiece.bpe.model",
    "vocab.txt",
    "tokenizer_config.json",
)


def _source_code_sha256() -> Dict[str, str]:
    ext_files = {
        f"vsfc_ext/{p.name}": sha256_file(p)
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    phase2_dir = Path(__file__).resolve().parent.parent / "phase2"
    plm_dir = Path(__file__).resolve().parent.parent / "plm"
    for rel_path in (
        phase2_dir / "trainer.py",
        phase2_dir / "subsets.py",
        phase2_dir / "protocol.py",
        plm_dir / "model_ckpt.py",
    ):
        ext_files[f"{rel_path.parent.name}/{rel_path.name}"] = sha256_file(rel_path)
    return ext_files


def _update_stage1_hash_manifest(
    manifest_path: Path,
    ckpt_key: str,
    entry: Mapping[str, Any],
) -> None:
    payload: Dict[str, Any] = {}
    if manifest_path.is_file():
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            payload = loaded
    payload[ckpt_key] = dict(entry)
    atomic_json(manifest_path, payload)


def _check_existing_completion(
    *,
    completion_path: Path,
    fingerprint: str,
    required: set[str],
    run_dir: Path,
    save_ckpt: bool,
    checkpoint: Path,
    prior: pd.DataFrame,
    views: list[tuple[str, str, str]],
) -> bool:
    if not completion_path.exists():
        return False
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    if completion.get("fingerprint") != fingerprint:
        raise ValueError("Completion fingerprint mismatch; use separate results directory")
    artifacts = completion.get("artifacts", {})
    valid = completion.get("complete") is True and required.issubset(artifacts)
    valid = valid and all(
        artifact_path(run_dir, p).is_file() and sha256_file(artifact_path(run_dir, p)) == h
        for p, h in artifacts.items()
    )
    if save_ckpt:
        if not checkpoint.is_dir():
            return False
        ckpt_files = file_hashes(checkpoint)
        valid = valid and bool(ckpt_files) and bool(completion.get("ckpt_path"))
        valid = valid and set(ckpt_files) == set(completion.get("checkpoint_files", []))
        valid = valid and all(
            os.path.relpath(checkpoint / p, run_dir).replace("\\", "/") in artifacts
            for p in ckpt_files
        )
        valid = valid and "head.pt" in ckpt_files and any(p.startswith("encoder/") for p in ckpt_files)
    valid = (
        valid
        and len(prior) == len(views)
        and set(zip(prior.get("split", []), prior.get("label_view", []), prior.get("map_method", []))) == set(views)
    )
    valid = valid and canonical_digest(prior.to_csv(index=False)) == completion.get("rows_digest")
    return bool(valid)


def run_vsfc_stage1(
    config_path: Union[str, Path] = "configs/vsfc_source_transfer.yaml",
    *,
    seed: int = 0,
    lr: Optional[float] = None,
    vsfc_source_dir: Union[str, Path] = "data/vsfc_source",
    clean_dir: Union[str, Path] = "data/clean",
    results_dir: Union[str, Path] = "results/vsfc_ext",
    ckpt_out_dir: Union[str, Path] = "checkpoints/vsfc_ext",
    pretrained_model_path: Optional[Union[str, Path]] = None,
    max_examples: Optional[int] = None,
    strict_precision_override: Optional[bool] = None,
    epochs_override: Optional[int] = None,
    local_files_only: bool = False,
    run_overrides: Optional[Mapping[str, Any]] = None,
    trainer: Any = None,
) -> Dict[str, Any]:
    """Train ViSoBERT on clean 100% UIT-VSFC (dev selection Macro-F1 3-class) and save checkpoint."""
    cfg = load_vsfc_ext_config(config_path)
    s1_cfg = cfg["stage1_vsfc"]
    seed_i = int(seed)
    lr_val = float(s1_cfg["lr"] if lr is None else lr)
    if not math.isfinite(lr_val) or lr_val <= 0:
        raise ValueError("lr must be finite and positive")

    settings = {**cfg["training"], **dict(run_overrides or {}), "lr": lr_val}
    if strict_precision_override is not None:
        settings["strict_precision"] = bool(strict_precision_override)
    if epochs_override is not None:
        settings["epochs"] = int(epochs_override)

    hooks = {"optimizer": None, "adapter": None, "saver": None, "trainer": hook_identity(trainer)}
    overrides = {
        "stage": "stage1_vsfc",
        "settings": settings,
        "max_examples": max_examples,
        "save_ckpt": True,
        "hooks": hooks,
    }
    run_id = build_vsfc_stage1_run_id(seed_i, lr_val, cfg, run_overrides=overrides)
    data = load_vsfc_stage1_splits(vsfc_source_dir, clean_dir, include_test=True, max_examples=max_examples)

    model_ref = str(pretrained_model_path or cfg["backbone"]["model_name"])
    source_prov = {
        "init_kind": "pretrained_backbone",
        "model_ref": model_ref,
        "local_files_sha256": file_hashes(model_ref) if Path(model_ref).is_dir() else {},
    }
    ckpt_name = f"ViSoBERT_VSFC3_s{seed_i}_lr{lr_val:g}"
    checkpoint = Path(ckpt_out_dir).resolve() / ckpt_name
    result_root = Path(results_dir).resolve()
    run_dir, work_dir = result_root / "runs" / run_id, result_root / "work" / run_id
    completion_path = run_dir / "completion.json"
    csv_path = result_root / "vsfc_stage1_runs.csv"
    existing = pd.read_csv(csv_path, keep_default_na=False) if csv_path.exists() else pd.DataFrame()
    prior = existing.loc[existing["run_id"].eq(run_id)] if not existing.empty else existing

    commit = _git_commit()
    payload = {
        "protocol_cfg": cfg,
        "run_overrides": dict(run_overrides or {}),
        "effective": overrides,
        "stage": "stage1_vsfc",
        "seed": seed_i,
        "lr": lr_val,
        "backbone": "ViSoBERT",
        "data_provenance": data["provenance"],
        "source_ckpt_provenance": source_prov,
        "git_commit": commit,
        "source_code_sha256": _source_code_sha256(),
        "checkpoint_dir": str(checkpoint),
    }
    fingerprint = canonical_digest(payload)

    views = [("dev", "V3-VSFC", "none"), ("test", "V3-VSFC", "none")]
    required = {"config.yaml", "metadata.json", "metrics.json", "predictions_dev.csv", "predictions_test.csv", "cost.json"}
    if _check_existing_completion(
        completion_path=completion_path,
        fingerprint=fingerprint,
        required=required,
        run_dir=run_dir,
        save_ckpt=True,
        checkpoint=checkpoint,
        prior=prior,
        views=views,
    ):
        return dict(run_id=run_id, run_dir=run_dir, ckpt_dir=checkpoint, manifest=completion_path, skipped=True, rows=prior.to_dict("records"))

    provenance_file = work_dir / "provenance.json"
    if provenance_file.exists() and json.loads(provenance_file.read_text(encoding="utf-8")).get("fingerprint") != fingerprint:
        raise ValueError("Resume provenance fingerprint mismatch")
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(provenance_file, {"fingerprint": fingerprint, **payload})
    atomic_json(completion_path, {"complete": False, "fingerprint": fingerprint})

    init_prov = {**source_prov, "head_seed": seed_i}
    if trainer is None:
        use_local = bool(local_files_only or Path(model_ref).is_dir())
        encoder = AutoModel.from_pretrained(model_ref, local_files_only=use_local)
        tokenizer = AutoTokenizer.from_pretrained(model_ref, local_files_only=use_local)
        set_seed(seed_i)
        model = Stage1Classifier(encoder, 3, dropout=cfg["training"]["dropout"])
        init_prov.update(count_model_parameters(model))
        # Use target_domain="neuesc" for 3-class Macro-F1 dev selection without mutating src/transfer/protocol.py.
        trainer = Phase2Trainer(model, tokenizer, "neuesc", 3, seed_i, settings)

    fit = trainer.fit(data["train_texts"], data["train_labels"], data["dev_texts"], data["dev_labels"], work_dir)
    metadata = {
        "run_id": run_id,
        "protocol_version": cfg["protocol_version"],
        "cfg_hash8": compute_vsfc_ext_cfg_hash8(cfg, run_overrides=overrides),
        "stage": "stage1_vsfc",
        "domain": "vsfc",
        "backbone": "ViSoBERT",
        "fraction": 100,
        "seed": seed_i,
        "lr": lr_val,
        "max_examples": max_examples,
        "data_provenance": data["provenance"],
        "source_ckpt_provenance": init_prov,
        "ckpt_dir": str(checkpoint),
        "git_commit": commit,
        "fingerprint": fingerprint,
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump({"protocol_cfg": cfg, "run": metadata, "settings": settings}, sort_keys=True),
        encoding="utf-8",
    )
    atomic_json(run_dir / "metadata.json", metadata)

    predictions, scores, rows = {}, {}, []
    for split in ("dev", "test"):
        probs = validate_probabilities(trainer.predict(data[f"{split}_texts"]), 3)
        frame = _prediction_frame(data[f"{split}_df"], "vsfc", 3, probs)
        pred_path = run_dir / f"predictions_{split}.csv"
        _atomic_csv(frame, pred_path)
        predictions[split] = pd.read_csv(pred_path)

    dev_score = compute_dev_selection_score(
        data["dev_labels"],
        predictions["dev"]["y_pred3_sum"].to_numpy(),
        "neuesc",
    )
    for split, view, mapping in views:
        metric_dict = score_view(predictions[split], "V3-NEU", "none")
        scores[split] = {f"{view}/{mapping}": metric_dict}
        rows.append(
            {
                "run_id": run_id,
                "backbone": "ViSoBERT",
                "domain": "vsfc",
                "stage": "stage1",
                "fraction": 100,
                "seed": seed_i,
                "lr": lr_val,
                "max_examples": max_examples,
                "protocol_version": cfg["protocol_version"],
                "data_hash": canonical_digest(data["provenance"]["source_files_sha256"]),
                "ids_sha256": data["provenance"]["ids_sha256"],
                "git_commit": commit,
                "split": split,
                "label_view": view,
                "map_method": mapping,
                "dev_selection_score": dev_score,
                **metric_dict,
            }
        )

    metrics = {k: fit.get(k) for k in ("history", "best_epoch", "best_step", "early_stopped", "actual_update_steps")}
    metrics.update(dev_selection_score=dev_score, dev_metrics=scores["dev"], test_metrics=scores["test"])
    atomic_json(run_dir / "metrics.json", metrics)

    cost = dict(fit.get("cost", getattr(trainer, "cost", {})))
    if hasattr(trainer, "model"):
        cost.update(count_model_parameters(trainer.model))
    for key in (
        "total_params",
        "trainable_params",
        "train_seconds",
        "gpu_hours",
        "peak_vram_mb",
        "gpu_name",
        "n_gpus",
        "trunc_rate",
        "actual_update_steps",
    ):
        cost.setdefault(key, fit.get(key))
    atomic_json(run_dir / "cost.json", cost)

    trainer.save(checkpoint)
    enc_weight = _find_encoder_weight_file(checkpoint / "encoder")
    head_path = checkpoint / "head.pt"
    if not head_path.is_file():
        raise ValueError(f"Missing head.pt in Stage-1 checkpoint: {checkpoint}")
    if not any((checkpoint / "encoder" / tok).is_file() for tok in TOKENIZER_MARKER_FILES):
        raise ValueError(f"Missing tokenizer files in Stage-1 checkpoint: {checkpoint / 'encoder'}")

    _update_stage1_hash_manifest(
        result_root / "vsfc_stage1_ckpt_hash.json",
        ckpt_name,
        {
            "run_id": run_id,
            "seed": seed_i,
            "lr": lr_val,
            "path": str(checkpoint),
            "encoder_sha256": sha256_file(enc_weight),
            "head_sha256": sha256_file(head_path),
            "fingerprint": fingerprint,
        },
    )

    if not existing.empty:
        existing = existing.loc[~existing["run_id"].eq(run_id)]
    combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    _atomic_csv(combined, csv_path)

    saved_rows = pd.read_csv(csv_path, keep_default_na=False)
    saved_rows = saved_rows.loc[saved_rows["run_id"].eq(run_id)]
    files = [run_dir / name for name in sorted(required)]
    files += [checkpoint / name for name in file_hashes(checkpoint)]
    artifacts = {os.path.relpath(p, run_dir).replace("\\", "/"): sha256_file(p) for p in files}
    atomic_json(
        completion_path,
        {
            "complete": True,
            "fingerprint": fingerprint,
            "artifacts": artifacts,
            "ckpt_path": os.path.relpath(checkpoint, run_dir).replace("\\", "/"),
            "checkpoint_files": sorted(file_hashes(checkpoint)),
            "rows_digest": canonical_digest(saved_rows.to_csv(index=False)),
        },
    )
    return dict(run_id=run_id, run_dir=run_dir, ckpt_dir=checkpoint, manifest=completion_path, skipped=False, rows=rows)


def verify_vsfc_stage1_checkpoint(
    stage1_ckpt_dir: Union[str, Path],
    expected_seed: int,
    *,
    hash_manifest_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Verify integrity, seed match, and SHA-256 of a UIT-VSFC Stage-1 source checkpoint."""
    ckpt = Path(stage1_ckpt_dir).resolve()
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Missing VSFC Stage-1 checkpoint directory: {ckpt}")
    seed_match = re.search(r"_s(\d+)(?:_|$)", ckpt.name)
    if seed_match and int(seed_match.group(1)) != int(expected_seed):
        raise ValueError(f"Stage-1 checkpoint seed mismatch: {ckpt.name} != seed {expected_seed}")

    enc_dir = ckpt / "encoder"
    if not (enc_dir / "config.json").is_file():
        raise ValueError(f"Missing encoder/config.json in {ckpt}")
    enc_weight = _find_encoder_weight_file(enc_dir)
    if not any((enc_dir / tok).is_file() for tok in TOKENIZER_MARKER_FILES):
        raise ValueError(f"Missing tokenizer files in {enc_dir}")
    head_path = ckpt / "head.pt"
    if not head_path.is_file():
        raise ValueError(f"Missing head.pt in {ckpt}")
    head_state = torch.load(head_path, map_location="cpu", weights_only=True)
    if int(head_state["weight"].shape[0]) != 3:
        raise ValueError(f"Expected 3-class VSFC head, got {head_state['weight'].shape}")

    enc_sha = sha256_file(enc_weight)
    head_sha = sha256_file(head_path)

    if hash_manifest_path is not None:
        mp = Path(hash_manifest_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Missing Stage-1 hash manifest: {mp}")
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        entry = manifest.get(ckpt.name)
        if entry is None:
            for val in manifest.values():
                if isinstance(val, dict) and int(val.get("seed", -1)) == int(expected_seed) and Path(str(val.get("path", ""))).name == ckpt.name:
                    entry = val
                    break
        if entry is None:
            raise ValueError(f"Checkpoint {ckpt.name} not registered in {mp}")
        if entry.get("encoder_sha256") != enc_sha or entry.get("head_sha256") != head_sha:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {ckpt.name} against {mp}")
        if int(entry.get("seed", -1)) != int(expected_seed):
            raise ValueError(f"Manifest seed mismatch for {ckpt.name}")

    return {
        "init_kind": "vsfc_source_checkpoint",
        "src_ckpt_path": str(ckpt),
        "src_domain": "vsfc",
        "src_seed": int(expected_seed),
        "encoder_sha256": enc_sha,
        "head_sha256": head_sha,
        "source_files_sha256": file_hashes(ckpt),
    }


def run_vsfc_stage2_seq(
    config_path: Union[str, Path] = "configs/vsfc_source_transfer.yaml",
    *,
    direction: str = "SC",
    seed: int = 0,
    lr: Optional[float] = None,
    stage1_ckpt_dir: Union[str, Path],
    stage1_hash_manifest: Optional[Union[str, Path]] = None,
    clean_dir: Union[str, Path] = "data/clean",
    subsets_dir: Union[str, Path] = "data/stratified_subsets",
    results_dir: Union[str, Path] = "results/vsfc_ext",
    ckpt_out_dir: Union[str, Path] = "checkpoints/vsfc_ext",
    selection_p1_path: Optional[Union[str, Path]] = None,
    max_examples: Optional[int] = None,
    no_save_ckpt: bool = True,
    strict_precision_override: Optional[bool] = None,
    epochs_override: Optional[int] = None,
    run_overrides: Optional[Mapping[str, Any]] = None,
    trainer: Any = None,
) -> Dict[str, Any]:
    """Run UIT-VSFC Stage-2 sequential transfer (`SC` -> NEU-ESC 10%, `SD` -> UIT-VSMEC 10%)."""
    cfg = load_vsfc_ext_config(config_path)
    if direction not in cfg["stage2_directions"]:
        raise ValueError(f"Unsupported VSFC Stage-2 direction: {direction!r}")
    dcfg = cfg["stage2_directions"][direction]
    seed_i = int(seed)
    fraction = int(dcfg["fraction"])
    lr_val = float(dcfg["lr"] if lr is None else lr)
    if not math.isfinite(lr_val) or lr_val <= 0:
        raise ValueError("lr must be finite and positive")

    old_dir = str(dcfg["compare_old_direction"])
    selection_payload = None
    if selection_p1_path is not None:
        selection_payload = json.loads(Path(selection_p1_path).read_text(encoding="utf-8"))
        sel_entry = selection_payload["selected"][f"ViSoBERT/{old_dir}/seq"]
        if float(sel_entry["lr"]) != float(lr_val):
            raise ValueError(
                f"LR {lr_val} does not match selection_p1_lr.json ViSoBERT/{old_dir}/seq lr={sel_entry['lr']}"
            )

    result_root = Path(results_dir).resolve()
    auto_manifest = result_root / "vsfc_stage1_ckpt_hash.json"
    manifest_to_use = stage1_hash_manifest if stage1_hash_manifest is not None else (auto_manifest if auto_manifest.is_file() else None)
    source_prov = verify_vsfc_stage1_checkpoint(stage1_ckpt_dir, seed_i, hash_manifest_path=manifest_to_use)

    settings = {**cfg["training"], **dict(run_overrides or {}), "lr": lr_val}
    if strict_precision_override is not None:
        settings["strict_precision"] = bool(strict_precision_override)
    if epochs_override is not None:
        settings["epochs"] = int(epochs_override)

    save_ckpt = not bool(no_save_ckpt)
    hooks = {"optimizer": None, "adapter": None, "saver": None, "trainer": hook_identity(trainer)}
    overrides = {
        "stage": "stage2_vsfc_seq",
        "direction": direction,
        "settings": settings,
        "max_examples": max_examples,
        "save_ckpt": save_ckpt,
        "hooks": hooks,
    }
    run_id = build_vsfc_stage2_run_id(direction, seed_i, lr_val, cfg, run_overrides=overrides)
    data = load_vsfc_stage2_target_data(
        direction,
        seed_i,
        cfg,
        clean_dir=clean_dir,
        subsets_dir=subsets_dir,
        include_test=True,
        max_examples=max_examples,
    )

    commit = _git_commit()
    payload = {
        "protocol_cfg": cfg,
        "run_overrides": dict(run_overrides or {}),
        "effective": overrides,
        "method": "seq-vsfc",
        "direction": direction,
        "fraction": fraction,
        "seed": seed_i,
        "backbone": "ViSoBERT",
        "lr": lr_val,
        "data_provenance": data["provenance"],
        "source_ckpt_provenance": source_prov,
        "selection_p1": selection_payload,
        "git_commit": commit,
        "source_code_sha256": _source_code_sha256(),
        "ckpt_out_dir": str(Path(ckpt_out_dir).resolve()),
    }
    fingerprint = canonical_digest(payload)

    run_dir, work_dir = result_root / "runs" / run_id, result_root / "work" / run_id
    checkpoint = Path(ckpt_out_dir).resolve() / run_id
    completion_path = run_dir / "completion.json"
    csv_path = result_root / "vsfc_ext_runs.csv"
    existing = pd.read_csv(csv_path, keep_default_na=False) if csv_path.exists() else pd.DataFrame()
    prior = existing.loc[existing["run_id"].eq(run_id)] if not existing.empty else existing

    views = required_views(old_dir, "main")
    required = {"config.yaml", "metadata.json", "metrics.json", "predictions_dev.csv", "predictions_test.csv", "cost.json"}
    if _check_existing_completion(
        completion_path=completion_path,
        fingerprint=fingerprint,
        required=required,
        run_dir=run_dir,
        save_ckpt=save_ckpt,
        checkpoint=checkpoint,
        prior=prior,
        views=views,
    ):
        return dict(run_id=run_id, run_dir=run_dir, manifest=completion_path, skipped=True, rows=prior.to_dict("records"))

    provenance_file = work_dir / "provenance.json"
    if provenance_file.exists() and json.loads(provenance_file.read_text(encoding="utf-8")).get("fingerprint") != fingerprint:
        raise ValueError("Resume provenance fingerprint mismatch")
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(provenance_file, {"fingerprint": fingerprint, **payload})
    atomic_json(completion_path, {"complete": False, "fingerprint": fingerprint})

    num_labels = int(dcfg["target_num_labels"])
    init_prov = {**source_prov, "head_seed": seed_i}
    if trainer is None:
        enc_path = Path(source_prov["src_ckpt_path"]) / "encoder"
        encoder = AutoModel.from_pretrained(str(enc_path), local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(str(enc_path), local_files_only=True)
        set_seed(seed_i)
        model = Stage1Classifier(encoder, num_labels, dropout=cfg["training"]["dropout"])
        init_prov.update(count_model_parameters(model))
        trainer = Phase2Trainer(model, tokenizer, data["target_domain"], num_labels, seed_i, settings)

    fit = trainer.fit(data["train_texts"], data["train_labels"], data["dev_texts"], data["dev_labels"], work_dir)
    metadata = {
        "run_id": run_id,
        "protocol_version": cfg["protocol_version"],
        "cfg_hash8": compute_vsfc_ext_cfg_hash8(cfg, run_overrides=overrides),
        "backbone": "ViSoBERT",
        "direction": direction,
        "compare_old_direction": old_dir,
        "method": "seq-vsfc",
        "fraction": fraction,
        "seed": seed_i,
        "lr": lr_val,
        "run_mode": "main",
        "max_examples": max_examples,
        "data_provenance": data["provenance"],
        "source_ckpt_provenance": init_prov,
        "git_commit": commit,
        "fingerprint": fingerprint,
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump({"protocol_cfg": cfg, "run": metadata, "settings": settings}, sort_keys=True),
        encoding="utf-8",
    )
    atomic_json(run_dir / "metadata.json", metadata)

    predictions, scores, rows = {}, {"dev": {}, "test": {}}, []
    for split in ("dev", "test"):
        probs = validate_probabilities(trainer.predict(data[f"{split}_texts"]), num_labels)
        frame = _prediction_frame(data[f"{split}_df"], data["target_domain"], num_labels, probs)
        pred_path = run_dir / f"predictions_{split}.csv"
        _atomic_csv(frame, pred_path)
        predictions[split] = pd.read_csv(pred_path)

    dev_score = compute_dev_selection_score(
        data["dev_labels"],
        predictions["dev"]["y_pred7" if num_labels == 7 else "y_pred3_sum"].to_numpy(),
        data["target_domain"],
    )
    for split, view, mapping in views:
        metric_dict = score_view(predictions[split], view, mapping)
        scores[split][f"{view}/{mapping}"] = metric_dict
        rows.append(
            {
                "run_id": run_id,
                "backbone": "ViSoBERT",
                "direction": direction,
                "method": "seq-vsfc",
                "fraction": fraction,
                "seed": seed_i,
                "lr": lr_val,
                "run_mode": "main",
                "max_examples": max_examples,
                "protocol_version": cfg["protocol_version"],
                "data_hash": canonical_digest(data["provenance"]["source_files_sha256"]),
                "ids_sha256": data["provenance"]["ids_sha256"],
                "git_commit": commit,
                "split": split,
                "label_view": view,
                "map_method": mapping,
                "dev_selection_score": dev_score,
                **metric_dict,
            }
        )

    metrics = {k: fit.get(k) for k in ("history", "best_epoch", "best_step", "early_stopped", "actual_update_steps")}
    metrics.update(dev_selection_score=dev_score, dev_metrics=scores["dev"], test_metrics=scores["test"])
    atomic_json(run_dir / "metrics.json", metrics)

    cost = dict(fit.get("cost", getattr(trainer, "cost", {})))
    if hasattr(trainer, "model"):
        cost.update(count_model_parameters(trainer.model))
    for key in (
        "total_params",
        "trainable_params",
        "train_seconds",
        "gpu_hours",
        "peak_vram_mb",
        "gpu_name",
        "n_gpus",
        "trunc_rate",
        "actual_update_steps",
    ):
        cost.setdefault(key, fit.get(key))
    atomic_json(run_dir / "cost.json", cost)

    if save_ckpt:
        trainer.save(checkpoint)
        if not (checkpoint / "head.pt").is_file() or not (checkpoint / "encoder").is_dir():
            raise ValueError("Missing encoder/head checkpoint")

    if not existing.empty:
        existing = existing.loc[~existing["run_id"].eq(run_id)]
    combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    _atomic_csv(combined, csv_path)

    saved_rows = pd.read_csv(csv_path, keep_default_na=False)
    saved_rows = saved_rows.loc[saved_rows["run_id"].eq(run_id)]
    files = [run_dir / name for name in sorted(required)]
    if save_ckpt:
        files += [checkpoint / name for name in file_hashes(checkpoint)]
    artifacts = {os.path.relpath(p, run_dir).replace("\\", "/"): sha256_file(p) for p in files}
    atomic_json(
        completion_path,
        {
            "complete": True,
            "fingerprint": fingerprint,
            "artifacts": artifacts,
            "ckpt_path": os.path.relpath(checkpoint, run_dir).replace("\\", "/") if save_ckpt else None,
            "checkpoint_files": sorted(file_hashes(checkpoint)) if save_ckpt else [],
            "rows_digest": canonical_digest(saved_rows.to_csv(index=False)),
        },
    )
    return dict(run_id=run_id, run_dir=run_dir, manifest=completion_path, skipped=False, rows=rows)
