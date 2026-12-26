"""Data preparation and verified loaders for the isolated UIT-VSFC source corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import pandas as pd

from src.common.constants import ID_TO_LABEL3
from src.common.hashing import hash_text, sha256_file
from src.common.textnorm import normalize_text
from src.data.check_overlap import load_raw_dataset_splits
from src.data.preprocess import preprocess_text
from src.transfer.data_audit import check_underscore_leakage
from src.transfer.protocol import canonical_digest
from src.transfer.subsets import load_phase2_target_splits

VSFC_CLEAN_COLUMNS = ["id", "text", "label", "subset"]


def _clean_vsfc_split(df_split: pd.DataFrame) -> Dict[str, Any]:
    raw_count = int(len(df_split))
    grp = df_split.groupby("text_hash")["label"].nunique()
    conflict_hashes = set(grp[grp > 1].index)
    conflict_rows = int(df_split["text_hash"].isin(conflict_hashes).sum())
    no_conflict = df_split.loc[~df_split["text_hash"].isin(conflict_hashes)].copy()
    same_label_dups = int(no_conflict.duplicated(subset=["text_hash"], keep="first").sum())
    dedup = no_conflict.drop_duplicates(subset=["text_hash"], keep="first").copy().reset_index(drop=True)
    return {
        "frame": dedup,
        "raw_rows": raw_count,
        "conflict_groups": len(conflict_hashes),
        "conflict_rows_removed": conflict_rows,
        "same_label_extra_rows_removed": same_label_dups,
        "clean_rows": int(len(dedup)),
        "label_counts": {str(k): int(v) for k, v in dedup["label"].value_counts().sort_index().items()},
    }


def _write_csv_lf(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        df.loc[:, VSFC_CLEAN_COLUMNS].to_csv(handle, index=False, lineterminator="\n")
    tmp.replace(path)


def prepare_vsfc_source_data(
    raw_dir: Union[str, Path] = "data/raw",
    clean_dir: Union[str, Path] = "data/clean",
    out_dir: Union[str, Path] = "data/vsfc_source",
    *,
    check_cross_domain: bool = True,
) -> Dict[str, Any]:
    """Clean raw UIT-VSFC train/dev splits into isolated `data/vsfc_source/` without touching `data/clean/`."""
    raw_df = load_raw_dataset_splits(raw_dir, "vsfc")
    clean_root = Path(clean_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    test_clean_path = clean_root / "vsfc_test_clean.csv"
    if not test_clean_path.is_file():
        raise FileNotFoundError(f"Missing frozen clean UIT-VSFC test split: {test_clean_path}")
    test_clean = pd.read_csv(test_clean_path, keep_default_na=False)
    test_hashes = {hash_text(normalize_text(str(t)), normalize=False) for t in test_clean["text"].astype(str)}

    split_reports: Dict[str, Any] = {}
    cleaned_frames: Dict[str, pd.DataFrame] = {}
    underscore_ok = True

    for split_name in ("train", "dev"):
        sub = raw_df.loc[raw_df["subset"].eq(split_name)].copy()
        if sub.empty:
            raise ValueError(f"Empty raw UIT-VSFC split: {split_name}")
        res = _clean_vsfc_split(sub)
        frame = res["frame"]
        raw_texts = frame["text"].astype(str).tolist()
        proc_texts = [preprocess_text(t, emoji_mode="keep") for t in raw_texts]
        if any(not t.strip() for t in proc_texts):
            raise ValueError(f"Empty normalized text in UIT-VSFC {split_name}")
        leak = check_underscore_leakage(raw_texts, proc_texts)
        if leak["status"] != "PASS":
            underscore_ok = False
            raise ValueError(f"Underscore leakage check failed on UIT-VSFC {split_name}: {leak}")

        cleaned_frames[split_name] = frame
        split_reports[split_name] = {
            "raw_rows": res["raw_rows"],
            "clean_rows": res["clean_rows"],
            "conflict_groups": res["conflict_groups"],
            "conflict_rows_removed": res["conflict_rows_removed"],
            "same_label_extra_rows_removed": res["same_label_extra_rows_removed"],
            "label_counts": res["label_counts"],
            "underscore_leakage": leak["status"],
        }

    train_hashes = set(cleaned_frames["train"]["text_hash"])
    dev_hashes = set(cleaned_frames["dev"]["text_hash"])
    internal_overlaps = {
        "train_dev": len(train_hashes & dev_hashes),
        "train_test": len(train_hashes & test_hashes),
        "dev_test": len(dev_hashes & test_hashes),
    }
    if any(v != 0 for v in internal_overlaps.values()):
        raise ValueError(f"Internal split leakage detected in UIT-VSFC: {internal_overlaps}")

    cross_overlaps: Dict[str, int] = {}
    if check_cross_domain:
        neu_df = pd.read_csv(clean_root / "neuesc_100.csv", keep_default_na=False)
        neu_test = neu_df.loc[neu_df["subset"].eq("test")]
        vsm_test = pd.read_csv(clean_root / "vsmec_test.csv", keep_default_na=False)
        neu_test_hashes = {hash_text(normalize_text(str(t)), normalize=False) for t in neu_test["text"].astype(str)}
        vsm_test_hashes = {hash_text(normalize_text(str(t)), normalize=False) for t in vsm_test["text"].astype(str)}
        src_hashes = train_hashes | dev_hashes
        cross_overlaps = {
            "vsfc_train_dev_vs_neuesc_test": len(src_hashes & neu_test_hashes),
            "vsfc_train_dev_vs_vsmec_test": len(src_hashes & vsm_test_hashes),
        }
        if any(v != 0 for v in cross_overlaps.values()):
            raise ValueError(f"Cross-domain test leakage detected: {cross_overlaps}")

    train_out = out_root / "vsfc_train_clean.csv"
    dev_out = out_root / "vsfc_dev_clean.csv"
    _write_csv_lf(cleaned_frames["train"], train_out)
    _write_csv_lf(cleaned_frames["dev"], dev_out)

    manifest = {
        "schema_version": "phase2-vsfc-source-v1",
        "files": {
            "vsfc_train_clean.csv": sha256_file(train_out),
            "vsfc_dev_clean.csv": sha256_file(dev_out),
        },
        "test_clean_reference": {
            "path": "data/clean/vsfc_test_clean.csv",
            "sha256": sha256_file(test_clean_path),
            "rows": int(len(test_clean)),
            "label_counts": {str(k): int(v) for k, v in test_clean["label"].astype(int).value_counts().sort_index().items()},
        },
        "label_mapping": dict(ID_TO_LABEL3),
        "splits": split_reports,
        "internal_overlaps": internal_overlaps,
        "cross_domain_overlaps": cross_overlaps,
        "cross_domain_overlap_count": sum(cross_overlaps.values()),
        "underscore_leakage_status": "PASS" if underscore_ok else "FAIL",
    }
    manifest_path = out_root / "MANIFEST.json"
    manifest_tmp = manifest_path.with_suffix(".json.tmp")
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_tmp.replace(manifest_path)
    return manifest


def _prepare_texts(frame: pd.DataFrame, split_name: str) -> tuple[list[str], list[int], str]:
    raw = frame["text"].astype(str).tolist()
    texts = [preprocess_text(t, emoji_mode="keep") for t in raw]
    if not texts or any(not t.strip() for t in texts):
        raise ValueError(f"Empty {split_name} input text")
    if check_underscore_leakage(raw, texts)["status"] != "PASS":
        raise ValueError(f"Underscore leakage check failed on {split_name}")
    labels = frame["label"].astype(int).tolist()
    return texts, labels, canonical_digest(texts)


def load_vsfc_stage1_splits(
    vsfc_source_dir: Union[str, Path] = "data/vsfc_source",
    clean_dir: Union[str, Path] = "data/clean",
    *,
    include_test: bool = True,
    max_examples: Optional[int] = None,
) -> Dict[str, Any]:
    """Load verified UIT-VSFC clean splits from `data/vsfc_source/` and frozen `vsfc_test_clean.csv`."""
    src_root = Path(vsfc_source_dir)
    manifest_path = src_root / "MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing VSFC source manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    train_path = src_root / "vsfc_train_clean.csv"
    dev_path = src_root / "vsfc_dev_clean.csv"
    for fname, fpath in (("vsfc_train_clean.csv", train_path), ("vsfc_dev_clean.csv", dev_path)):
        expected = manifest.get("files", {}).get(fname)
        if not fpath.is_file() or sha256_file(fpath) != expected:
            raise ValueError(f"SHA-256 mismatch for {fpath}")

    train_df = pd.read_csv(train_path, keep_default_na=False)
    dev_df = pd.read_csv(dev_path, keep_default_na=False)
    test_path = Path(clean_dir) / "vsfc_test_clean.csv"
    test_df = pd.read_csv(test_path, keep_default_na=False) if include_test else None
    if test_df is not None and not test_df.loc[test_df["subset"].eq("test")].empty:
        test_df = test_df.loc[test_df["subset"].eq("test")].copy().reset_index(drop=True)

    source_hashes = {
        "vsfc_train_clean.csv": sha256_file(train_path),
        "vsfc_dev_clean.csv": sha256_file(dev_path),
        "vsfc_test_clean.csv": sha256_file(test_path) if test_df is not None else "",
    }
    ids_sha256 = canonical_digest([int(x) for x in train_df["id"].tolist()])

    result: Dict[str, Any] = {"target_domain": "vsfc"}
    text_hashes: Dict[str, str] = {}
    for split, df in (("train", train_df), ("dev", dev_df), ("test", test_df)):
        if df is None:
            result.update({f"{split}_df": None, f"{split}_texts": None, f"{split}_labels": None})
            continue
        if max_examples is not None:
            if int(max_examples) <= 0:
                raise ValueError("max_examples must be positive")
            df = df.iloc[: int(max_examples)].copy()
        df = df.reset_index(drop=True)
        texts, labels, digest = _prepare_texts(df, split)
        text_hashes[split] = digest
        result.update({f"{split}_df": df, f"{split}_texts": texts, f"{split}_labels": labels})

    result["provenance"] = {
        "domain": "vsfc",
        "fraction": 100,
        "ids_sha256": ids_sha256,
        "source_files_sha256": source_hashes,
        "input_texts_sha256": text_hashes,
        "max_examples": max_examples,
        "test_integrity_checked": bool(include_test),
    }
    return result


def load_vsfc_stage2_target_data(
    direction: str,
    seed: int,
    cfg: Mapping[str, Any],
    *,
    clean_dir: Union[str, Path] = "data/clean",
    subsets_dir: Union[str, Path] = "data/stratified_subsets",
    include_test: bool = True,
    max_examples: Optional[int] = None,
) -> Dict[str, Any]:
    """Load exact frozen 10% target splits (`SC` -> `neuesc`, `SD` -> `vsmec`) via `src.transfer.subsets`."""
    dcfg = cfg["stage2_directions"][direction]
    target = str(dcfg["target"])
    fraction = int(dcfg["fraction"])
    train_df, dev_df, test_df, meta = load_phase2_target_splits(
        target,
        fraction,
        int(seed),
        clean_dir=clean_dir,
        subsets_dir=subsets_dir,
        include_test=include_test,
    )
    result: Dict[str, Any] = {"target_domain": target, "subset_meta": meta}
    text_hashes: Dict[str, str] = {}
    for split, df in (("train", train_df), ("dev", dev_df), ("test", test_df)):
        if df is None:
            result.update({f"{split}_df": None, f"{split}_texts": None, f"{split}_labels": None})
            continue
        if max_examples is not None:
            if int(max_examples) <= 0:
                raise ValueError("max_examples must be positive")
            df = df.iloc[: int(max_examples)].copy()
        df = df.reset_index(drop=True)
        texts, labels, digest = _prepare_texts(df, split)
        text_hashes[split] = digest
        result.update({f"{split}_df": df, f"{split}_texts": texts, f"{split}_labels": labels})

    result["provenance"] = {
        **meta,
        "input_texts_sha256": text_hashes,
        "max_examples": max_examples,
        "test_integrity_checked": bool(include_test),
    }
    return result
