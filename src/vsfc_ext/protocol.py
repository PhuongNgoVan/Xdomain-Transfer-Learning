"""Protocol contract and run-ID builders for the UIT-VSFC extension (`phase2-vsfc-ext-v1`)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, Mapping, Optional, Union

import yaml

from src.transfer.protocol import canonical_digest

VSFC_EXT_PROTOCOL_VERSION = "phase2-vsfc-ext-v1"
VSFC_EXT_PROTOCOL_TAG = "p2vsfc1"
EXPECTED_SEEDS = [0, 1, 2, 3, 4]
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9.\-]+$")


def load_vsfc_ext_config(path: Union[str, Path] = "configs/vsfc_source_transfer.yaml") -> Dict[str, Any]:
    """Load and validate the isolated UIT-VSFC extension configuration."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing VSFC extension config: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"VSFC extension config must be a YAML mapping: {cfg_path}")

    if cfg.get("protocol_version") != VSFC_EXT_PROTOCOL_VERSION or cfg.get("protocol_tag") != VSFC_EXT_PROTOCOL_TAG:
        raise ValueError(
            f"Unsupported VSFC extension protocol version/tag: "
            f"{cfg.get('protocol_version')!r} / {cfg.get('protocol_tag')!r}"
        )

    bb = cfg.get("backbone") or {}
    if bb.get("alias") != "ViSoBERT" or bb.get("text_col") != "text" or bb.get("emoji_mode") != "keep":
        raise ValueError("VSFC extension supports ViSoBERT with text_col='text' and emoji_mode='keep'")

    tr = cfg.get("training") or {}
    expected_tr = {
        "batch_size": 16,
        "gradient_accumulation_steps": 2,
        "effective_batch_size": 32,
        "epochs": 10,
        "evals_per_epoch": 1,
        "patience": 2,
        "warmup_ratio": 0.10,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "dropout": 0.1,
        "max_length": 256,
        "precision": "bf16",
        "strict_precision": True,
    }
    if tr != expected_tr:
        raise ValueError(f"Training settings must match phase2-v1; got {tr}")

    s1 = cfg.get("stage1_vsfc") or {}
    if (
        s1.get("domain") != "vsfc"
        or int(s1.get("num_labels", 0)) != 3
        or s1.get("seeds") != EXPECTED_SEEDS
        or float(s1.get("lr", 0.0)) != 2e-5
    ):
        raise ValueError(f"Invalid stage1_vsfc configuration: {s1}")

    dirs = cfg.get("stage2_directions") or {}
    if set(dirs.keys()) != {"SC", "SD"}:
        raise ValueError(f"stage2_directions must define exactly SC and SD, got {sorted(dirs.keys())}")
    expected_dirs = {
        "SC": ("neuesc", 3, 2e-5, "V3-NEU", "V3-NEU", "SA"),
        "SD": ("vsmec", 7, 3e-5, "V5-VSMEC", "V7-VSMEC", "SB"),
    }
    for name, (tgt, n_lbl, lr_val, dev_v, test_v, old_dir) in expected_dirs.items():
        dcfg = dirs[name]
        if (
            dcfg.get("source") != "vsfc"
            or dcfg.get("target") != tgt
            or int(dcfg.get("target_num_labels", 0)) != n_lbl
            or int(dcfg.get("fraction", 0)) != 10
            or dcfg.get("seeds") != EXPECTED_SEEDS
            or float(dcfg.get("lr", 0.0)) != lr_val
            or dcfg.get("dev_selection_view") != dev_v
            or dcfg.get("test_primary_view") != test_v
            or dcfg.get("compare_old_direction") != old_dir
        ):
            raise ValueError(f"Invalid stage2_directions[{name}] configuration: {dcfg}")

    stats = cfg.get("statistics") or {}
    if stats.get("exploratory_only") is not True or int(stats.get("boot", 0)) != 10000:
        raise ValueError(f"Statistics must enforce exploratory_only=True and boot=10000; got {stats}")

    return cfg


def compute_vsfc_ext_cfg_hash8(
    cfg: Mapping[str, Any],
    run_overrides: Optional[Mapping[str, Any]] = None,
) -> str:
    """Compute an 8-hex-char SHA-256 fingerprint for UIT-VSFC extension runs."""
    effective = {
        "protocol_version": cfg["protocol_version"],
        "training": cfg["training"],
        "stage1_vsfc": cfg["stage1_vsfc"],
        "stage2_directions": cfg["stage2_directions"],
        "overrides": dict(run_overrides or {}),
    }
    return canonical_digest(effective)[:8]


def _validate_token(label: str, token: str) -> None:
    if not token or "_" in token or not _SAFE_TOKEN_RE.fullmatch(token):
        raise ValueError(f"{label} must be alphanumeric/dash/dot without underscores, got {token!r}")


def build_vsfc_stage1_run_id(
    seed: int,
    lr: float,
    cfg: Mapping[str, Any],
    *,
    run_overrides: Optional[Mapping[str, Any]] = None,
) -> str:
    """Build collision-proof run ID for UIT-VSFC Stage-1 source training."""
    tag = str(cfg.get("protocol_tag", VSFC_EXT_PROTOCOL_TAG))
    h8 = compute_vsfc_ext_cfg_hash8(cfg, run_overrides=run_overrides)
    return f"ViSoBERT_VSFC3_f100_s{int(seed)}_lr{float(lr):g}_{tag}_h{h8}"


def build_vsfc_stage2_run_id(
    direction: str,
    seed: int,
    lr: float,
    cfg: Mapping[str, Any],
    *,
    run_overrides: Optional[Mapping[str, Any]] = None,
) -> str:
    """Build collision-proof run ID for UIT-VSFC -> NEU-ESC/UIT-VSMEC Stage-2 transfer."""
    _validate_token("direction", direction)
    tag = str(cfg.get("protocol_tag", VSFC_EXT_PROTOCOL_TAG))
    h8 = compute_vsfc_ext_cfg_hash8(cfg, run_overrides=run_overrides)
    return f"ViSoBERT_{direction}_seq-vsfc_f10_s{int(seed)}_lr{float(lr):g}_{tag}_h{h8}"
