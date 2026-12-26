"""Layer-wise Learning Rate Decay (LLRD) optimizer builder for Task 10 (`phase2-v1`)."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
from torch import nn

_LLRD_METHOD_RE = re.compile(r"^seq-llrd-d(0\.[0-9]+)$")
_ENCODER_LAYER_RE = re.compile(r"^encoder\.encoder\.layer\.(\d+)\.")


def parse_llrd_method(
    method: str,
    protocol_cfg: Optional[Mapping[str, Any]] = None,
) -> Optional[float]:
    """Parse `seq-llrd-d{decay}` into a validated float decay, or return None."""
    match = _LLRD_METHOD_RE.fullmatch(str(method))
    if match is None:
        return None
    decay = float(match.group(1))
    if not math.isfinite(decay) or not (0.0 < decay < 1.0):
        raise ValueError(f"LLRD decay must lie strictly in (0, 1), got {decay!r}")
    if protocol_cfg is not None:
        allowed = [float(x) for x in protocol_cfg["sweeps"]["llrd"]["decay_grid"]]
        if not any(math.isclose(decay, target, rel_tol=0.0, abs_tol=1e-12) for target in allowed):
            raise ValueError(f"LLRD decay {decay!r} is not in locked decay_grid {allowed}")
    return decay


def is_no_decay_param(name: str) -> bool:
    """Match weight-decay exclusion rule in `src/transfer/trainer.py`."""
    lower = name.lower()
    return name.endswith("bias") or "layernorm" in lower or "layer_norm" in lower


def llrd_run_overrides(decay: float) -> Dict[str, Any]:
    """Return explicit LLRD settings recorded into `run_id` and `provenance.json`."""
    return {"llrd_decay": float(decay)}


def _classify_parameter(name: str, num_layers: int) -> Tuple[str, int, int]:
    """Map parameter name to `(group_name, sort_rank, decay_exponent)` dynamically."""
    if name.startswith("head."):
        return "head", 0, 0
    if name.startswith("encoder.pooler."):
        return "pooler", 1, 0
    layer_match = _ENCODER_LAYER_RE.match(name)
    if layer_match is not None:
        layer_idx = int(layer_match.group(1))
        if 0 <= layer_idx < num_layers:
            exponent = num_layers - layer_idx
            return f"layer_{layer_idx}", 1 + exponent, exponent
        raise ValueError(f"Layer index {layer_idx} out of range for num_hidden_layers={num_layers}: {name}")
    if name.startswith("encoder.embeddings."):
        exponent = num_layers + 1
        return "embeddings", 2 + num_layers, exponent
    raise ValueError(f"Unassigned trainable parameter in LLRD: {name}")


def _collect_llrd_buckets(
    model: nn.Module,
    peak_lr: float,
    decay: float,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    peak = float(peak_lr)
    xi = float(decay)
    wd = float(weight_decay)
    if not math.isfinite(peak) or peak <= 0.0:
        raise ValueError(f"peak_lr must be finite and positive, got {peak_lr!r}")
    if not math.isfinite(xi) or not (0.0 < xi < 1.0):
        raise ValueError(f"LLRD decay must lie in (0, 1), got {decay!r}")

    encoder = getattr(model, "encoder", None)
    config = getattr(encoder, "config", None)
    num_layers = getattr(config, "num_hidden_layers", None)
    if num_layers is None or int(num_layers) <= 0:
        raise ValueError("Model must expose encoder.config.num_hidden_layers > 0 for LLRD")
    num_layers = int(num_layers)

    buckets: Dict[Tuple[int, str, bool], Dict[str, Any]] = {}
    seen_ids: set[int] = set()
    trainable_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("LLRD requires at least one trainable parameter")

    for name, param in trainable_params:
        pid = id(param)
        if pid in seen_ids:
            raise ValueError(f"Duplicate trainable parameter encountered in LLRD: {name}")
        seen_ids.add(pid)
        group_name, sort_rank, exponent = _classify_parameter(name, num_layers)
        no_decay = is_no_decay_param(name)
        key = (sort_rank, group_name, no_decay)
        if key not in buckets:
            buckets[key] = {
                "group_name": group_name,
                "depth": exponent,
                "lr": peak * (xi ** exponent),
                "weight_decay": 0.0 if no_decay else wd,
                "params": [],
                "param_names": [],
            }
        buckets[key]["params"].append(param)
        buckets[key]["param_names"].append(name)

    ordered = [buckets[k] for k in sorted(buckets)]
    total_grouped = sum(len(b["params"]) for b in ordered)
    if total_grouped != len(trainable_params) or len(seen_ids) != len(trainable_params):
        raise ValueError(
            f"LLRD parameter coverage mismatch: grouped={total_grouped}, seen={len(seen_ids)}, trainable={len(trainable_params)}"
        )
    return ordered


def summarize_llrd_groups(
    model: nn.Module,
    peak_lr: float,
    decay: float,
    weight_decay: float = 0.01,
) -> List[Dict[str, Any]]:
    """Return per-group LLRD LR and parameter counts for preflight logging and tests."""
    buckets = _collect_llrd_buckets(model, peak_lr, decay, weight_decay)
    return [
        {
            "group_name": b["group_name"],
            "depth": int(b["depth"]),
            "lr": float(b["lr"]),
            "weight_decay": float(b["weight_decay"]),
            "n_tensors": len(b["params"]),
            "n_params": sum(p.numel() for p in b["params"]),
            "param_names": list(b["param_names"]),
        }
        for b in buckets
    ]


class LLRDOptimizerBuilder:
    """Explicit top-level callable optimizer builder compatible with `hook_identity`."""

    def __init__(self, decay: float) -> None:
        decay_val = float(decay)
        if not math.isfinite(decay_val) or not (0.0 < decay_val < 1.0):
            raise ValueError(f"LLRD decay must lie in (0, 1), got {decay!r}")
        self.decay = decay_val

    def __call__(self, model: nn.Module, settings: Mapping[str, Any]) -> torch.optim.Optimizer:
        peak_lr = float(settings["lr"])
        wd = float(settings["weight_decay"])
        buckets = _collect_llrd_buckets(model, peak_lr, self.decay, wd)
        param_groups = [
            {
                "params": b["params"],
                "lr": float(b["lr"]),
                "weight_decay": float(b["weight_decay"]),
                "group_name": f"{b['group_name']}_{'no_decay' if b['weight_decay'] == 0.0 else 'decay'}",
            }
            for b in buckets
            if b["params"]
        ]
        return torch.optim.AdamW(param_groups, lr=peak_lr)
