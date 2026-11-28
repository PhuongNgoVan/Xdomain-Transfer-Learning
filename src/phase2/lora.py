"""Pure-PyTorch Low-Rank Adaptation (LoRA) for `Stage1Classifier` (`phase2-v1`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer

from src.plm.model_ckpt import Stage1Classifier

_LORA_METHOD_RE = re.compile(r"^seq-lora-r([0-9]+)$")


def parse_lora_method(
    method: str,
    protocol_cfg: Optional[Mapping[str, Any]] = None,
) -> Optional[int]:
    """Parse `seq-lora-r{rank}` into a validated integer rank, or return None."""
    match = _LORA_METHOD_RE.fullmatch(str(method))
    if match is None:
        return None
    rank = int(match.group(1))
    if rank <= 0:
        raise ValueError(f"LoRA rank must be positive, got {rank!r}")
    if protocol_cfg is not None:
        allowed = [int(x) for x in protocol_cfg["sweeps"]["lora"]["rank_grid"]]
        if rank not in allowed:
            raise ValueError(f"LoRA rank {rank!r} is not in locked rank_grid {allowed}")
    return rank


def lora_run_overrides(r: int, lora_cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Return explicit LoRA settings recorded into `run_id` and `provenance.json`."""
    rank = int(r)
    cfg = dict(lora_cfg or {})
    mult = float(cfg.get("alpha_multiplier", 2))
    raw_alpha = mult * rank
    alpha: Union[int, float] = int(raw_alpha) if float(raw_alpha).is_integer() else float(raw_alpha)
    return {
        "lora_r": rank,
        "lora_alpha": alpha,
        "lora_dropout": float(cfg.get("dropout", 0.1)),
        "lora_targets": [str(x) for x in cfg.get("target_modules", ["query", "value"])],
    }


class LoRALinear(nn.Module):
    """Wrap a frozen `nn.Linear` with low-rank trainable `B @ A` (`W0 + (alpha/r) * B(A(dropout(x)))`)."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int,
        lora_alpha: float,
        lora_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base_linear).__name__}")
        rank = int(r)
        alpha = float(lora_alpha)
        drop = float(lora_dropout)
        if rank <= 0 or not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"Invalid LoRA rank/alpha: r={rank}, alpha={alpha}")

        self.base_linear = base_linear
        self.base_linear.weight.requires_grad_(False)
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad_(False)

        self.r = rank
        self.lora_alpha = alpha
        self.scaling = alpha / float(rank)
        self.lora_dropout = nn.Dropout(p=drop)

        device = self.base_linear.weight.device
        dtype = self.base_linear.weight.dtype
        self.lora_A = nn.Linear(base_linear.in_features, rank, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(rank, base_linear.out_features, bias=False, device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base_linear(x)
        delta = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return base_out + delta


class LoRAModelAdapter:
    """Explicit top-level callable adapter compatible with `hook_identity`."""

    def __init__(
        self,
        r: int,
        lora_alpha: Optional[float] = None,
        lora_dropout: float = 0.1,
        target_modules: Sequence[str] = ("query", "value"),
    ) -> None:
        rank = int(r)
        alpha = float(2 * rank if lora_alpha is None else lora_alpha)
        if rank <= 0 or not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"Invalid LoRA parameters: r={rank}, alpha={alpha}")
        targets = tuple(str(x) for x in target_modules)
        if not targets:
            raise ValueError("LoRA requires nonempty target_modules")
        self.r = rank
        self.lora_alpha = alpha
        self.lora_dropout = float(lora_dropout)
        self.target_modules = targets

    def __call__(self, model: nn.Module, protocol_cfg: Optional[Mapping[str, Any]] = None) -> nn.Module:
        if not hasattr(model, "encoder") or not hasattr(model, "head"):
            raise ValueError("LoRAModelAdapter expects a Stage1Classifier with encoder and head")

        for param in model.encoder.parameters():
            param.requires_grad_(False)

        target_set = set(self.target_modules)
        named = list(model.encoder.named_modules())
        replaced: List[str] = []
        for full_name, child in named:
            if not isinstance(child, nn.Linear):
                continue
            leaf = full_name.split(".")[-1]
            if leaf not in target_set or ".base_linear" in full_name or ".lora_" in full_name:
                continue
            if "." in full_name:
                parent_name, attr = full_name.rsplit(".", 1)
                parent = model.encoder.get_submodule(parent_name)
            else:
                parent, attr = model.encoder, full_name
            setattr(
                parent,
                attr,
                LoRALinear(child, r=self.r, lora_alpha=self.lora_alpha, lora_dropout=self.lora_dropout),
            )
            replaced.append(full_name)

        num_layers = int(getattr(getattr(model.encoder, "config", None), "num_hidden_layers", 0))
        expected_count = len(self.target_modules) * num_layers
        if not replaced or (num_layers > 0 and len(replaced) != expected_count):
            raise ValueError(
                f"Expected {expected_count} replaced LoRA modules for targets={self.target_modules}, got {len(replaced)}"
            )

        for param in model.head.parameters():
            param.requires_grad_(True)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if not (0 < trainable_params < total_params):
            raise ValueError(f"Invalid LoRA trainable parameter count: {trainable_params}/{total_params}")

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            allowed = name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight") or name.startswith("head.")
            if not allowed:
                raise ValueError(f"Unexpected trainable parameter outside LoRA adapters/head: {name}")

        model._lora_meta = {
            "r": int(self.r),
            "lora_alpha": float(self.lora_alpha),
            "lora_dropout": float(self.lora_dropout),
            "target_modules": list(self.target_modules),
            "replaced_modules": replaced,
            "num_labels": int(model.num_labels),
            "hidden_size": int(model.hidden_size),
        }
        return model


def save_lora_checkpoint(model: nn.Module, tokenizer: Any, path: Union[str, Path]) -> Dict[str, Path]:
    """Save lightweight LoRA adapter weights (`lora_adapter.pt`), `adapter_config.json` and `head.pt`."""
    meta = getattr(model, "_lora_meta", None)
    if not isinstance(meta, dict):
        raise ValueError("Model does not carry _lora_meta from LoRAModelAdapter")

    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    cfg_path = root / "adapter_config.json"
    adapter_path = root / "lora_adapter.pt"
    head_path = root / "head.pt"

    cfg_path.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    adapter_state = {
        name: param.detach().cpu().clone()
        for name, param in model.encoder.named_parameters()
        if name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight")
    }
    if not adapter_state:
        raise ValueError("No LoRA adapter tensors found when saving LoRA checkpoint")
    torch.save(adapter_state, adapter_path)

    head_state = {
        "weight": model.head.weight.detach().cpu().clone(),
        "bias": model.head.bias.detach().cpu().clone(),
    }
    torch.save(head_state, head_path)
    return {"adapter_config": cfg_path, "adapter_weights": adapter_path, "head_path": head_path}


def load_lora_checkpoint(
    source_encoder_dir: Union[str, Path],
    adapter_ckpt_dir: Union[str, Path],
    dropout: float = 0.1,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[Stage1Classifier, Any]:
    """Reload source encoder + saved LoRA adapter weights and classifier head into eval mode."""
    src_dir = Path(source_encoder_dir)
    ckpt_dir = Path(adapter_ckpt_dir)
    cfg_path = ckpt_dir / "adapter_config.json"
    adapter_path = ckpt_dir / "lora_adapter.pt"
    head_path = ckpt_dir / "head.pt"
    for req in (src_dir, cfg_path, adapter_path, head_path):
        if not req.exists():
            raise FileNotFoundError(f"Missing LoRA checkpoint asset: {req}")

    acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True)
    encoder = AutoModel.from_pretrained(str(src_dir), local_files_only=True)
    model = Stage1Classifier(encoder=encoder, num_labels=int(acfg["num_labels"]), dropout=dropout)

    adapter = LoRAModelAdapter(
        r=int(acfg["r"]),
        lora_alpha=float(acfg["lora_alpha"]),
        lora_dropout=float(acfg["lora_dropout"]),
        target_modules=tuple(acfg["target_modules"]),
    )
    model = adapter(model)

    adapter_state = torch.load(adapter_path, map_location="cpu", weights_only=True)
    model_enc_params = dict(model.encoder.named_parameters())
    expected_keys = {
        name for name in model_enc_params if name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight")
    }
    if set(adapter_state.keys()) != expected_keys:
        raise ValueError(f"LoRA state keys mismatch: expected {sorted(expected_keys)}, got {sorted(adapter_state)}")
    with torch.no_grad():
        for name, tensor in adapter_state.items():
            model_enc_params[name].copy_(tensor)
        head_state = torch.load(head_path, map_location="cpu", weights_only=True)
        model.head.weight.copy_(head_state["weight"])
        model.head.bias.copy_(head_state["bias"])

    if device is not None:
        model.to(device)
    model.eval()
    return model, tokenizer
