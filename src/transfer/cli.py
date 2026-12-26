"""Run a Phase 2 experiment (no training on import or --help)."""
import argparse
from pathlib import Path

import yaml

from src.transfer.llrd import LLRDOptimizerBuilder, llrd_run_overrides, parse_llrd_method
from src.transfer.lora import LoRAModelAdapter, lora_run_overrides, parse_lora_method, save_lora_checkpoint
from src.transfer.protocol import load_phase2_config
from src.transfer.run import run_phase2_experiment
from src.transfer.select_llrd_lora import validate_p2_selection_lock


def resolve_method_extension_options(method: str, cfg: dict) -> dict:
    """Resolve Task 10 LLRD/LoRA hooks and `run_overrides` from CLI `--method`."""
    decay = parse_llrd_method(method, cfg)
    if decay is not None:
        return {
            "optimizer_builder": LLRDOptimizerBuilder(decay),
            "run_overrides": llrd_run_overrides(decay),
        }
    rank = parse_lora_method(method, cfg)
    if rank is not None:
        lora_cfg = cfg["sweeps"]["lora"]
        alpha = float(lora_cfg["alpha_multiplier"]) * rank
        return {
            "model_adapter_fn": LoRAModelAdapter(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=float(lora_cfg["dropout"]),
                target_modules=tuple(lora_cfg["target_modules"]),
            ),
            "checkpoint_saver": save_lora_checkpoint,
            "run_overrides": lora_run_overrides(rank, lora_cfg),
        }
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/transfer.yaml")
    parser.add_argument("--backbone", choices=["ViSoBERT", "XLMR"])
    parser.add_argument("--direction", choices=["SA", "SB"])
    parser.add_argument("--method")
    parser.add_argument("--fraction", type=int, choices=[5, 10, 25, 50, 100])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--run-mode", choices=["sweep", "smoke", "main"])
    for name in ("clean-dir", "subsets-dir", "results-dir", "ckpt-out-dir", "pretrained-model-path",
                 "source-ckpt-root", "c0-stage1-run-dir", "selection-path", "p2-selection-path"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--no-save-ckpt", action="store_true", default=None)
    parser.add_argument("--allow-non-strict-precision", action="store_true")
    parser.add_argument("--epochs-override", type=int)
    args = vars(parser.parse_args())
    nonstrict = args.pop("allow_non_strict_precision")
    p2_selection_path = args.pop("p2_selection_path")
    config_path = args.pop("config")
    document = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    # Smoke examples reference the locked protocol instead of duplicating it.
    if "protocol_config" in document:
        config_path = str((Path(config_path).resolve().parent / document["protocol_config"]).resolve())
        defaults = document["run"]
    else:
        defaults = {}
    options = {**defaults, **{k: v for k, v in args.items() if v is not None}}
    if nonstrict:
        options["strict_precision_override"] = False
    if options.get("selection_path") is not None and p2_selection_path is not None:
        raise ValueError("Specify at most one of --selection-path and --p2-selection-path")

    cfg = load_phase2_config(config_path)
    method_name = str(options.get("method", "dft"))
    options.update(resolve_method_extension_options(method_name, cfg))
    if p2_selection_path is not None:
        validate_p2_selection_lock(
            p2_selection_path,
            cfg=cfg,
            backbone=str(options.get("backbone", "ViSoBERT")),
            direction=str(options.get("direction", "SA")),
            method=method_name,
            lr=float(options["lr"]),
            epochs_override=options.get("epochs_override"),
            clean_dir=options.get("clean_dir", cfg["data"]["clean_dir"]),
            subsets_dir=options.get("subsets_dir", cfg["data"]["subsets_dir"]),
            fraction=int(options.get("fraction", 10)),
            seed=int(options.get("seed", 0)),
        )
    result = run_phase2_experiment(config_path, **options)
    print(f"{result['run_id']}: {'SKIP' if result['skipped'] else 'complete'}")


if __name__ == "__main__":
    main()
