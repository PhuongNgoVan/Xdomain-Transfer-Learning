"""Command-line entrypoint for the isolated UIT-VSFC source-sensitivity extension."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from src.vsfc_ext.analysis import analyze_vsfc_extension
from src.vsfc_ext.data import prepare_vsfc_source_data
from src.vsfc_ext.run import run_vsfc_stage1, run_vsfc_stage2_seq


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="UIT-VSFC source-sensitivity extension CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-data", help="Clean raw UIT-VSFC train/dev into data/vsfc_source/")
    p_prep.add_argument("--config", default="configs/vsfc_source_transfer.yaml")
    p_prep.add_argument("--raw-dir", default="data/raw")
    p_prep.add_argument("--clean-dir", default="data/clean")
    p_prep.add_argument("--out-dir", default="data/vsfc_source")

    p_s1 = sub.add_parser("train-stage1", help="Train ViSoBERT Stage-1 checkpoint on 100% UIT-VSFC")
    p_s1.add_argument("--config", default="configs/vsfc_source_transfer.yaml")
    p_s1.add_argument("--seed", type=int, required=True)
    p_s1.add_argument("--lr", type=float, default=None)
    p_s1.add_argument("--vsfc-source-dir", default="data/vsfc_source")
    p_s1.add_argument("--clean-dir", default="data/clean")
    p_s1.add_argument("--results-dir", default="results/vsfc_ext")
    p_s1.add_argument("--ckpt-out-dir", default="checkpoints/vsfc_ext")
    p_s1.add_argument("--pretrained-model-path", default=None)
    p_s1.add_argument("--max-examples", type=int, default=None)
    p_s1.add_argument("--epochs", type=int, default=None)
    p_s1.add_argument("--allow-cpu-fp32", action="store_true")

    p_s2 = sub.add_parser("train-stage2", help="Train Stage-2 sequential transfer from UIT-VSFC checkpoint")
    p_s2.add_argument("--config", default="configs/vsfc_source_transfer.yaml")
    p_s2.add_argument("--direction", choices=("SC", "SD"), required=True)
    p_s2.add_argument("--seed", type=int, required=True)
    p_s2.add_argument("--lr", type=float, default=None)
    p_s2.add_argument("--stage1-ckpt-dir", required=True)
    p_s2.add_argument("--stage1-hash-manifest", default=None)
    p_s2.add_argument("--selection-p1-path", default=None)
    p_s2.add_argument("--clean-dir", default="data/clean")
    p_s2.add_argument("--subsets-dir", default="data/stratified_subsets")
    p_s2.add_argument("--results-dir", default="results/vsfc_ext")
    p_s2.add_argument("--ckpt-out-dir", default="checkpoints/vsfc_ext")
    p_s2.add_argument("--max-examples", type=int, default=None)
    p_s2.add_argument("--epochs", type=int, default=None)
    p_s2.add_argument("--no-save-ckpt", action="store_true")
    p_s2.add_argument("--allow-cpu-fp32", action="store_true")

    p_ana = sub.add_parser("analyze", help="Export 5 exploratory CSV tables and Markdown report")
    p_ana.add_argument("--config", default="configs/vsfc_source_transfer.yaml")
    p_ana.add_argument("--results-dir", required=True)
    p_ana.add_argument("--core10-dir", required=True)
    p_ana.add_argument("--clean-dir", default="data/clean")
    p_ana.add_argument("--raw-neuesc-full", default="data/raw/NEU_ESC_full.csv")
    p_ana.add_argument("--out-tables-dir", default=None)
    p_ana.add_argument("--report-md", default=None)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare-data":
        manifest = prepare_vsfc_source_data(
            raw_dir=args.raw_dir,
            clean_dir=args.clean_dir,
            out_dir=args.out_dir,
        )
        print(
            f"Prepared data/vsfc_source: train={manifest['splits']['train']['clean_rows']}, "
            f"dev={manifest['splits']['dev']['clean_rows']}, "
            f"cross_overlap={manifest['cross_domain_overlap_count']}"
        )
        return 0
    if args.command == "train-stage1":
        res = run_vsfc_stage1(
            config_path=args.config,
            seed=args.seed,
            lr=args.lr,
            vsfc_source_dir=args.vsfc_source_dir,
            clean_dir=args.clean_dir,
            results_dir=args.results_dir,
            ckpt_out_dir=args.ckpt_out_dir,
            pretrained_model_path=args.pretrained_model_path,
            max_examples=args.max_examples,
            epochs_override=args.epochs,
            strict_precision_override=False if args.allow_cpu_fp32 else None,
        )
        print(f"Stage-1 done: run_id={res['run_id']} skipped={res['skipped']}")
        return 0
    if args.command == "train-stage2":
        res = run_vsfc_stage2_seq(
            config_path=args.config,
            direction=args.direction,
            seed=args.seed,
            lr=args.lr,
            stage1_ckpt_dir=args.stage1_ckpt_dir,
            stage1_hash_manifest=args.stage1_hash_manifest,
            selection_p1_path=args.selection_p1_path,
            clean_dir=args.clean_dir,
            subsets_dir=args.subsets_dir,
            results_dir=args.results_dir,
            ckpt_out_dir=args.ckpt_out_dir,
            max_examples=args.max_examples,
            no_save_ckpt=args.no_save_ckpt,
            epochs_override=args.epochs,
            strict_precision_override=False if args.allow_cpu_fp32 else None,
        )
        print(f"Stage-2 done: run_id={res['run_id']} skipped={res['skipped']}")
        return 0
    if args.command == "analyze":
        res = analyze_vsfc_extension(
            results_dir=args.results_dir,
            core10_dir=args.core10_dir,
            config_path=args.config,
            clean_dir=args.clean_dir,
            raw_neuesc_full=args.raw_neuesc_full,
            out_tables_dir=args.out_tables_dir,
            report_md_path=args.report_md,
        )
        print(f"Analysis exported -> {res['tables_dir']} | {res['report_path']}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
