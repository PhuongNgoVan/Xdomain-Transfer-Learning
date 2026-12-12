"""Offline unit tests locking Phase 2 protocol (`phase2-v1`) and verifying statistics (Task 04)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.common.hashing import sha256_file
from src.phase2.protocol import (
    apply_phase2_holm,
    bootstrap_seed_sd_ratio,
    build_phase2_run_id,
    compute_dev_selection_score,
    load_phase2_config,
    should_extend_lora_epochs,
)
from src.seq.analysis import paired_gain
from src.stats.bootstrap import _draw_shared_test_weights
from src.stats.holm import bootstrap_pvalue, holm_adjust

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs/phase2.yaml"


def test_phase2_config_contract_and_tamper_rejection(tmp_path: Path) -> None:
    cfg = load_phase2_config(CONFIG_PATH)
    assert cfg["protocol_version"] == "phase2-v1"
    assert cfg["protocol_tag"] == "p2v1"
    assert cfg["scope_and_budget"]["core_runs_estimated"] == 164
    assert cfg["anchor_100pct"]["mandatory_rerun_count"] == 10

    # Tampering with locked training / C0 / Holm settings must raise ValueError
    for mutator in (
        lambda c: c["training"].__setitem__("patience", 5),
        lambda c: c["training"].__setitem__("evals_per_epoch", 2),
        lambda c: c["c0_protocol"].__setitem__("forbid_100pct_target_checkpoint_below_100", False),
        lambda c: c["c0_protocol"].__setitem__("reset_optimizer_and_scheduler", False),
        lambda c: c["dev_selection"]["vsmec"].__setitem__("filter_dev_rows", True),
        lambda c: c["statistics"].__setitem__("holm_family_size", 4),
    ):
        bad = copy.deepcopy(cfg)
        mutator(bad)
        bad_path = tmp_path / "bad_phase2.yaml"
        bad_path.write_text(yaml.safe_dump(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            load_phase2_config(bad_path)


def test_run_id_embeds_protocol_version_and_changes_with_cfg_hash() -> None:
    cfg = load_phase2_config(CONFIG_PATH)
    rid_a = build_phase2_run_id(
        "ViSoBERT", "SA", "seq-lora-r8", 10, 0, 3e-4, cfg, run_overrides={"r": 8, "alpha": 16}
    )
    rid_b = build_phase2_run_id(
        "ViSoBERT", "SA", "seq-lora-r8", 10, 0, 3e-4, cfg, run_overrides={"r": 8, "alpha": 32}
    )
    assert "_p2v1_h" in rid_a
    assert rid_a != rid_b  # different effective config produces different cfg_hash8

    with pytest.raises(ValueError):
        build_phase2_run_id("ViSoBERT", "SA", "seq_lora", 10, 0, 3e-4, cfg)  # underscore forbidden in method_tag


def test_dev_selection_macro_f1_v5_keeps_all_7class_dev_rows_and_lora_extension() -> None:
    # Suppose 7-class dev has labels 0..6. Predicting class 5 (Surprise) on a true class 0 sample
    # MUST penalize class 0 recall, and predicting class 0 on a true class 6 (Other) sample MUST
    # penalize class 0 precision — proving we do NOT filter out Surprise/Other rows!
    y_true = [0, 0, 1, 2, 3, 4, 5, 6]
    y_pred_clean = [0, 0, 1, 2, 3, 4, 5, 6]
    y_pred_leaked_fp = [0, 0, 1, 2, 3, 4, 0, 0]  # Surprise & Other mispredicted as class 0!

    assert compute_dev_selection_score(y_true, y_pred_clean, "vsmec") == pytest.approx(1.0)
    score_fp = compute_dev_selection_score(y_true, y_pred_leaked_fp, "vsmec")
    assert score_fp < 1.0  # Class 0 precision drops from 2/2 to 2/4 -> F1_0 = 4/6 -> mean < 1.0

    # Objective LoRA epoch extension trigger
    cfg = load_phase2_config(CONFIG_PATH)
    assert should_extend_lora_epochs(best_epoch_1based=9, early_stopped=False, protocol_cfg=cfg) == (True, 15)
    assert should_extend_lora_epochs(best_epoch_1based=10, early_stopped=False, protocol_cfg=cfg) == (True, 15)
    assert should_extend_lora_epochs(best_epoch_1based=8, early_stopped=False, protocol_cfg=cfg) == (False, 10)
    assert should_extend_lora_epochs(best_epoch_1based=9, early_stopped=True, protocol_cfg=cfg) == (False, 10)


def test_statistics_verification_pairing_pvalue_holm_m2_and_sd_ratio_zero() -> None:
    cfg = load_phase2_config(CONFIG_PATH)

    # 1. Verify test ID & seed order mismatch rejection in paired_gain
    ids = np.arange(20)
    y_true = np.array([i % 3 for i in range(20)], dtype=np.int64)
    preds_a = np.tile(y_true, (5, 1))
    preds_b = np.tile((y_true + 1) % 3, (5, 1))

    with pytest.raises(ValueError, match="identical ordered test IDs"):
        paired_gain(
            {"ids": ids, "y_true": y_true, "preds": preds_a, "seeds": [0, 1, 2, 3, 4]},
            {"ids": ids[::-1], "y_true": y_true, "preds": preds_a, "seeds": [0, 1, 2, 3, 4]},
            labels=[0, 1, 2],
            seeds=[0, 1, 2, 3, 4],
            boot=200,
        )
    with pytest.raises(ValueError, match="identical ordered seed IDs"):
        paired_gain(
            {"ids": ids, "y_true": y_true, "preds": preds_a, "seeds": [0, 1, 2, 3, 4]},
            {"ids": ids, "y_true": y_true, "preds": preds_a, "seeds": [0, 1, 2, 4, 3]},
            labels=[0, 1, 2],
            seeds=[0, 1, 2, 3, 4],
            boot=200,
        )

    # 2. Verify shared test sentence weights in paired resampling
    rng = np.random.Generator(np.random.PCG64(42))
    w_map = _draw_shared_test_weights(
        rng,
        {"dft": {"y_true": y_true}, "seq": {"y_true": y_true}},
        share_test=True,
        size=16,
    )
    assert w_map["dft"] is w_map["seq"]

    # 3. Verify two-sided bootstrap_pvalue under symmetric zero-centered draws and finite-sample +1/(B+1) bound
    symmetric_null_draws = np.concatenate([np.full(500, -0.02), np.full(500, 0.02)])
    assert bootstrap_pvalue(symmetric_null_draws) == pytest.approx(1.0)
    strictly_positive_draws = np.full(1000, 0.05)
    p_min = bootstrap_pvalue(strictly_positive_draws)
    assert p_min == pytest.approx(2.0 / 1001.0)
    assert p_min > 0.0  # never zero due to finite-sample +1/(B+1) correction

    # 4. Verify Phase 2 Holm m=2 adjustment AND withholding when family incomplete or <5 seeds
    rows_complete = [
        {
            "backbone": "ViSoBERT",
            "direction": "SA",
            "fraction": 10,
            "contrast": "seq_minus_dft",
            "label_view": "V3-NEU",
            "stat": "macro_f1",
            "n_seeds": 5,
            "p_boot": 0.01,
        },
        {
            "backbone": "ViSoBERT",
            "direction": "SB",
            "fraction": 10,
            "contrast": "seq_minus_dft",
            "label_view": "V7-VSMEC",
            "stat": "macro_f1",
            "n_seeds": 5,
            "p_boot": 0.03,
        },
        {
            "backbone": "ViSoBERT",
            "direction": "SA",
            "fraction": 25,
            "contrast": "seq_minus_dft",
            "label_view": "V3-NEU",
            "stat": "macro_f1",
            "n_seeds": 5,
            "p_boot": 0.005,
        },
    ]
    out_complete = apply_phase2_holm(copy.deepcopy(rows_complete), cfg)
    assert out_complete[0]["primary"] is True and out_complete[0]["p_holm"] == pytest.approx(0.02)
    assert out_complete[0]["significant"] is True
    assert out_complete[1]["primary"] is True and out_complete[1]["p_holm"] == pytest.approx(0.03)
    assert out_complete[1]["significant"] is True
    assert out_complete[2]["exploratory"] is True and np.isnan(out_complete[2]["p_holm"])

    # Missing SB primary -> must withhold p_holm (never shrink m=2 -> m=1)
    out_missing = apply_phase2_holm(copy.deepcopy(rows_complete[:1]), cfg)
    assert np.isnan(out_missing[0]["p_holm"]) and out_missing[0]["significant"] is None

    # 5. Verify SD ratio handling when denominator SD == 0 vs SD > 0
    zero_var_arm = {"ids": ids, "y_true": y_true, "preds": preds_a, "seeds": [0, 1, 2, 3, 4]}
    varied_preds = np.vstack([preds_a[0], preds_b[0], preds_a[0], preds_b[0], preds_a[0]])
    varied_arm = {"ids": ids, "y_true": y_true, "preds": varied_preds, "seeds": [0, 1, 2, 3, 4]}

    undef = bootstrap_seed_sd_ratio(zero_var_arm, varied_arm, labels=[0, 1, 2], seeds=[0, 1, 2, 3, 4], boot=300)
    assert undef["defined"] is False
    assert np.isnan(undef["point"]) and np.isnan(undef["ci_lo"]) and np.isnan(undef["ci_hi"])

    less_varied_preds = np.vstack([preds_a[0], preds_a[0], preds_a[0], preds_a[0], preds_b[0]])
    less_varied_arm = {"ids": ids, "y_true": y_true, "preds": less_varied_preds, "seeds": [0, 1, 2, 3, 4]}
    ratio_res = bootstrap_seed_sd_ratio(
        varied_arm, less_varied_arm, labels=[0, 1, 2], seeds=[0, 1, 2, 3, 4], boot=500, boot_seed=7
    )
    assert ratio_res["defined"] is True
    assert 0.0 < ratio_res["point"] < 1.0
    assert np.isfinite(ratio_res["ci_lo"]) and np.isfinite(ratio_res["ci_hi"])
