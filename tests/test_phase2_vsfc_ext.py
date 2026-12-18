"""Acceptance tests for UIT-VSFC source-sensitivity extension (`phase2-vsfc-ext-v1`, offline CPU)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from src.common.hashing import hash_text, sha256_file
from src.common.textnorm import normalize_text
from src.phase2.subsets import generate_phase2_subsets
from src.phase2.trainer import Phase2Trainer
from src.vsfc_ext.analysis import analyze_vsfc_extension
from src.vsfc_ext.data import prepare_vsfc_source_data
from src.vsfc_ext.protocol import load_vsfc_ext_config
from src.vsfc_ext.run import run_vsfc_stage1, run_vsfc_stage2_seq
from test_phase2_subsets import _make_synthetic_clean_dir

NB_PATH = Path("notebooks/07_visobert_vsfc_source_10pct_colab.ipynb")


def _protected_hashes() -> dict[str, str]:
    roots = [
        Path(p)
        for p in (
            "data/clean",
            "data/splits",
            "data/subsets_phase2",
            "configs/base.yaml",
            "configs/zs.yaml",
            "configs/seq.yaml",
            "configs/phase2.yaml",
            "src/common/constants.py",
            "src/seq",
            "src/zs",
            "src/stats",
            "src/phase2",
        )
    ]
    files = [
        p
        for root in roots
        for p in (root.rglob("*") if root.is_dir() else [root])
        if p.is_file() and "__pycache__" not in p.parts
    ]
    return {str(p): sha256_file(p) for p in files}


@pytest.fixture(scope="module", autouse=True)
def offline_cpu():
    before = _protected_hashes()
    patch = pytest.MonkeyPatch()
    patch.setenv("HF_HUB_OFFLINE", "1")
    patch.setenv("TRANSFORMERS_OFFLINE", "1")
    patch.setattr(torch.cuda, "is_available", lambda: False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield before
    torch.set_num_threads(threads)
    patch.undo()
    assert _protected_hashes() == before


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("vsfc-ext-corpus")
    clean = _make_synthetic_clean_dir(root)
    subsets = root / "subsets"
    generate_phase2_subsets(
        repo_root=Path.cwd(),
        config_path="configs/phase2_subsets.yaml",
        clean_dir_override=clean,
        subsets_dir_override=subsets,
        reports_dir_override=root / "reports",
    )

    # Synthetic clean vsfc_test_clean.csv inside synthetic clean dir
    words = ["hay", "tốt", "tệ", "chán", "bình thường", "ổn"]
    test_rows = []
    for i in range(18):
        lbl = i % 3
        test_rows.append(
            {
                "id": 90000 + i,
                "text": f"sinh viên test {i} {words[i % len(words)]}",
                "label": lbl,
                "subset": "test",
                "text_seg": f"sinh_viên test {i} {words[i % len(words)]}",
            }
        )
    pd.DataFrame(test_rows).to_csv(clean / "vsfc_test_clean.csv", index=False, lineterminator="\n")

    # Synthetic raw VSFC with 1 label conflict pair + 1 same-label dup
    raw_dir = root / "raw_vsfc"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = []
    idx = 0
    for i in range(36):
        raw_rows.append(
            {
                "id": idx,
                "text": f"giảng viên bài giảng train số {i} {words[i % len(words)]}",
                "Encoded_sentiment": i % 3,
                "Split": "train",
            }
        )
        idx += 1
    # Same-label duplicate (keeps 1)
    raw_rows.append({"id": idx, "text": "giảng viên bài giảng train số 0 hay", "Encoded_sentiment": 0, "Split": "train"})
    idx += 1
    # Conflict-label pair (removes both)
    raw_rows.append({"id": idx, "text": "câu xung đột nhãn nội bộ", "Encoded_sentiment": 0, "Split": "train"})
    idx += 1
    raw_rows.append({"id": idx, "text": "câu xung đột nhãn nội bộ", "Encoded_sentiment": 2, "Split": "train"})
    idx += 1
    for i in range(12):
        raw_rows.append(
            {
                "id": idx,
                "text": f"nội dung dev vsfc mẫu {i} {words[i % len(words)]}",
                "Encoded_sentiment": i % 3,
                "Split": "validation",
            }
        )
        idx += 1
    pd.DataFrame(raw_rows).to_csv(raw_dir / "UIT_VSFC_full.csv", index=False, lineterminator="\n")

    vsfc_src = root / "vsfc_source"
    prepare_vsfc_source_data(raw_dir=raw_dir, clean_dir=clean, out_dir=vsfc_src, check_cross_domain=True)
    return clean, subsets, vsfc_src, raw_dir


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("vsfc-ext-bert")
    (root / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhay\ntốt\ntệ\nổn\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(root / "vocab.txt"), do_lower_case=False).save_pretrained(root)
    torch.manual_seed(7)
    BertModel(
        BertConfig(
            vocab_size=9,
            hidden_size=12,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
        )
    ).save_pretrained(root)
    return root


def _extract_assigned_str(cell_source: str, var_name: str) -> str:
    tree = ast.parse(cell_source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == var_name:
                    return str(ast.literal_eval(node.value))
    raise KeyError(f"{var_name} not found")


def test_vsfc_source_data_manifest_and_zero_leakage(tmp_path, corpus):
    # 1. Verify committed real data/vsfc_source/MANIFEST.json
    manifest_path = Path("data/vsfc_source/MANIFEST.json")
    assert manifest_path.is_file(), "Missing data/vsfc_source/MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["splits"]["train"]["clean_rows"] == 11424
    assert manifest["splits"]["dev"]["clean_rows"] == 1583
    assert manifest["test_clean_reference"]["rows"] == 3166
    assert manifest["cross_domain_overlap_count"] == 0
    assert manifest["underscore_leakage_status"] == "PASS"
    assert sha256_file("data/vsfc_source/vsfc_train_clean.csv") == manifest["files"]["vsfc_train_clean.csv"]
    assert sha256_file("data/vsfc_source/vsfc_dev_clean.csv") == manifest["files"]["vsfc_dev_clean.csv"]

    # 2. Verify synthetic prepare_vsfc_source_data conflict/dup cleanup & leakage detection
    clean, _, vsfc_src, raw_dir = corpus
    syn_manifest = json.loads((vsfc_src / "MANIFEST.json").read_text(encoding="utf-8"))
    assert syn_manifest["splits"]["train"]["clean_rows"] == 36
    assert syn_manifest["splits"]["train"]["conflict_rows_removed"] == 2
    assert syn_manifest["splits"]["train"]["same_label_extra_rows_removed"] == 1

    neu_test_text = pd.read_csv(clean / "neuesc_100.csv").query("subset == 'test'")["text"].iloc[0]
    leaked_raw = tmp_path / "leaked_raw"
    leaked_raw.mkdir()
    df_leak = pd.read_csv(raw_dir / "UIT_VSFC_full.csv")
    df_leak = pd.concat(
        [df_leak, pd.DataFrame([{"id": 99999, "text": neu_test_text, "Encoded_sentiment": 1, "Split": "train"}])],
        ignore_index=True,
    )
    df_leak.to_csv(leaked_raw / "UIT_VSFC_full.csv", index=False)
    with pytest.raises(ValueError, match="Cross-domain test leakage"):
        prepare_vsfc_source_data(raw_dir=leaked_raw, clean_dir=clean, out_dir=tmp_path / "leak_out", check_cross_domain=True)


def test_vsfc_stage1_stage2_resume_and_skip_offline(tmp_path, corpus, tiny, monkeypatch):
    clean, subsets, vsfc_src, _ = corpus
    results_dir = tmp_path / "res"
    ckpt_dir = tmp_path / "ckpt"

    s1 = run_vsfc_stage1(
        config_path="configs/phase2_vsfc_ext.yaml",
        seed=0,
        vsfc_source_dir=vsfc_src,
        clean_dir=clean,
        results_dir=results_dir,
        ckpt_out_dir=ckpt_dir,
        pretrained_model_path=tiny,
        max_examples=20,
        strict_precision_override=False,
        epochs_override=1,
        local_files_only=True,
    )
    assert s1["skipped"] is False
    assert (s1["ckpt_dir"] / "head.pt").is_file()
    assert (results_dir / "vsfc_stage1_ckpt_hash.json").is_file()
    s1_skip = run_vsfc_stage1(
        config_path="configs/phase2_vsfc_ext.yaml",
        seed=0,
        vsfc_source_dir=vsfc_src,
        clean_dir=clean,
        results_dir=results_dir,
        ckpt_out_dir=ckpt_dir,
        pretrained_model_path=tiny,
        max_examples=20,
        strict_precision_override=False,
        epochs_override=1,
        local_files_only=True,
    )
    assert s1_skip["skipped"] is True

    # Seed mismatch rejection
    with pytest.raises(ValueError, match="seed mismatch"):
        run_vsfc_stage2_seq(
            config_path="configs/phase2_vsfc_ext.yaml",
            direction="SC",
            seed=1,
            stage1_ckpt_dir=s1["ckpt_dir"],
            clean_dir=clean,
            subsets_dir=subsets,
            results_dir=results_dir,
            ckpt_out_dir=ckpt_dir,
            strict_precision_override=False,
            epochs_override=1,
        )

    # Tampered Stage-1 checkpoint hash rejection
    tampered_ckpt = tmp_path / "tampered_ckpt" / s1["ckpt_dir"].name
    shutil.copytree(s1["ckpt_dir"], tampered_ckpt)
    head_state = torch.load(tampered_ckpt / "head.pt", map_location="cpu", weights_only=True)
    head_state["weight"] = head_state["weight"] + 1.0
    torch.save(head_state, tampered_ckpt / "head.pt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_vsfc_stage2_seq(
            config_path="configs/phase2_vsfc_ext.yaml",
            direction="SC",
            seed=0,
            stage1_ckpt_dir=tampered_ckpt,
            stage1_hash_manifest=results_dir / "vsfc_stage1_ckpt_hash.json",
            clean_dir=clean,
            subsets_dir=subsets,
            results_dir=results_dir,
            ckpt_out_dir=ckpt_dir,
            strict_precision_override=False,
            epochs_override=1,
        )

    # Crash recovery via resume.pt vs uninterrupted sibling run parity
    clean_res = run_vsfc_stage2_seq(
        config_path="configs/phase2_vsfc_ext.yaml",
        direction="SC",
        seed=0,
        stage1_ckpt_dir=s1["ckpt_dir"],
        stage1_hash_manifest=results_dir / "vsfc_stage1_ckpt_hash.json",
        clean_dir=clean,
        subsets_dir=subsets,
        results_dir=tmp_path / "clean_resume_ref",
        ckpt_out_dir=tmp_path / "clean_resume_ckpt",
        max_examples=8,
        no_save_ckpt=True,
        strict_precision_override=False,
        epochs_override=2,
        run_overrides={"batch_size": 4, "gradient_accumulation_steps": 1},
    )
    orig_save_resume = Phase2Trainer._save_resume
    calls = {"n": 0}

    def crash_on_first_save(self, state, path):
        orig_save_resume(self, state, path)
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated crash after step 1")

    monkeypatch.setattr(Phase2Trainer, "_save_resume", crash_on_first_save)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_vsfc_stage2_seq(
            config_path="configs/phase2_vsfc_ext.yaml",
            direction="SC",
            seed=0,
            stage1_ckpt_dir=s1["ckpt_dir"],
            stage1_hash_manifest=results_dir / "vsfc_stage1_ckpt_hash.json",
            clean_dir=clean,
            subsets_dir=subsets,
            results_dir=tmp_path / "resumed_run",
            ckpt_out_dir=tmp_path / "resumed_ckpt",
            max_examples=8,
            no_save_ckpt=True,
            strict_precision_override=False,
            epochs_override=2,
            run_overrides={"batch_size": 4, "gradient_accumulation_steps": 1},
        )
    monkeypatch.undo()
    resumed_res = run_vsfc_stage2_seq(
        config_path="configs/phase2_vsfc_ext.yaml",
        direction="SC",
        seed=0,
        stage1_ckpt_dir=s1["ckpt_dir"],
        stage1_hash_manifest=results_dir / "vsfc_stage1_ckpt_hash.json",
        clean_dir=clean,
        subsets_dir=subsets,
        results_dir=tmp_path / "resumed_run",
        ckpt_out_dir=tmp_path / "resumed_ckpt",
        max_examples=8,
        no_save_ckpt=True,
        strict_precision_override=False,
        epochs_override=2,
        run_overrides={"batch_size": 4, "gradient_accumulation_steps": 1},
    )
    assert resumed_res["skipped"] is False
    clean_m = json.loads((clean_res["run_dir"] / "metrics.json").read_text(encoding="utf-8"))
    resumed_m = json.loads((resumed_res["run_dir"] / "metrics.json").read_text(encoding="utf-8"))
    assert np.isclose(
        clean_m["test_metrics"]["V3-NEU/none"]["macro_f1"],
        resumed_m["test_metrics"]["V3-NEU/none"]["macro_f1"],
        atol=1e-12,
    )

    for direction in ("SC", "SD"):
        s2 = run_vsfc_stage2_seq(
            config_path="configs/phase2_vsfc_ext.yaml",
            direction=direction,
            seed=0,
            stage1_ckpt_dir=s1["ckpt_dir"],
            stage1_hash_manifest=results_dir / "vsfc_stage1_ckpt_hash.json",
            clean_dir=clean,
            subsets_dir=subsets,
            results_dir=results_dir,
            ckpt_out_dir=ckpt_dir,
            max_examples=20,
            no_save_ckpt=True,
            strict_precision_override=False,
            epochs_override=1,
        )
        assert s2["skipped"] is False
        assert (s2["run_dir"] / "predictions_test.csv").is_file()
        assert (s2["run_dir"] / "completion.json").is_file()

        s2_skip = run_vsfc_stage2_seq(
            config_path="configs/phase2_vsfc_ext.yaml",
            direction=direction,
            seed=0,
            stage1_ckpt_dir=s1["ckpt_dir"],
            stage1_hash_manifest=results_dir / "vsfc_stage1_ckpt_hash.json",
            clean_dir=clean,
            subsets_dir=subsets,
            results_dir=results_dir,
            ckpt_out_dir=ckpt_dir,
            max_examples=20,
            no_save_ckpt=True,
            strict_precision_override=False,
            epochs_override=1,
        )
        assert s2_skip["skipped"] is True


def test_vsfc_analysis_exploratory_contrasts_and_strict_rule(tmp_path, corpus):
    clean, _, _, _ = corpus
    cfg = load_vsfc_ext_config("configs/phase2_vsfc_ext.yaml")
    res_dir = tmp_path / "vsfc_res"
    core_dir = tmp_path / "core10_res"

    neu_test = pd.read_csv(clean / "neuesc_100.csv").query("subset == 'test'").reset_index(drop=True)
    vsm_test = pd.read_csv(clean / "vsmec_test.csv").reset_index(drop=True)

    rng = np.random.default_rng(123)
    s1_rows, s2_rows, core_rows = [], [], []
    for seed in range(5):
        s1_rid = f"ViSoBERT_VSFC3_f100_s{seed}_lr2e-05_p2vsfc1_h00000000"
        s1_rdir = res_dir / "runs" / s1_rid
        s1_rdir.mkdir(parents=True, exist_ok=True)
        (s1_rdir / "metadata.json").write_text(json.dumps({"data_provenance": {"ids_sha256": "abc"}, "source_ckpt_provenance": {}}))
        (s1_rdir / "metrics.json").write_text(json.dumps({"best_epoch": 5, "actual_update_steps": 100}))
        (s1_rdir / "cost.json").write_text(json.dumps({"train_seconds": 10.0, "gpu_hours": 0.003, "peak_vram_mb": 2000.0}))
        for sp in ("dev", "test"):
            s1_rows.append(
                {
                    "run_id": s1_rid, "seed": seed, "lr": 2e-5, "split": sp,
                    "n_eval": 18, "macro_f1": 0.85 + 0.01 * seed, "weighted_f1": 0.86, "accuracy": 0.87,
                    "dev_selection_score": 0.86, "f1_per_class": json.dumps([0.85, 0.80, 0.90]),
                }
            )

        for tgt_df, old_dir, vsfc_dir, n_cls, lr_val, pview in (
            (neu_test, "SA", "SC", 3, 2e-5, "V3-NEU"),
            (vsm_test, "SB", "SD", 7, 3e-5, "V7-VSMEC"),
        ):
            n = len(tgt_df)
            for tag, is_vsfc, meth in (("dft", False, "dft"), ("seq", False, "seq"), ("seq-vsfc", True, "seq-vsfc")):
                rid = f"ViSoBERT_{vsfc_dir if is_vsfc else old_dir}_{meth}_f10_s{seed}_lr{lr_val:g}"
                rdir = (res_dir if is_vsfc else core_dir) / "runs" / rid
                rdir.mkdir(parents=True, exist_ok=True)
                (rdir / "metadata.json").write_text(json.dumps({"data_provenance": {"ids_sha256": f"id_{seed}"}, "source_ckpt_provenance": {"encoder_sha256": "enc"}}))
                (rdir / "metrics.json").write_text(json.dumps({"best_epoch": 4, "actual_update_steps": 50}))
                (rdir / "cost.json").write_text(json.dumps({"train_seconds": 8.0, "gpu_hours": 0.002, "peak_vram_mb": 2100.0}))

                y_true = tgt_df["label"].to_numpy(int)
                y_pred = y_true.copy()
                flip = rng.random(n) < (0.25 if tag == "seq" else 0.15)
                y_pred[flip] = (y_pred[flip] + 1) % n_cls

                pred_df = pd.DataFrame({"id": tgt_df["id"].astype(int)})
                if n_cls == 3:
                    pred_df["y_true3"] = y_true
                    pred_df["y_true7"] = -1
                    pred_df["y_pred7"] = -1
                    pred_df["y_pred3_sum"] = y_pred
                    pred_df["y_pred3_argmax"] = y_pred
                else:
                    from src.common.constants import HARD_MERGE_RULE
                    pred_df["y_true3"] = [HARD_MERGE_RULE[int(y)] for y in y_true]
                    pred_df["y_true7"] = y_true
                    pred_df["y_pred7"] = y_pred
                    y_pred3 = [HARD_MERGE_RULE[int(y)] for y in y_pred]
                    pred_df["y_pred3_sum"] = y_pred3
                    pred_df["y_pred3_argmax"] = y_pred3
                pred_df.to_csv(rdir / "predictions_test.csv", index=False, lineterminator="\n")

                row = {
                    "run_id": rid,
                    "direction": vsfc_dir if is_vsfc else old_dir,
                    "method": meth,
                    "fraction": 10,
                    "seed": seed,
                    "lr": lr_val,
                    "split": "test",
                    "label_view": pview,
                    "map_method": "none",
                    "dev_selection_score": 0.7,
                    "macro_f1": 0.7,
                    "accuracy": 0.7,
                }
                (s2_rows if is_vsfc else core_rows).append(row)

    pd.DataFrame(s1_rows).to_csv(res_dir / "vsfc_stage1_runs.csv", index=False, lineterminator="\n")
    pd.DataFrame(s2_rows).to_csv(res_dir / "vsfc_ext_runs.csv", index=False, lineterminator="\n")
    pd.DataFrame(core_rows).to_csv(core_dir / "phase2_runs.csv", index=False, lineterminator="\n")

    out = analyze_vsfc_extension(
        results_dir=res_dir,
        core10_dir=core_dir,
        config_path="configs/phase2_vsfc_ext.yaml",
        clean_dir=clean,
        raw_neuesc_full=tmp_path / "nonexistent.csv",
    )

    assert len(out["manifest_df"]) == 15
    assert (out["tables_dir"] / "vsfc_stage1_indomain_metrics.csv").is_file()
    assert (out["tables_dir"] / "vsfc_ext_10pct_summary.csv").is_file()
    assert (out["tables_dir"] / "vsfc_ext_10pct_per_class_f1.csv").is_file()
    assert (out["tables_dir"] / "vsfc_ext_10pct_contrasts.csv").is_file()
    assert out["report_path"].is_file()

    contrasts = out["contrasts_df"]
    assert not contrasts.empty
    assert (contrasts["primary"] == False).all()
    assert (contrasts["exploratory"] == True).all()
    assert contrasts["p_holm"].isna().all()
    assert np.isfinite(contrasts["ci_lo"]).all() and np.isfinite(contrasts["ci_hi"]).all()

    strict_pc = out["per_class_df"].loc[out["per_class_df"]["label_view"].eq("V3-VSMEC-strict")]
    assert set(strict_pc["class_name"].unique()) == {"negative", "positive"}


def test_vsfc_notebook_schema_ast_and_scripts():
    raw_bytes = NB_PATH.read_bytes()
    assert b"\r\n" not in raw_bytes, "Notebook must use pure LF newlines"
    nb = json.loads(raw_bytes.decode("utf-8"))
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5

    code_sources = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            src = "".join(cell["source"])
            ast.parse(src)
            code_sources.append((cell["id"], src))

    all_code = "\n".join(s for _, s in code_sources)
    assert "train-stage1" in all_code and "train-stage2" in all_code and "analyze" in all_code

    by_id = dict(code_sources)
    ast.parse(_extract_assigned_str(by_id["vsfc-10"], "PREFLIGHT_SCRIPT"))
    ast.parse(_extract_assigned_str(by_id["vsfc-10"], "DATA_SCRIPT"))
    ast.parse(_extract_assigned_str(by_id["vsfc-16"], "VERIFY_SCRIPT"))


def test_frozen_repo_hashes_and_per_seed_tables(offline_cpu):
    assert _protected_hashes() == offline_cpu
    metrics_csv = Path("reports/phase2/tables/per_seed_metrics_phase2.csv")
    cost_csv = Path("reports/phase2/tables/per_seed_cost_phase2.csv")
    assert metrics_csv.is_file() and cost_csv.is_file()
    mdf = pd.read_csv(metrics_csv, keep_default_na=False)
    cdf = pd.read_csv(cost_csv, keep_default_na=False)
    assert len(mdf) >= 600 and len(cdf) >= 140
    assert {"backbone", "direction", "method", "fraction", "seed", "label_view", "macro_f1"}.issubset(mdf.columns)
    assert {"total_params", "trainable_params", "gpu_hours", "peak_vram_mb"}.issubset(cdf.columns)
