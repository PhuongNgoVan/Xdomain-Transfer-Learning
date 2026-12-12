"""Task 10b acceptance & offline verification tests (100% offline CPU)."""

import ast
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from src.common.hashing import sha256_file
from src.phase2.models import build_phase2_model, count_model_parameters
from src.phase2.protocol import canonical_digest, load_phase2_config
from src.phase2.run import atomic_json, run_phase2_experiment
from src.phase2.subsets import generate_phase2_subsets, load_phase2_target_splits
from src.plm.model_ckpt import Stage1Classifier
from test_phase2_subsets import _make_synthetic_clean_dir

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = REPO_ROOT / "notebooks" / "06_visobert_anchor_100pct_colab.ipynb"


def _protected_hashes():
    roots = [
        REPO_ROOT / p
        for p in (
            "data/raw",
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
    root = tmp_path_factory.mktemp("task10b-corpus")
    clean = _make_synthetic_clean_dir(root)
    subsets = root / "subsets"
    generate_phase2_subsets(
        repo_root=REPO_ROOT,
        config_path="configs/phase2_subsets.yaml",
        clean_dir_override=clean,
        subsets_dir_override=subsets,
        reports_dir_override=root / "reports",
    )
    return clean, subsets


@pytest.fixture(scope="module")
def tiny_bert(tmp_path_factory):
    root = tmp_path_factory.mktemp("task10b-tiny-bert")
    (root / "vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\ngood\nbad\n", encoding="utf-8"
    )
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


class SeededFakeTrainer:
    """Fast inspectable fake trainer producing deterministic, seed-varying probabilities."""

    def __init__(self, bert_dir, direction="SA", seed=0, method="dft"):
        cfg = load_phase2_config(REPO_ROOT / "configs/phase2.yaml")
        self.model, self.tokenizer, _ = build_phase2_model(
            "dft",
            direction,
            "ViSoBERT",
            seed,
            100,
            cfg,
            pretrained_model_path=bert_dir,
            local_files_only=True,
        )
        self.labels = self.model.num_labels
        self.seed = int(seed)
        self.method = str(method)
        self.selected = False
        self.cost = {}

    def fit(self, train_texts, train_labels, dev_texts, dev_labels, work_dir):
        assert not any(" test " in t for t in train_texts + dev_texts)
        self.selected = True
        self.cost = {
            **count_model_parameters(self.model),
            "train_seconds": 0.12 + 0.01 * self.seed,
            "gpu_hours": 0.0,
            "peak_vram_mb": 0.0,
            "gpu_name": "CPU",
            "n_gpus": 0,
            "actual_update_steps": 4 + self.seed,
            "trunc_rate": 0.0,
        }
        return {
            "best_step": 4,
            "best_epoch": 2.0,
            "history": [{"dev_selection_score": 0.55 + 0.01 * self.seed}],
            "early_stopped": False,
            "actual_update_steps": 4 + self.seed,
            "cost": self.cost,
        }

    def predict(self, texts):
        assert self.selected
        rng = np.random.default_rng(1000 + self.seed * 31 + (7 if self.method == "seq" else 0))
        base = np.arange(1, self.labels + 1, dtype=np.float64)
        logits = np.tile(base, (len(texts), 1)) + rng.normal(0.0, 0.35, size=(len(texts), self.labels))
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def save(self, path):
        self.model.save_stage1_checkpoint(self.tokenizer, path)


def _cell_by_id(nb: dict, cell_id: str) -> dict:
    for cell in nb["cells"]:
        if cell.get("id") == cell_id:
            return cell
    raise KeyError(f"Missing cell id: {cell_id}")


def _extract_embedded_script(cell_source: str, var_name: str) -> str:
    tree = ast.parse(cell_source)
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == var_name
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "replace"
            and isinstance(node.value.func.value, ast.Constant)
            and isinstance(node.value.func.value.value, str)
        ):
            return node.value.func.value.value
    raise AssertionError(f"Could not extract embedded script {var_name!r} from cell AST")


def _build_locked_selection(clean_dir: Path, subsets_dir: Path, out_path: Path) -> Path:
    cfg = load_phase2_config(REPO_ROOT / "configs/phase2.yaml")
    lrs = {
        ("SA", "dft"): 3e-5,
        ("SA", "seq"): 2e-5,
        ("SB", "dft"): 2e-5,
        ("SB", "seq"): 3e-5,
    }
    selected = {}
    for (direction, method), lr in lrs.items():
        ds = "neuesc" if direction == "SA" else "vsmec"
        _, _, _, meta = load_phase2_target_splits(ds, 100, 0, clean_dir=clean_dir, subsets_dir=subsets_dir)
        selected[f"ViSoBERT/{direction}/{method}"] = {
            "backbone": "ViSoBERT",
            "direction": direction,
            "method": method,
            "lr": lr,
            "dev_selection_score": 0.7,
            "data_hash": canonical_digest(meta["source_files_sha256"]),
            "ids_sha256": meta["ids_sha256"],
            "run_id": f"ViSoBERT_{direction}_{method}_f10_s0_lr{lr:g}_p2v1_synthetic",
            "grid_edge": False,
        }
    payload = {
        "protocol_version": cfg["protocol_version"],
        "protocol_hash": canonical_digest(cfg),
        "tie_breaker": "smaller_lr",
        "selected": selected,
    }
    atomic_json(out_path, payload)
    return out_path


def _create_stage1_ckpts(root: Path, bert_dir: Path, seeds: range) -> Path:
    cfg = load_phase2_config(REPO_ROOT / "configs/phase2.yaml")
    vsmec_root = root / "stage1" / "vsmec"
    neu3_root = root / "stage1" / "neu3"
    for dom, num_labels, prefix, dom_root in (
        ("vsmec", 7, "Stage1-base-bf16", vsmec_root),
        ("neu3", 3, "NEU3-base-bf16", neu3_root),
    ):
        base_m, tok, _ = build_phase2_model(
            "dft", "SB" if dom == "vsmec" else "SA", "ViSoBERT", 0, 100, cfg,
            pretrained_model_path=bert_dir, local_files_only=True,
        )
        for s in seeds:
            ckpt = Stage1Classifier(copy.deepcopy(base_m.encoder), num_labels)
            ckpt.save_stage1_checkpoint(tok, dom_root / f"ViSoBERT_{prefix}_s{s}_lr2e-05")
    return root / "stage1"


def test_task10b_notebook_schema_ast_and_job_contract() -> None:
    raw = NB_PATH.read_bytes()
    assert b"\r\n" not in raw, "Notebook must use LF-only line endings"
    nb = json.loads(raw.decode("utf-8"))
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    assert len(nb["cells"]) == 23

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
    assert len(code_cells) == 11 and len(md_cells) == 12
    for c in code_cells:
        assert c["outputs"] == []
        assert c["execution_count"] is None
        ast.parse("".join(c["source"]))

    # Verify extracted embedded subprocess scripts parse cleanly
    for cell_id, var_name in (
        ("task10b-12", "preflight_env_script"),
        ("task10b-14", "stage_and_data_script"),
        ("task10b-18", "verify_main_script"),
        ("task10b-20", "analyze_and_report_script"),
    ):
        script_src = _extract_embedded_script("".join(_cell_by_id(nb, cell_id)["source"]), var_name)
        ast.parse(script_src)

    cfg_src = "".join(_cell_by_id(nb, "task10b-02")["source"])
    assert 'BACKUP_DFT_CKPTS_TO_DRIVE = "c0_only"' in cfg_src
    assert "RUN_SB_100 = True" in cfg_src
    assert "RUN_SA_100_C0 = True" in cfg_src
    assert "Task10b_Anchor100" in cfg_src

    exec_src = "".join(_cell_by_id(nb, "task10b-16")["source"])
    assert 'dom = "vsmec" if direction == "SA" else "neu3"' in exec_src
    assert "--c0-stage1-run-dir" in exec_src

    # Verify exact 19-job order & save_ckpt policy built by MAIN_JOBS logic
    jobs = []
    for chunk in exec_src.splitlines():
        if chunk.startswith("MAIN_JOBS") or chunk.startswith("if RUN_") or chunk.startswith("    MAIN_JOBS"):
            jobs.append(chunk)
    ns = {"RUN_SB_100": True, "RUN_SA_100_C0": True}
    exec("\n".join(jobs), {}, ns)
    main_jobs = ns["MAIN_JOBS"]
    assert len(main_jobs) == 19
    assert sum(1 for j in main_jobs if j[0] == "SB") == 13
    assert sum(1 for j in main_jobs if j[0] == "SA") == 6
    assert sum(1 for j in main_jobs if j[4] is True) == 6  # DFT s0..2 in SB & SA
    assert main_jobs[0:6] == [
        ("SB", 100, "dft", 0, True),
        ("SB", 100, "dft", 1, True),
        ("SB", 100, "dft", 2, True),
        ("SB", 100, "c0", 0, False),
        ("SB", 100, "c0", 1, False),
        ("SB", 100, "c0", 2, False),
    ]
    assert main_jobs[13:19] == [
        ("SA", 100, "dft", 0, True),
        ("SA", 100, "dft", 1, True),
        ("SA", 100, "dft", 2, True),
        ("SA", 100, "c0", 0, False),
        ("SA", 100, "c0", 1, False),
        ("SA", 100, "c0", 2, False),
    ]


def test_fraction100_dft_c0_seq_and_skip_offline_cpu(tmp_path, corpus, tiny_bert) -> None:
    clean_dir, subsets_dir = corpus
    sel_path = _build_locked_selection(clean_dir, subsets_dir, tmp_path / "selection_p1_lr.json")
    stage1_root = _create_stage1_ckpts(tmp_path, tiny_bert, range(1))
    results_dir = tmp_path / "results"
    ckpt_dir = tmp_path / "ckpt"

    def run_one(**kw):
        direction = kw["direction"]
        method = kw["method"]
        seed = kw.get("seed", 0)
        return run_phase2_experiment(
            config_path=str(REPO_ROOT / "configs/phase2.yaml"),
            backbone="ViSoBERT",
            fraction=100,
            run_mode="main",
            clean_dir=clean_dir,
            subsets_dir=subsets_dir,
            results_dir=results_dir,
            ckpt_out_dir=ckpt_dir,
            pretrained_model_path=tiny_bert,
            selection_path=sel_path,
            trainer=SeededFakeTrainer(tiny_bert, direction, seed=seed, method=method),
            **kw,
        )

    # SB fraction=100, seed=0: DFT (save_ckpt) -> C0 (--no-save-ckpt) -> Seq (--no-save-ckpt)
    sb_dft = run_one(direction="SB", method="dft", seed=0, lr=2e-5, no_save_ckpt=False)
    assert not sb_dft["skipped"] and len(sb_dft["rows"]) == 8
    assert (ckpt_dir / sb_dft["run_id"] / "head.pt").is_file()

    sb_c0 = run_one(direction="SB", method="c0", seed=0, lr=3e-5, c0_stage1_run_dir=sb_dft["run_dir"], no_save_ckpt=True)
    assert not sb_c0["skipped"] and len(sb_c0["rows"]) == 8
    sb_c0_meta = json.loads((sb_c0["run_dir"] / "metadata.json").read_text(encoding="utf-8"))
    assert sb_c0_meta["source_ckpt_provenance"]["stage1_dft_run_id"] == sb_dft["run_id"]

    sb_seq = run_one(direction="SB", method="seq", seed=0, lr=3e-5, source_ckpt_root=stage1_root / "neu3", no_save_ckpt=True)
    assert not sb_seq["skipped"] and len(sb_seq["rows"]) == 8

    # SA fraction=100, seed=0: DFT (save_ckpt) -> C0 (--no-save-ckpt)
    sa_dft = run_one(direction="SA", method="dft", seed=0, lr=3e-5, no_save_ckpt=False)
    assert not sa_dft["skipped"] and len(sa_dft["rows"]) == 2
    sa_c0 = run_one(direction="SA", method="c0", seed=0, lr=2e-5, c0_stage1_run_dir=sa_dft["run_dir"], no_save_ckpt=True)
    assert not sa_c0["skipped"] and len(sa_c0["rows"]) == 2

    # Repeat calls must SKIP cleanly
    assert run_one(direction="SB", method="dft", seed=0, lr=2e-5, no_save_ckpt=False)["skipped"]
    assert run_one(direction="SB", method="c0", seed=0, lr=3e-5, c0_stage1_run_dir=sb_dft["run_dir"], no_save_ckpt=True)["skipped"]
    assert run_one(direction="SB", method="seq", seed=0, lr=3e-5, source_ckpt_root=stage1_root / "neu3", no_save_ckpt=True)["skipped"]
    assert run_one(direction="SA", method="dft", seed=0, lr=3e-5, no_save_ckpt=False)["skipped"]
    assert run_one(direction="SA", method="c0", seed=0, lr=2e-5, c0_stage1_run_dir=sa_dft["run_dir"], no_save_ckpt=True)["skipped"]


def test_extracted_verify_and_analyze_scripts_end_to_end_19_runs(tmp_path, corpus, tiny_bert) -> None:
    clean_dir, subsets_dir = corpus
    sel_path = _build_locked_selection(clean_dir, subsets_dir, tmp_path / "selection_p1_lr.json")
    stage1_root = _create_stage1_ckpts(tmp_path, tiny_bert, range(5))

    results_dir = tmp_path / "t10b_results"
    ckpt_dir = tmp_path / "t10b_ckpt"
    env_dir = tmp_path / "t10b_env"
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "environment.json").write_text(
        json.dumps({"gpu": {"device_name": "CPU-Test"}, "torch": torch.__version__}), encoding="utf-8"
    )

    # Create frozen_before.json just like cell task10b-06 so frozen hash check is exercised
    frozen_paths = [
        p
        for folder in ("data/clean", "data/splits", "data/subsets_phase2", "src/seq", "src/zs", "src/stats", "src/phase2")
        for p in sorted((REPO_ROOT / folder).rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    ]
    frozen_paths += [
        REPO_ROOT / rel
        for rel in ("configs/base.yaml", "configs/zs.yaml", "configs/seq.yaml", "configs/phase2.yaml", "src/common/constants.py")
    ]
    (env_dir / "frozen_before.json").write_text(
        json.dumps({p.relative_to(REPO_ROOT).as_posix(): sha256_file(p) for p in frozen_paths}, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lrs = {("SA", "dft"): 3e-5, ("SA", "c0"): 2e-5, ("SB", "dft"): 2e-5, ("SB", "c0"): 3e-5, ("SB", "seq"): 3e-5}
    dft_dirs = {}
    t10b_jobs = (
        [("SB", "dft", s, True) for s in range(3)]
        + [("SB", "c0", s, False) for s in range(3)]
        + [("SB", "dft", s, False) for s in range(3, 5)]
        + [("SB", "seq", s, False) for s in range(5)]
        + [("SA", "dft", s, True) for s in range(3)]
        + [("SA", "c0", s, False) for s in range(3)]
    )
    assert len(t10b_jobs) == 19

    for direction, method, seed, save_ckpt in t10b_jobs:
        extra = {}
        if method == "seq":
            extra["source_ckpt_root"] = stage1_root / ("vsmec" if direction == "SA" else "neu3")
        elif method == "c0":
            extra["c0_stage1_run_dir"] = dft_dirs[(direction, seed)]
        res = run_phase2_experiment(
            config_path=str(REPO_ROOT / "configs/phase2.yaml"),
            backbone="ViSoBERT",
            direction=direction,
            method=method,
            fraction=100,
            seed=seed,
            lr=lrs[(direction, method)],
            run_mode="main",
            clean_dir=clean_dir,
            subsets_dir=subsets_dir,
            results_dir=results_dir,
            ckpt_out_dir=ckpt_dir,
            pretrained_model_path=tiny_bert,
            selection_path=sel_path,
            no_save_ckpt=not save_ckpt,
            trainer=SeededFakeTrainer(tiny_bert, direction, seed=seed, method=method),
            **extra,
        )
        if method == "dft" and save_ckpt:
            dft_dirs[(direction, seed)] = res["run_dir"]

    # Mock Task 10 100% SA runs (5 DFT + 5 Seq, --no-save-ckpt) in task10_dir / "main"
    task10_dir = tmp_path / "task10"
    for method, lr in (("dft", 3e-5), ("seq", 2e-5)):
        for s in range(5):
            run_phase2_experiment(
                config_path=str(REPO_ROOT / "configs/phase2.yaml"),
                backbone="ViSoBERT",
                direction="SA",
                method=method,
                fraction=100,
                seed=s,
                lr=lr,
                run_mode="main",
                clean_dir=clean_dir,
                subsets_dir=subsets_dir,
                results_dir=task10_dir / "main",
                ckpt_out_dir=tmp_path / "t10_ckpt",
                pretrained_model_path=tiny_bert,
                source_ckpt_root=(stage1_root / "vsmec") if method == "seq" else None,
                selection_path=sel_path,
                no_save_ckpt=True,
                trainer=SeededFakeTrainer(tiny_bert, "SA", seed=s, method=method),
            )

    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    verify_src = _extract_embedded_script("".join(_cell_by_id(nb, "task10b-18")["source"]), "verify_main_script")
    analyze_src = _extract_embedded_script("".join(_cell_by_id(nb, "task10b-20")["source"]), "analyze_and_report_script")

    verify_ctx = {
        "repo_dir": str(REPO_ROOT),
        "results_dir": str(results_dir),
        "ckpt_out_dir": str(ckpt_dir),
        "env_dir": str(env_dir),
        "selection_stage_path": str(sel_path),
        "clean_dir": str(clean_dir),
        "subsets_dir": str(subsets_dir),
        "run_sb_100": True,
        "run_sa_100_c0": True,
        "max_examples": None,
        "verify_real_stage1_seed0_sha": False,
    }
    v_res = subprocess.run(
        [sys.executable, "-u", "-c", verify_src.replace("__CTX_PLACEHOLDER__", repr(json.dumps(verify_ctx)))],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert v_res.returncode == 0, v_res.stdout
    verif = json.loads((results_dir / "verification.json").read_text(encoding="utf-8"))
    assert verif["status"] == "PASS"
    assert verif["n_verified_runs"] == 19
    assert verif["n_csv_rows_verified"] == 116
    assert verif["n_dev_csv_rows"] == 32
    assert verif["n_test_csv_rows"] == 84

    analyze_ctx = {
        "results_dir": str(results_dir),
        "env_dir": str(env_dir),
        "include_external_tasks": True,
        "task10_dir": str(task10_dir),
        "boot_override": 40,
    }
    a_res = subprocess.run(
        [sys.executable, "-u", "-c", analyze_src.replace("__CTX_PLACEHOLDER__", repr(json.dumps(analyze_ctx)))],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert a_res.returncode == 0, a_res.stdout

    tables_dir = results_dir / "tables"
    manifest = pd.read_csv(tables_dir / "task10b_manifest_19runs.csv")
    metrics_100 = pd.read_csv(tables_dir / "task10b_metrics_100pct.csv")
    per_class = pd.read_csv(tables_dir / "task10b_per_class_f1_100pct.csv")
    contrasts = pd.read_csv(tables_dir / "task10b_contrasts_100pct.csv")
    report_md = results_dir / "task10b_anchor100.md"

    assert len(manifest) == 19
    assert not metrics_100.empty
    assert report_md.is_file() and report_md.stat().st_size > 100

    strict_rows = per_class.loc[per_class["label_view"] == "V3-VSMEC-strict"]
    assert not strict_rows.empty
    assert set(strict_rows["class_name"]) == {"negative", "positive"}
    assert set(strict_rows["class_id"].astype(int)) == {0, 2}

    f100 = contrasts.loc[contrasts["fraction"].astype(int) == 100]
    assert not f100.empty
    assert (~f100["primary"].astype(bool)).all()
    assert f100["exploratory"].astype(bool).all()
    assert f100["p_holm"].isna().all()

    sb_pairs = set(zip(f100.loc[f100["direction"] == "SB", "contrast"], f100.loc[f100["direction"] == "SB", "label_view"], f100.loc[f100["direction"] == "SB", "n_seeds"].astype(int)))
    for view in ("V7-VSMEC", "V5-VSMEC", "V3-VSMEC", "V3-VSMEC-strict"):
        assert ("seq_minus_dft", view, 5) in sb_pairs
        assert ("c0_minus_dft", view, 3) in sb_pairs
        assert ("seq_minus_c0", view, 3) in sb_pairs

    sa_pairs = set(zip(f100.loc[f100["direction"] == "SA", "contrast"], f100.loc[f100["direction"] == "SA", "n_seeds"].astype(int)))
    assert ("c0_minus_dft", 3) in sa_pairs
    assert ("seq_minus_dft", 5) in sa_pairs
    assert ("seq_minus_c0", 3) in sa_pairs
    assert ("dft_t10b_minus_dft_t10", 3) in sa_pairs
