"""Task 10 acceptance tests: LLRD, pure-PyTorch LoRA, selection_p2 & CLI (100% offline CPU)."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from src.common.hashing import sha256_file
from src.phase2 import cli as phase2_cli
from src.phase2.llrd import LLRDOptimizerBuilder, summarize_llrd_groups
from src.phase2.lora import LoRALinear, LoRAModelAdapter, load_lora_checkpoint, save_lora_checkpoint
from src.phase2.models import build_phase2_model, count_model_parameters
from src.phase2.protocol import canonical_digest, load_phase2_config
from src.phase2.run import run_phase2_experiment
from src.phase2.select_lr import select_phase2_p1_lr
from src.phase2.select_p2 import select_phase2_p2_hparams, validate_p2_selection_lock
from src.phase2.subsets import generate_phase2_subsets
from src.phase2.trainer import Phase2Trainer
from src.plm.model_ckpt import Stage1Classifier
from test_phase2_subsets import _make_synthetic_clean_dir


def _protected_hashes():
    roots = [
        Path(p)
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
            "src/phase2/data.py",
            "src/phase2/models.py",
            "src/phase2/protocol.py",
            "src/phase2/run.py",
            "src/phase2/select_lr.py",
            "src/phase2/subsets.py",
            "src/phase2/trainer.py",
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
    root = tmp_path_factory.mktemp("task10-corpus")
    clean = _make_synthetic_clean_dir(root)
    subsets = root / "subsets"
    generate_phase2_subsets(
        repo_root=Path.cwd(),
        config_path="configs/phase2_subsets.yaml",
        clean_dir_override=clean,
        subsets_dir_override=subsets,
        reports_dir_override=root / "reports",
    )
    return clean, subsets


@pytest.fixture(scope="module")
def tiny2(tmp_path_factory):
    """2-layer tiny local BERT so layer_0 vs layer_1 decay and 4 LoRA targets are distinct."""
    root = tmp_path_factory.mktemp("task10-bert2")
    (root / "vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\ngood\nbad\n", encoding="utf-8"
    )
    BertTokenizerFast(vocab_file=str(root / "vocab.txt"), do_lower_case=False).save_pretrained(root)
    torch.manual_seed(7)
    BertModel(
        BertConfig(
            vocab_size=9,
            hidden_size=12,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=16,
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
        )
    ).save_pretrained(root)
    return root


@pytest.fixture(scope="module")
def source_ckpts(tmp_path_factory, tiny2):
    root = tmp_path_factory.mktemp("task10-src-ckpt")
    tok = BertTokenizerFast.from_pretrained(str(tiny2), local_files_only=True)
    for domain, num_labels, prefix in (
        ("vsmec", 7, "ViSoBERT_Stage1-base-bf16"),
        ("neu3", 3, "ViSoBERT_NEU3-base-bf16"),
    ):
        for seed in range(2):
            torch.manual_seed(100 + seed)
            enc = BertModel.from_pretrained(str(tiny2), local_files_only=True)
            with torch.no_grad():
                for p in enc.parameters():
                    p.add_(0.05 * (seed + 1))
            Stage1Classifier(enc, num_labels=num_labels).save_stage1_checkpoint(
                tok, root / f"{prefix}_s{seed}_lr2e-05"
            )
    return root


TRAIN = ["hello world", "good", "bad world", "hello", "good world", "bad"]
LABELS = [0, 1, 2, 1, 2, 0]


class _ScoreFakeTrainer:
    def __init__(self, tiny2, direction="SA", *, best_epoch=2.0, early_stopped=True, dev_acc=0.6, trainable_subset=False):
        cfg = load_phase2_config()
        adapter = LoRAModelAdapter(r=8, lora_alpha=16) if trainable_subset else None
        self.model, self.tokenizer, _ = build_phase2_model(
            "dft", direction, "ViSoBERT", 0, 10, cfg,
            pretrained_model_path=tiny2, local_files_only=True, model_adapter_fn=adapter,
        )
        self.labels = self.model.num_labels
        self.best_epoch = float(best_epoch)
        self.early_stopped = bool(early_stopped)
        self.dev_acc = float(dev_acc)
        self.custom_saver = save_lora_checkpoint if trainable_subset else None
        self.dev_labels = None
        self.seen = []

    def fit(self, train_texts, train_labels, dev_texts, dev_labels, work_dir):
        self.seen += train_texts + dev_texts
        self.dev_labels = list(dev_labels)
        self.cost = {
            **count_model_parameters(self.model),
            "train_seconds": 0.1,
            "gpu_hours": 0.0,
            "peak_vram_mb": 0.0,
            "gpu_name": "CPU",
            "n_gpus": 0,
            "actual_update_steps": int(round(self.best_epoch)),
            "trunc_rate": 0.0,
        }
        return {
            "best_step": int(round(self.best_epoch)),
            "best_epoch": self.best_epoch,
            "history": [{"epoch": self.best_epoch, "step": int(round(self.best_epoch)), "train_loss": 0.2, "dev_selection_score": self.dev_acc}],
            "early_stopped": self.early_stopped,
            "actual_update_steps": int(round(self.best_epoch)),
            "cost": self.cost,
        }

    def predict(self, texts):
        self.seen += texts
        probs = np.full((len(texts), self.labels), 0.01 / max(self.labels - 1, 1), dtype=np.float64)
        if self.dev_labels is not None and len(texts) == len(self.dev_labels):
            n_correct = int(round(len(texts) * self.dev_acc))
            for i, lbl in enumerate(self.dev_labels):
                pred_lbl = int(lbl) if i < n_correct else (int(lbl) + 1) % self.labels
                probs[i, :] = 0.02 / (self.labels - 1)
                probs[i, pred_lbl] = 0.98
        else:
            probs = np.tile(np.arange(1, self.labels + 1) / sum(range(1, self.labels + 1)), (len(texts), 1))
        return probs

    def save(self, path):
        if self.custom_saver is not None:
            self.custom_saver(self.model, self.tokenizer, Path(path))
        else:
            self.model.save_stage1_checkpoint(self.tokenizer, path)


@pytest.mark.parametrize("decay", [0.8, 0.9])
def test_llrd_groups_exact_formula_monotonicity_and_completeness(tmp_path, tiny2, source_ckpts, decay):
    cfg = load_phase2_config()
    model, tok, _ = build_phase2_model("seq", "SA", "ViSoBERT", 0, 10, cfg, source_ckpt_root=source_ckpts)
    peak_lr = 2.0e-5
    summary = summarize_llrd_groups(model, peak_lr, decay, weight_decay=0.01)
    by_name = {}
    for g in summary:
        by_name.setdefault(g["group_name"], g["lr"])
    assert by_name["head"] == pytest.approx(peak_lr)
    assert by_name["pooler"] == pytest.approx(peak_lr)
    assert by_name["layer_1"] == pytest.approx(peak_lr * (decay ** 1))
    assert by_name["layer_0"] == pytest.approx(peak_lr * (decay ** 2))
    assert by_name["embeddings"] == pytest.approx(peak_lr * (decay ** 3))
    assert by_name["embeddings"] < by_name["layer_0"] < by_name["layer_1"] < by_name["head"]

    builder = LLRDOptimizerBuilder(decay)
    settings = {**cfg["training"], "precision": "fp32", "lr": peak_lr, "epochs": 2, "batch_size": 2, "gradient_accumulation_steps": 1}
    opt = builder(model, settings)
    all_trainable = {id(p) for p in model.parameters() if p.requires_grad}
    grouped = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(grouped) == len(all_trainable) and set(grouped) == all_trainable
    assert any(g["weight_decay"] == 0.0 for g in opt.param_groups)
    assert any(g["weight_decay"] == 0.01 for g in opt.param_groups)

    # Check unassigned trainable parameter rejection.
    model.extra_orphan = torch.nn.Parameter(torch.zeros(2))
    with pytest.raises(ValueError, match="Unassigned trainable parameter"):
        builder(model, settings)
    delattr(model, "extra_orphan")

    # Fit and verify scheduler ratio preservation across positive-LR steps & actual encoder+head updates.
    before_head = model.head.weight.detach().clone()
    before_l0 = model.encoder.encoder.layer[0].attention.self.query.weight.detach().clone()
    observed_ratios = []
    trainer = Phase2Trainer(model, tok, "neuesc", 3, 0, {**settings, "lr": 1e-3}, optimizer_builder=builder)
    orig_step = torch.optim.AdamW.step
    def record_ratios_on_step(opt_self, *args, **kwargs):
        out = orig_step(opt_self, *args, **kwargs)
        head_lr = opt_self.param_groups[0]["lr"]
        if head_lr > 0.0:
            observed_ratios.append([g["lr"] / head_lr for g in opt_self.param_groups])
        return out
    trainer_opt_patch = pytest.MonkeyPatch()
    trainer_opt_patch.setattr(torch.optim.AdamW, "step", record_ratios_on_step)
    try:
        trainer.fit(TRAIN, LABELS, TRAIN, LABELS, tmp_path / f"llrd-{decay}")
    finally:
        trainer_opt_patch.undo()
    init_ratios = [g["initial_lr"] / trainer.optimizer.param_groups[0]["initial_lr"] for g in trainer.optimizer.param_groups]
    assert len(observed_ratios) >= 4
    assert all(np.allclose(r, init_ratios, atol=1e-12) for r in observed_ratios)
    assert not torch.equal(model.head.weight, before_head)
    assert not torch.equal(model.encoder.encoder.layer[0].attention.self.query.weight, before_l0)


def test_lora_attaches_query_value_freezes_base_encoder_and_matches_step0_logits(tmp_path, tiny2, source_ckpts):
    cfg = load_phase2_config()
    seq_model, tok, _ = build_phase2_model("seq", "SA", "ViSoBERT", 0, 10, cfg, source_ckpt_root=source_ckpts)
    adapter = LoRAModelAdapter(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=("query", "value"))
    lora_model, _, lora_meta = build_phase2_model(
        "seq", "SA", "ViSoBERT", 0, 10, cfg, source_ckpt_root=source_ckpts, model_adapter_fn=adapter
    )
    assert torch.equal(seq_model.head.weight, lora_model.head.weight)
    assert torch.equal(seq_model.head.bias, lora_model.head.bias)
    assert len(lora_model._lora_meta["replaced_modules"]) == 4  # 2 layers x (query, value)
    assert all(isinstance(lora_model.encoder.get_submodule(m), LoRALinear) for m in lora_model._lora_meta["replaced_modules"])
    assert 0 < lora_meta["trainable_params"] < lora_meta["total_params"]

    seq_model.eval()
    lora_model.eval()
    batch = tok(TRAIN[:2], padding=True, return_tensors="pt")
    with torch.no_grad():
        torch.testing.assert_close(lora_model(**batch).logits, seq_model(**batch).logits, rtol=0, atol=0)

    frozen_before = {
        name: param.detach().clone()
        for name, param in lora_model.encoder.named_parameters()
        if not (name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight"))
    }
    trainable_before = {name: param.detach().clone() for name, param in lora_model.named_parameters() if param.requires_grad}

    settings = {**cfg["training"], "precision": "fp32", "lr": 3e-3, "epochs": 2, "batch_size": 2, "gradient_accumulation_steps": 1}
    trainer = Phase2Trainer(lora_model, tok, "neuesc", 3, 0, settings, checkpoint_saver=save_lora_checkpoint)
    trainer.fit(TRAIN, LABELS, TRAIN, LABELS, tmp_path / "lora-fit")

    for name, before in frozen_before.items():
        actual = dict(lora_model.encoder.named_parameters())[name]
        assert not actual.requires_grad
        assert torch.equal(actual, before), f"Frozen weight mutated: {name}"

    trainable_after = dict(lora_model.named_parameters())
    assert any(not torch.equal(trainable_after[n], trainable_before[n]) for n in trainable_before if ".lora_B." in n)
    assert not torch.equal(lora_model.head.weight, trainable_before["head.weight"])


def test_lora_checkpoint_save_and_reload_reproduces_predictions(tmp_path, tiny2, source_ckpts):
    cfg = load_phase2_config()
    adapter = LoRAModelAdapter(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=("query", "value"))
    model, tok, _ = build_phase2_model(
        "seq", "SA", "ViSoBERT", 0, 10, cfg, source_ckpt_root=source_ckpts, model_adapter_fn=adapter
    )
    settings = {**cfg["training"], "precision": "fp32", "lr": 3e-3, "epochs": 2, "batch_size": 2, "gradient_accumulation_steps": 1}
    trainer = Phase2Trainer(model, tok, "neuesc", 3, 0, settings, checkpoint_saver=save_lora_checkpoint)
    trainer.fit(TRAIN, LABELS, TRAIN, LABELS, tmp_path / "work")
    expected_probs = trainer.predict(TRAIN)

    ckpt_dir = tmp_path / "adapter_ckpt"
    saved = save_lora_checkpoint(trainer.model, tok, ckpt_dir)
    assert set(saved) == {"adapter_config", "adapter_weights", "head_path"}
    assert (ckpt_dir / "adapter_config.json").is_file()
    assert (ckpt_dir / "lora_adapter.pt").is_file()
    assert (ckpt_dir / "head.pt").is_file()

    src_encoder_dir = source_ckpts / "ViSoBERT_Stage1-base-bf16_s0_lr2e-05" / "encoder"
    reloaded, reload_tok = load_lora_checkpoint(src_encoder_dir, ckpt_dir, dropout=0.1, device="cpu")
    eval_trainer = Phase2Trainer(reloaded, reload_tok, "neuesc", 3, 0, settings)
    actual_probs = eval_trainer.predict(TRAIN)
    np.testing.assert_allclose(actual_probs, expected_probs, atol=1e-6, rtol=0)


def test_llrd_and_lora_mid_training_resume_equivalence(tmp_path, tiny2, source_ckpts):
    cfg = load_phase2_config()
    base_settings = {**cfg["training"], "precision": "fp32", "epochs": 2, "batch_size": 2, "gradient_accumulation_steps": 1}

    for kind in ("llrd", "lora"):
        if kind == "llrd":
            def make_tr(work_lr=2e-3):
                m, tok, _ = build_phase2_model("seq", "SA", "ViSoBERT", 0, 10, cfg, source_ckpt_root=source_ckpts)
                return Phase2Trainer(m, tok, "neuesc", 3, 0, {**base_settings, "lr": work_lr}, optimizer_builder=LLRDOptimizerBuilder(0.8))
        else:
            def make_tr(work_lr=3e-3):
                ad = LoRAModelAdapter(r=8, lora_alpha=16)
                m, tok, _ = build_phase2_model("seq", "SA", "ViSoBERT", 0, 10, cfg, source_ckpt_root=source_ckpts, model_adapter_fn=ad)
                return Phase2Trainer(m, tok, "neuesc", 3, 0, {**base_settings, "lr": work_lr}, checkpoint_saver=save_lora_checkpoint)

        baseline = make_tr()
        fit_full = baseline.fit(TRAIN, LABELS, TRAIN, LABELS, tmp_path / f"{kind}-full")
        expected = baseline.predict(TRAIN)

        interrupted = make_tr()
        orig_save = interrupted._save_resume
        def crash(state, path):
            orig_save(state, path)
            if state["step"] == 1:
                raise RuntimeError("mid-train stop")
        interrupted._save_resume = crash
        work = tmp_path / f"{kind}-resumed"
        with pytest.raises(RuntimeError, match="mid-train stop"):
            interrupted.fit(TRAIN, LABELS, TRAIN, LABELS, work)

        resumed = make_tr()
        fit_resumed = resumed.fit(TRAIN, LABELS, TRAIN, LABELS, work)
        assert fit_resumed["history"] == fit_full["history"]
        assert fit_resumed["best_step"] == fit_full["best_step"]
        np.testing.assert_allclose(resumed.predict(TRAIN), expected, atol=1e-6, rtol=0)


def test_cli_and_run_experiment_end_to_end_llrd_lora_and_skip(tmp_path, corpus, source_ckpts, monkeypatch):
    def cli_call(argv, res_dir, ckpt_dir):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "python",
                "--clean-dir", str(corpus[0]),
                "--subsets-dir", str(corpus[1]),
                "--results-dir", str(res_dir),
                "--ckpt-out-dir", str(ckpt_dir),
                "--source-ckpt-root", str(source_ckpts),
                "--allow-non-strict-precision",
                "--epochs-override", "1",
                "--max-examples", "4",
                *argv,
            ],
        )
        phase2_cli.main()

    sweep_res = tmp_path / "sweep_res"
    main_res = tmp_path / "main_res"
    ckpt_dir = tmp_path / "ckpts"

    # Sweep isolates test and resolves hooks via CLI.
    cli_call(["--direction", "SA", "--method", "seq-llrd-d0.8", "--fraction", "10", "--seed", "0", "--lr", "2e-5", "--run-mode", "sweep"], sweep_res, ckpt_dir)
    assert not list((sweep_res / "runs").glob("*/predictions_test.csv"))

    # Main LLRD + SKIP + LoRA r8 vs r16 run_id separation.
    cli_call(["--direction", "SA", "--method", "seq-llrd-d0.8", "--fraction", "10", "--seed", "0", "--lr", "2e-5", "--run-mode", "main", "--no-save-ckpt"], main_res, ckpt_dir)
    cli_call(["--direction", "SB", "--method", "seq-lora-r8", "--fraction", "10", "--seed", "0", "--lr", "3e-4", "--run-mode", "main"], main_res, ckpt_dir)
    cli_call(["--direction", "SB", "--method", "seq-lora-r16", "--fraction", "10", "--seed", "0", "--lr", "3e-4", "--run-mode", "main", "--no-save-ckpt"], main_res, ckpt_dir)

    runs = sorted((main_res / "runs").iterdir())
    assert len(runs) == 3
    lora_r8_dir = next(r for r in runs if "seq-lora-r8" in r.name)
    assert (lora_r8_dir / "predictions_test.csv").is_file()
    cost_r8 = json.loads((lora_r8_dir / "cost.json").read_text(encoding="utf-8"))
    assert 0 < cost_r8["trainable_params"] < cost_r8["total_params"]

    # Calling again triggers SKIP cleanly via CLI.
    cli_call(["--direction", "SB", "--method", "seq-lora-r8", "--fraction", "10", "--seed", "0", "--lr", "3e-4", "--run-mode", "main"], main_res, ckpt_dir)
    # Different epochs produces distinct run_id without overwriting.
    cfg = load_phase2_config()
    opts_r8 = phase2_cli.resolve_method_extension_options("seq-lora-r8", cfg)
    r_15 = run_phase2_experiment(
        clean_dir=corpus[0], subsets_dir=corpus[1], results_dir=main_res, ckpt_out_dir=ckpt_dir,
        source_ckpt_root=source_ckpts, direction="SB", method="seq-lora-r8", fraction=10, seed=0, lr=3e-4,
        run_mode="main", strict_precision_override=False, epochs_override=15, max_examples=4, no_save_ckpt=True, **opts_r8,
    )
    assert not r_15["skipped"] and len(list((main_res / "runs").iterdir())) == 4


def _populate_p1_selection(tmp_path, corpus, tiny2, source_ckpts):
    cfg = load_phase2_config()
    p1_res = tmp_path / "p1_sweep"
    ckpt = tmp_path / "p1_ckpt"
    for direction in ("SA", "SB"):
        for method in ("dft", "seq"):
            for lr in cfg["sweeps"][f"{method}_lr_grid"]:
                acc = 0.90 if (direction == "SA" and method == "seq" and lr == 2e-5) or (direction == "SB" and method == "seq" and lr == 3e-5) else 0.50
                run_phase2_experiment(
                    clean_dir=corpus[0], subsets_dir=corpus[1], results_dir=p1_res, ckpt_out_dir=ckpt,
                    pretrained_model_path=tiny2, source_ckpt_root=source_ckpts, direction=direction,
                    method=method, fraction=10, seed=0, lr=lr, run_mode="sweep",
                    trainer=_ScoreFakeTrainer(tiny2, direction, dev_acc=acc),
                )
    p1 = select_phase2_p1_lr(p1_res)
    assert p1["selected"]["ViSoBERT/SA/seq"]["lr"] == 2e-5
    assert p1["selected"]["ViSoBERT/SB/seq"]["lr"] == 3e-5
    return p1_res / "selection_p1_lr.json"


def _run_p2_sweep_grid(tmp_path, corpus, tiny2, source_ckpts, p1_path, *, extend_sa_lora=False):
    cfg = load_phase2_config()
    p1 = json.loads(Path(p1_path).read_text(encoding="utf-8"))
    sw_res = tmp_path / "p2_sweep"
    ckpt = tmp_path / "p2_ckpt"
    for direction in ("SA", "SB"):
        seq_lr = float(p1["selected"][f"ViSoBERT/{direction}/seq"]["lr"])
        for decay in cfg["sweeps"]["llrd"]["decay_grid"]:
            method = f"seq-llrd-d{decay:g}"
            opts = phase2_cli.resolve_method_extension_options(method, cfg)
            # Tie scores so smaller decay (0.8) must win.
            run_phase2_experiment(
                clean_dir=corpus[0], subsets_dir=corpus[1], results_dir=sw_res, ckpt_out_dir=ckpt,
                source_ckpt_root=source_ckpts, direction=direction, method=method, fraction=10, seed=0,
                lr=seq_lr, run_mode="sweep", trainer=_ScoreFakeTrainer(tiny2, direction, dev_acc=0.70), **opts,
            )
        for r in cfg["sweeps"]["lora"]["rank_grid"]:
            for lr in cfg["sweeps"]["lora"]["lr_grid"]:
                method = f"seq-lora-r{r}"
                opts = phase2_cli.resolve_method_extension_options(method, cfg)
                is_sa_win = extend_sa_lora and direction == "SA" and r == 16 and lr == 3e-4
                # For SA (non-extend tie test), tie lr=3e-4 r=8 and r=16 -> r=8 must win; for SB tie 1e-4 vs 3e-4 -> 1e-4 wins.
                if extend_sa_lora and direction == "SA":
                    acc = 0.85 if is_sa_win else 0.50
                    b_ep, es = (10.0, False) if is_sa_win else (3.0, True)
                else:
                    acc = 0.80 if (direction == "SA" and lr == 3e-4) or (direction == "SB" and lr in (1e-4, 3e-4) and r == 8) else 0.50
                    b_ep, es = (3.0, True)
                run_phase2_experiment(
                    clean_dir=corpus[0], subsets_dir=corpus[1], results_dir=sw_res, ckpt_out_dir=ckpt,
                    source_ckpt_root=source_ckpts, direction=direction, method=method, fraction=10, seed=0,
                    lr=lr, run_mode="sweep",
                    trainer=_ScoreFakeTrainer(tiny2, direction, best_epoch=b_ep, early_stopped=es, dev_acc=acc, trainable_subset=True),
                    **opts,
                )
    return sw_res, ckpt


def test_select_p2_hparams_tie_breakers_and_test_leakage_rejection(tmp_path, corpus, tiny2, source_ckpts):
    p1_path = _populate_p1_selection(tmp_path, corpus, tiny2, source_ckpts)
    sw_res, _ = _run_p2_sweep_grid(tmp_path, corpus, tiny2, source_ckpts, p1_path, extend_sa_lora=False)
    sel = select_phase2_p2_hparams(sw_res, p1_path)
    assert sel["status"] == "locked"
    assert sel["selected"]["ViSoBERT/SA/llrd"]["decay"] == 0.8
    assert sel["selected"]["ViSoBERT/SB/llrd"]["decay"] == 0.8
    assert sel["selected"]["ViSoBERT/SA/lora"]["method"] == "seq-lora-r8"  # tie at lr=3e-4 -> smaller r
    assert sel["selected"]["ViSoBERT/SB/lora"]["lr"] == 1e-4             # tie between 1e-4 and 3e-4 -> smaller lr
    assert sel["selected"]["ViSoBERT/SA/lora"]["epochs"] == 10 and not sel["selected"]["ViSoBERT/SA/lora"]["extended_to_15"]
    assert (sw_res / "selection_p2_hparams.json").is_file()
    assert (sw_res / "p2_hparam_selection.csv").is_file()

    # Reject missing grid row or test leakage.
    csv = sw_res / "phase2_runs.csv"
    orig = pd.read_csv(csv, keep_default_na=False)
    for bad in (orig.iloc[1:], orig.assign(split="test")):
        bad.to_csv(csv, index=False)
        with pytest.raises(ValueError):
            select_phase2_p2_hparams(sw_res, p1_path)
    orig.to_csv(csv, index=False)


def test_select_p2_lora_unconverged_extension_to_15_epochs(tmp_path, corpus, tiny2, source_ckpts):
    cfg = load_phase2_config()
    p1_path = _populate_p1_selection(tmp_path, corpus, tiny2, source_ckpts)
    sw_res, ckpt = _run_p2_sweep_grid(tmp_path, corpus, tiny2, source_ckpts, p1_path, extend_sa_lora=True)

    pending = select_phase2_p2_hparams(sw_res, p1_path, allow_pending_extension=True)
    assert pending["status"] == "pending_extension"
    assert len(pending["pending_extensions"]) == 1
    ext = pending["pending_extensions"][0]
    assert ext["direction"] == "SA" and ext["method"] == "seq-lora-r16" and ext["lr"] == 3e-4 and ext["epochs"] == 15

    with pytest.raises(ValueError, match="confirmation sweep"):
        select_phase2_p2_hparams(sw_res, p1_path, allow_pending_extension=False)

    # Execute the single 15-epoch confirmation sweep on dev seed 0.
    opts = phase2_cli.resolve_method_extension_options(ext["method"], cfg)
    run_phase2_experiment(
        clean_dir=corpus[0], subsets_dir=corpus[1], results_dir=sw_res, ckpt_out_dir=ckpt,
        source_ckpt_root=source_ckpts, direction="SA", method=ext["method"], fraction=10, seed=0,
        lr=ext["lr"], run_mode="sweep", epochs_override=15,
        trainer=_ScoreFakeTrainer(tiny2, "SA", best_epoch=12.0, early_stopped=True, dev_acc=0.95, trainable_subset=True),
        **opts,
    )
    locked = select_phase2_p2_hparams(sw_res, p1_path, allow_pending_extension=False)
    assert locked["status"] == "locked"
    sa_lora = locked["selected"]["ViSoBERT/SA/lora"]
    assert sa_lora["epochs"] == 15 and sa_lora["extended_to_15"] is True
    assert sa_lora["ep10_dev_selection_score"] < sa_lora["dev_selection_score"]

    # Lock validation allows fraction=100 at epochs_override=15, rejects epochs=10.
    lock_file = sw_res / "selection_p2_hparams.json"
    validate_p2_selection_lock(
        lock_file, cfg=cfg, backbone="ViSoBERT", direction="SA", method="seq-lora-r16", lr=3e-4,
        epochs_override=15, clean_dir=corpus[0], subsets_dir=corpus[1], fraction=100, seed=0,
    )
    with pytest.raises(ValueError, match="epochs mismatch"):
        validate_p2_selection_lock(
            lock_file, cfg=cfg, backbone="ViSoBERT", direction="SA", method="seq-lora-r16", lr=3e-4,
            epochs_override=None, clean_dir=corpus[0], subsets_dir=corpus[1], fraction=100, seed=0,
        )


def test_frozen_repo_and_task05_core_invariants_preserved(offline_cpu):
    assert _protected_hashes() == offline_cpu
