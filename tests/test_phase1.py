"""CPU-only unit tests for VCL-FPFT Phase 1 fixes and runner (no network/MedMNIST)."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import VCL_FPFT as vcl  # noqa: E402
import run_vcl_fpft as runner  # noqa: E402


class _SyntheticBaseModel(nn.Module):
    """Minimal backbone stub with .features containing Conv2d + BatchNorm2d (1280 ch)."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Sequential(nn.Conv2d(in_channels, 1280, kernel_size=3, padding=1, bias=False)),
            nn.BatchNorm2d(1280),
            nn.ReLU(inplace=True),
        )


# ---------------------------------------------------------------------------
# (a) MobileNetAttentionEmbedder BN freezing
# ---------------------------------------------------------------------------
def test_fix_bn_keeps_bn_in_eval_and_freezes_running_stats():
    torch.manual_seed(0)
    embedder = vcl.MobileNetAttentionEmbedder(
        embed_dim=32,
        backbone_trainable=True,
        in_channels=3,
        fix_bn=True,
        base_model=_SyntheticBaseModel(3),
    )
    embedder.train()

    bn_modules = [m for m in embedder.features.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(bn_modules) > 0
    assert all(not m.training for m in bn_modules)

    init_means = [m.running_mean.clone() for m in bn_modules]
    init_vars = [m.running_var.clone() for m in bn_modules]

    x = torch.randn(4, 3, 8, 8) * 5.0 + 3.0
    _ = embedder(x)

    for m, mean0, var0 in zip(bn_modules, init_means, init_vars):
        assert torch.allclose(m.running_mean, mean0)
        assert torch.allclose(m.running_var, var0)


def test_original_bn_unfreezes_on_train_and_mutates_running_stats():
    torch.manual_seed(0)
    embedder = vcl.MobileNetAttentionEmbedder(
        embed_dim=32,
        backbone_trainable=True,
        in_channels=3,
        fix_bn=False,
        base_model=_SyntheticBaseModel(3),
    )
    embedder.train()

    bn_modules = [m for m in embedder.features.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(bn_modules) > 0
    assert all(m.training for m in bn_modules)

    init_means = [m.running_mean.clone() for m in bn_modules]
    x = torch.randn(4, 3, 8, 8) * 5.0 + 3.0
    _ = embedder(x)

    assert any(not torch.allclose(m.running_mean, mean0) for m, mean0 in zip(bn_modules, init_means))


# ---------------------------------------------------------------------------
# (b) DirichletPartitioner
# ---------------------------------------------------------------------------
def test_fixed_dirichlet_partitioner_disjoint_complete_and_min_size():
    rng = np.random.default_rng(123)
    labels = rng.integers(0, 8, size=500)
    num_clients = 5
    min_size = 30

    part = vcl.DirichletPartitioner(
        labels=labels,
        num_partitions=num_clients,
        alpha=0.3,
        min_size=min_size,
        seed=42,
        fix_dirichlet=True,
    )
    partitions = [part.load_partition(cid) for cid in range(num_clients)]

    for p in partitions:
        assert len(p) >= min_size

    all_indices = [idx for p in partitions for idx in p]
    assert len(all_indices) == len(labels)
    assert len(set(all_indices)) == len(labels)
    assert set(all_indices) == set(range(len(labels)))


def test_fixed_dirichlet_partitioner_raises_after_max_retries():
    labels = np.array([0] * 10 + [1] * 10)
    with pytest.raises(RuntimeError, match="failed to satisfy min_size"):
        vcl.DirichletPartitioner(
            labels=labels,
            num_partitions=5,
            alpha=0.01,
            min_size=4,
            seed=0,
            fix_dirichlet=True,
            max_retries=2,
        )


# ---------------------------------------------------------------------------
# (c) Class-IL vs Task-IL evaluation and Section 4 metrics
# ---------------------------------------------------------------------------
class _IdentityBackbone(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _FixedLogitHead(nn.Module):
    """Returns input x directly as logits (so we control exact per-class logits)."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.num_classes = num_classes

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z


def test_class_il_vs_task_il_logit_masking():
    # 4 classes: task 0 = [0, 1], task 1 = [2, 3].
    # For samples of class 0: logit[0]=1.0, logit[1]=0.0, logit[2]=5.0 (distractor in task 1), logit[3]=0.0
    # Note: eval_class_il_on_subset normalizes backbone output, which preserves ordering of logits.
    backbone = _IdentityBackbone()
    head = _FixedLogitHead(num_classes=4)

    x = torch.tensor([
        [1.0, 0.0, 5.0, 0.0],  # true class 0, but class 2 has highest logit
        [0.0, 2.0, 0.0, 0.0],  # true class 1, class 1 is highest
    ])
    y = torch.tensor([0, 1])
    ds = TensorDataset(x, y)

    # Task-IL masks logits to task_splits[0] = [0, 1] -> ignores class 2 -> 100%
    acc_til = vcl.eval_class_il_on_subset(
        backbone, head, ds, eval_class_ids=[0, 1], logit_class_ids=[0, 1], device="cpu"
    )
    # Class-IL masks logits to seen_classes = [0, 1, 2, 3] -> picks class 2 for sample 0 -> 50%
    acc_cil = vcl.eval_class_il_on_subset(
        backbone, head, ds, eval_class_ids=[0, 1], logit_class_ids=[0, 1, 2, 3], device="cpu"
    )

    assert acc_til == pytest.approx(100.0)
    assert acc_cil == pytest.approx(50.0)


def test_compute_cl_metrics_matches_section_4():
    # 3 tasks:
    # A = [[90,  0,  0],
    #      [85, 80,  0],
    #      [80, 70, 95]]
    acc_matrix = np.array([
        [90.0, 0.0, 0.0],
        [85.0, 80.0, 0.0],
        [80.0, 70.0, 95.0],
    ], dtype=np.float32)

    metrics = vcl.compute_cl_metrics(acc_matrix)
    # AvgAcc = mean(80, 70, 95) = 81.6667
    assert metrics["avg_acc"] == pytest.approx((80.0 + 70.0 + 95.0) / 3.0)
    # Task 0 forgetting = max(90, 85) - 80 = 10
    # Task 1 forgetting = max(0, 80) - 70 = 10
    assert metrics["per_task_forgetting"] == pytest.approx([10.0, 10.0])
    assert metrics["avg_forgetting"] == pytest.approx(10.0)


def test_class_il_mask_accepts_float16_logits():
    logits = torch.tensor([[-3.0, 5.0, -2.0]], dtype=torch.float16)

    masked = vcl.mask_logits_to_classes(logits, [0, 2])

    assert masked.dtype == logits.dtype
    assert torch.equal(masked[:, [0, 2]], logits[:, [0, 2]])
    assert masked.argmax(dim=1).item() == 2


# ---------------------------------------------------------------------------
# (d) KD-seen-only
# ---------------------------------------------------------------------------
def test_kd_seen_only_ignores_unseen_logits_and_differs_from_full_kd():
    torch.manual_seed(7)
    student = torch.randn(8, 6, requires_grad=True)
    teacher = torch.randn(8, 6)
    seen_classes = [0, 1, 2]

    # Modify unseen classes [3, 4, 5] strongly
    teacher_perturbed = teacher.clone()
    teacher_perturbed[:, 3:] += 10.0

    kd_seen_1 = vcl.compute_replay_kd_loss(student, teacher, seen_classes, T=2.0, kd_seen_only=True)
    kd_seen_2 = vcl.compute_replay_kd_loss(student, teacher_perturbed, seen_classes, T=2.0, kd_seen_only=True)
    assert torch.allclose(kd_seen_1, kd_seen_2)

    kd_full_1 = vcl.compute_replay_kd_loss(student, teacher, seen_classes, T=2.0, kd_seen_only=False)
    kd_full_2 = vcl.compute_replay_kd_loss(student, teacher_perturbed, seen_classes, T=2.0, kd_seen_only=False)
    assert not torch.allclose(kd_full_1, kd_full_2)
    assert not torch.allclose(kd_seen_1, kd_full_1)


# ---------------------------------------------------------------------------
# (e) Presets, CLI overrides, and 5-seed runner + aggregator
# ---------------------------------------------------------------------------
def test_presets_and_cli_overrides():
    parser = runner.build_parser()

    args_orig = parser.parse_args(["--preset", "original"])
    cfg_orig = runner.build_config_from_args(args_orig)
    assert cfg_orig.fix_bn is False
    assert cfg_orig.fix_dirichlet is False
    assert cfg_orig.kd_seen_only is False
    assert cfg_orig.per_class_synth == 20000

    args_fixed = parser.parse_args(["--preset", "fixed"])
    cfg_fixed = runner.build_config_from_args(args_fixed)
    assert cfg_fixed.fix_bn is True
    assert cfg_fixed.fix_dirichlet is True
    assert cfg_fixed.kd_seen_only is True
    assert cfg_fixed.per_class_synth == 2000

    # Individual override on top of preset + debug
    args_over = parser.parse_args([
        "--preset", "fixed",
        "--no-fix-bn",
        "--per-class-synth", "500",
        "--debug",
    ])
    cfg_over = runner.build_config_from_args(args_over)
    assert cfg_over.fix_bn is False
    assert cfg_over.fix_dirichlet is True
    assert cfg_over.kd_seen_only is True
    assert cfg_over.epochs_emb == 2
    assert cfg_over.head_epochs == 2
    assert cfg_over.per_class_synth == 100  # capped in debug mode


def test_five_seed_runner_aggregation_and_resume(tmp_path):
    seeds = [42, 43, 44, 45, 46]
    calls = []

    def fake_runner(cfg: vcl.VCLConfig):
        calls.append(cfg.seed)
        offset = float(cfg.seed - 42)
        return {
            "seed": cfg.seed,
            "preset": cfg.preset,
            "config": cfg.to_dict(),
            "one_shot_test_acc": 80.0 + offset,
            "overall_test_acc": 78.0 + offset,
            "class_il": {"avg_acc": 75.0 + offset, "avg_forgetting": 1.0 + 0.5 * offset},
            "task_il": {"avg_acc": 90.0 + offset, "avg_forgetting": 0.2 * offset},
        }

    parser = runner.build_parser()
    args = parser.parse_args([
        "--preset", "fixed",
        "--seeds", *map(str, seeds),
        "--output-dir", str(tmp_path),
    ])
    summary = runner.run_seeds(args, runner_fn=fake_runner)

    assert calls == seeds
    for s in seeds:
        assert (tmp_path / f"seed_{s}.json").exists()
        assert (tmp_path / f"seed_{s}.csv").exists()
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "summary.csv").exists()

    # Check mean and sample std (values are [0, 1, 2, 3, 4] + base -> mean = base + 2, std = sqrt(2.5))
    expected_std = float(np.std([0, 1, 2, 3, 4], ddof=1))
    assert summary["metrics"]["class_il_avg_acc"]["mean"] == pytest.approx(77.0)
    assert summary["metrics"]["class_il_avg_acc"]["std"] == pytest.approx(expected_std)
    assert summary["metrics"]["task_il_avg_acc"]["mean"] == pytest.approx(92.0)

    # Verify summary.csv content
    with (tmp_path / "summary.csv").open("r", encoding="utf-8") as f:
        rows = {r["metric"]: r for r in csv.DictReader(f)}
    assert float(rows["class_il_avg_acc"]["mean"]) == pytest.approx(77.0)
    assert int(rows["class_il_avg_acc"]["n_seeds"]) == 5

    # Verify resume skips already-completed seeds
    calls.clear()
    summary_resumed = runner.run_seeds(args, runner_fn=fake_runner)
    assert calls == []
    assert summary_resumed["metrics"]["class_il_avg_acc"]["mean"] == pytest.approx(77.0)


@pytest.mark.parametrize("preset", ["fixed", "original"])
def test_debug_cli_end_to_end_synthetic_bloodmnist(tmp_path, monkeypatch, preset):
    """Execute run_vcl_fpft.py --debug end-to-end on synthetic 8-class BloodMNIST-shaped data."""
    rng = np.random.default_rng(99)
    probs = np.array([0.07, 0.18, 0.09, 0.17, 0.07, 0.08, 0.19, 0.15])
    probs = probs / probs.sum()

    def _make_ds(n_samples: int):
        y = rng.choice(8, size=n_samples, p=probs)
        x = torch.randn(n_samples, 3, 8, 8)
        return TensorDataset(x, torch.tensor(y, dtype=torch.long)), y

    tr_ds, y_tr = _make_ds(600)
    va_ds, _ = _make_ds(160)
    te_ds, _ = _make_ds(240)

    class _PatchedEmbedder(vcl.MobileNetAttentionEmbedder):
        def __init__(self, embed_dim=128, backbone_trainable=True, in_channels=3,
                     fix_bn=False, base_model=None, pretrained=True):
            super().__init__(
                embed_dim=embed_dim,
                backbone_trainable=backbone_trainable,
                in_channels=in_channels,
                fix_bn=fix_bn,
                base_model=_SyntheticBaseModel(in_channels),
                pretrained=False,
            )

    monkeypatch.setattr(
        vcl,
        "build_medmnist",
        lambda name, data_root="./data": (tr_ds, va_ds, te_ds, y_tr, 3, 8),
    )
    monkeypatch.setattr(vcl, "MobileNetAttentionEmbedder", _PatchedEmbedder)

    out_dir = tmp_path / preset
    summary = runner.main([
        "--preset", preset,
        "--dataset", "bloodmnist",
        "--partition-mode", "dirichlet",
        "--alpha", "0.3",
        "--num-tasks", "4",
        "--seeds", "42",
        "--debug",
        "--no-resume",
        "--output-dir", str(out_dir),
    ])

    assert summary["preset"] == preset
    assert (out_dir / "seed_42.json").exists()
    assert (out_dir / "summary.json").exists()
    assert "class_il_avg_acc" in summary["metrics"]
    assert "task_il_avg_acc" in summary["metrics"]


def test_amp_and_num_workers_cli_and_cpu_noop(tmp_path, monkeypatch):
    """Verify --amp/--no-amp and --num-workers CLI parsing, safe CPU no-op, and JSON recording."""
    parser = runner.build_parser()

    args_default = parser.parse_args(["--preset", "fixed"])
    cfg_default = runner.build_config_from_args(args_default)
    assert cfg_default.use_amp is False
    assert cfg_default.num_workers == 0

    args_amp = parser.parse_args(["--preset", "fixed", "--amp", "--num-workers", "2"])
    cfg_amp = runner.build_config_from_args(args_amp)
    assert cfg_amp.use_amp is True
    assert cfg_amp.num_workers == 2

    # Verify --amp runs cleanly on CPU (safe no-op to FP32) and records use_amp/num_workers in JSON
    rng = np.random.default_rng(7)
    y = rng.integers(0, 4, size=80)
    ds = TensorDataset(torch.randn(80, 3, 8, 8), torch.tensor(y, dtype=torch.long))

    class _PatchedEmbedder(vcl.MobileNetAttentionEmbedder):
        def __init__(self, embed_dim=128, backbone_trainable=True, in_channels=3,
                     fix_bn=False, base_model=None, pretrained=True):
            super().__init__(
                embed_dim=embed_dim,
                backbone_trainable=backbone_trainable,
                in_channels=in_channels,
                fix_bn=fix_bn,
                base_model=_SyntheticBaseModel(in_channels),
                pretrained=False,
            )

    monkeypatch.setattr(
        vcl,
        "build_medmnist",
        lambda name, data_root="./data": (ds, ds, ds, y, 3, 4),
    )
    monkeypatch.setattr(vcl, "MobileNetAttentionEmbedder", _PatchedEmbedder)

    out_dir = tmp_path / "amp_cpu"
    runner.main([
        "--preset", "fixed",
        "--dataset", "bloodmnist",
        "--partition-mode", "iid_uniform",
        "--num-clients", "2",
        "--num-tasks", "2",
        "--seeds", "42",
        "--amp",
        "--num-workers", "0",
        "--debug",
        "--no-resume",
        "--output-dir", str(out_dir),
    ])

    seed_data = json.loads((out_dir / "seed_42.json").read_text(encoding="utf-8"))
    assert seed_data["config"]["use_amp"] is True
    assert seed_data["config"]["num_workers"] == 0

