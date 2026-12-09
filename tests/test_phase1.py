"""CPU-only tests for VCL-FPFT Phase 1 using synthetic data."""

import csv
import hashlib
import json
import math
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

import medmnist
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_PATH = "run_vcl_fpft.py"
MANIFEST_PATH = "requirements-colab.txt"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import VCL_FPFT as vcl  # noqa: E402
import run_vcl_fpft as runner  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_masked_logits_preserve_global_classes_and_train_with_finite_ce(dtype, monkeypatch):
    allowed = [0, 3, 5]
    excluded = [1, 2, 4]
    logits = torch.tensor([
        [-3, 100, 200, -1, 150, -2],
        [-1, 200, 100, -2, 150, -3],
        [-2, 150, 100, -3, 200, -1],
    ], dtype=dtype)
    masked = vcl.mask_logits_to_classes(logits, allowed)

    assert (masked.shape, masked.dtype, masked.device) == (logits.shape, dtype, logits.device)
    assert torch.equal(masked[:, allowed], logits[:, allowed])
    assert torch.isneginf(masked[:, excluded]).all()
    assert masked.argmax(dim=1).tolist() == [3, 0, 5]

    # Even the lowest finite logit of each dtype must outrank an excluded class.
    extreme = logits.clone()
    extreme[:, allowed] = torch.finfo(dtype).min
    single = vcl.mask_logits_to_classes(extreme, [5])
    assert torch.equal(single[:, 5], extreme[:, 5])
    assert single.argmax(dim=1).tolist() == [5, 5, 5]
    assert torch.equal(vcl.mask_logits_to_classes(logits, list(range(6))), logits)

    # Feed masked logits into the real local training CE call. Keep optimizer
    # parameters in FP32 and cast the output, as with mixed-precision training.
    classifier = nn.Embedding.from_pretrained(logits.float(), freeze=False)
    classifier.register_forward_hook(
        lambda _, args, output: vcl.mask_logits_to_classes(output.to(dtype), allowed)
    )
    targets = torch.tensor([0, 3, 5])
    batch = (torch.arange(3), targets)
    loss_calls = []
    cross_entropy = torch.nn.functional.cross_entropy

    def record_cross_entropy(output, target):
        assert output.dtype == dtype
        assert torch.equal(target, targets)
        loss = cross_entropy(output, target)
        assert loss.isfinite()
        loss_calls.append(loss.item())
        return loss

    monkeypatch.setattr(vcl.F, "cross_entropy", record_cross_entropy)
    vcl.train_embedder_ce(nn.Identity(), classifier, [batch], [batch], epochs=1, device="cpu")

    expected = cross_entropy(logits[:, allowed].float(), torch.tensor([0, 1, 2]))
    assert len(loss_calls) == 2
    assert loss_calls[0] == pytest.approx(expected.item(), rel=0.02)
    grad = classifier.weight.grad
    assert grad.isfinite().all()
    assert torch.count_nonzero(grad[:, excluded]) == 0
    assert torch.count_nonzero(grad[:, allowed]) > 0
    print(f"mask dtype={dtype}, train CE={loss_calls[0]:.6f}, finite gradients")


@pytest.mark.parametrize("class_ids", [[], [-1], [0, 6], [0, 1, 2, 3, 4, 5, 6]])
def test_mask_rejects_invalid_class_ids(class_ids):
    with pytest.raises(ValueError, match="class_ids"):
        vcl.mask_logits_to_classes(torch.empty(0, 6), class_ids)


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


def write_synthetic_medmnist(root, name, level=None):
    info = medmnist.INFO[name]
    rng = np.random.default_rng(99)
    arrays = {}
    n_samples = {}
    for split, repeats in [("train", 8), ("val", 2), ("test", 2)]:
        labels = np.repeat(np.arange(len(info["label"])), repeats).reshape(-1, 1)
        rng.shuffle(labels)
        shape = (len(labels), 28, 28)
        if info["n_channels"] == 3:
            shape += (3,)
        images = rng.integers(0, 256, size=shape, dtype=np.uint8)
        if level is not None:
            images[:] = level
        arrays[f"{split}_images"] = images
        arrays[f"{split}_labels"] = labels
        n_samples[split] = len(labels)
    root.mkdir()
    path = root / f"{name}.npz"
    np.savez(path, **arrays)
    # MedMNIST's real download method reuses local archives with a matching digest.
    return {"MD5": hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest(),
            "n_samples": n_samples}


@pytest.mark.parametrize(("name", "level"), [("tissuemnist", 64), ("bloodmnist", (0, 128, 255))])
def test_medmnist_transform_pickle_and_spawn_loader(tmp_path, monkeypatch, name, level):
    data_root = tmp_path / "data"
    metadata = write_synthetic_medmnist(data_root, name, level)
    monkeypatch.setitem(medmnist.INFO, name, {**medmnist.INFO[name], **metadata})
    train, val, _, _, _, _ = vcl.build_medmnist(name, str(data_root))
    transform = pickle.loads(pickle.dumps(train.transform))
    levels = torch.as_tensor(level, dtype=torch.float32).expand(3)
    expected = (levels / 255 - 0.5) / 0.5
    expected_image = expected[:, None, None].expand(3, 224, 224)

    image = transform(Image.fromarray(train.imgs[0]))
    assert image.dtype == torch.float32
    torch.testing.assert_close(image, expected_image)
    torch.testing.assert_close(train[0][0], expected_image)

    for workers in (0, 2):
        _, loader = vcl.make_client_loaders(
            train, val, [0, 1], [0, 1], batch_size=2, num_workers=workers, pin_memory=False,
        )
        if workers:
            loader.multiprocessing_context = "spawn"
            loader.timeout = 60
        batches = list(loader)
        [(images, labels)] = batches
        assert images.shape == (2, 3, 224, 224)
        assert images.dtype == torch.float32
        assert labels.flatten().tolist() == val.labels[:2, 0].tolist()
        torch.testing.assert_close(images, expected_image.expand_as(images))
        method = loader.multiprocessing_context.get_start_method() if workers else "in-process"
        assert method == ("spawn" if workers else "in-process")
        print(f"{name}: workers={loader.num_workers} method={method} batch_shape={tuple(images.shape)}")


@pytest.mark.parametrize(("preset", "fixed"), [("original", False), ("fixed", True)])
def test_real_cli_subprocess_with_bloodmnist_fixture(tmp_path, preset, fixed):
    data_root = tmp_path / "data"
    metadata = write_synthetic_medmnist(data_root, "bloodmnist")
    # Only the fixture metadata and weight initialization differ from the real
    # dataset/backbone wiring. Reject network access from the subprocess.
    (tmp_path / "sitecustomize.py").write_text(
        f"""
import socket
import torch
import medmnist
import torchvision.models

def deny_network(*args, **kwargs):
    raise AssertionError("Network access attempted in a synthetic fixture")

def mobilenet_without_download(*, weights):
    return original_mobilenet(weights=None)

socket.create_connection = deny_network
torch.set_num_threads(2)
torch.cuda.is_available = lambda: False
torch.backends.mps.is_available = lambda: False
medmnist.INFO["bloodmnist"].update({metadata!r})
original_mobilenet = torchvision.models.mobilenet_v2
torchvision.models.mobilenet_v2 = mobilenet_without_download
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / preset
    assert not out_dir.exists()
    command = [
        sys.executable, RUNNER_PATH,
        "--dataset", "bloodmnist", "--data-root", str(data_root),
        "--preset", preset, "--seeds", "42", "--debug", "--no-resume",
        "--num-clients", "2", "--num-tasks", "4", "--partition-mode", "dirichlet", "--alpha", "0.3",
        "--epochs-emb", "1", "--head-epochs", "1", "--batch-size", "8",
        "--output-dir", str(out_dir),
    ]
    # The debug cap is 100 for both presets. Use an explicit smaller fixed-run
    # value to check the CLI override alongside the three effective preset flags.
    if fixed:
        command += ["--per-class-synth", "50"]
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONNOUSERSITE": "1"}
    result = subprocess.run(
        command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=180, check=False,
    )
    print(f"cwd={REPO_ROOT} command={subprocess.list2cmdline(command)} exit={result.returncode}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Error in sitecustomize" not in result.stderr
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    seed = json.loads((out_dir / "seed_42.json").read_text(encoding="utf-8"))
    assert summary.keys() == {"seeds", "preset", "dataset", "debug", "metrics"}
    assert (summary["seeds"], summary["preset"], summary["dataset"], summary["debug"]) == (
        [42], preset, "bloodmnist", True,
    )
    assert (seed["seed"], seed["preset"]) == (42, preset)
    config = seed["config"]
    assert (config["dataset"], config["seed"], config["preset"], config["debug"]) == (
        "bloodmnist", 42, preset, True,
    )
    flags = {flag: config[flag] for flag in ("fix_bn", "fix_dirichlet", "kd_seen_only", "per_class_synth")}
    assert flags == dict(fix_bn=fixed, fix_dirichlet=fixed, kd_seen_only=fixed,
                         per_class_synth=50 if fixed else 100)
    assert summary["metrics"].keys() == {
        "one_shot_test_acc", "overall_test_acc", "class_il_avg_acc", "class_il_avg_forgetting",
        "task_il_avg_acc", "task_il_avg_forgetting", "duration_sec",
    }
    for stats in summary["metrics"].values():
        assert stats.keys() == {"mean", "std", "min", "max", "n_seeds"}
        assert all(math.isfinite(value) for value in stats.values())
        assert stats["n_seeds"] == 1
    print(f"effective flags={flags} summary={json.dumps(summary, sort_keys=True)}")


def test_colab_manifest_has_only_additive_requirements():
    requirements = {}
    for line in (REPO_ROOT / MANIFEST_PATH).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        requirement = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9_.-]*)\s*>=\s*(\d+(?:\.\d+)+)", line)
        assert requirement is not None, line
        name, version = requirement.groups()
        name = re.sub(r"[-_.]+", "-", name).lower()
        assert name not in requirements, name
        requirements[name] = version
    assert requirements == {
        "pyro-ppl": "1.9.1", "medmnist": "3.0.2", "scikit-learn": "1.5.0",
        "tqdm": "4.66.0", "matplotlib": "3.8.0",
    }


def test_public_private_source_and_cli_equivalence(tmp_path):
    public = REPO_ROOT if RUNNER_PATH == "run_vcl_fpft.py" else REPO_ROOT.parent / "one-shot-FL-VCL"
    private = REPO_ROOT if RUNNER_PATH == "scripts/run_vcl_fpft.py" else REPO_ROOT.parent / "research-codebase"
    if not public.is_dir() or not private.is_dir():
        pytest.skip("Public and private VCL-FPFT checkouts are required for cross-repo verification")
    assert (public / "requirements-colab.txt").read_bytes() == (private / "requirements.txt").read_bytes()
    assert (public / "VCL_FPFT.py").read_bytes() == (private / "src/vcl_fpft/VCL_FPFT.py").read_bytes()
    public_runner = (public / "run_vcl_fpft.py").read_bytes()
    private_runner = (private / "scripts/run_vcl_fpft.py").read_bytes()
    # The private runner only adds sys, resolves src relative to its own path,
    # and imports the same entry points from the vcl_fpft package.
    assert public_runner.count(b"import json\n") == 1
    public_import = b"from VCL_FPFT import VCLConfig, main as run_single_vcl"
    assert public_runner.count(public_import) == 1
    assert private_runner == public_runner.replace(
        b"import json\n", b"import json\nimport sys\n",
    ).replace(
        public_import,
        b"sys.path.insert(0, str(Path(__file__).resolve().parents[1] / \"src\"))\n"
        b"from vcl_fpft.VCL_FPFT import VCLConfig, main as run_single_vcl  # noqa: E402",
    )

    probe = """
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("runner", sys.argv[1])
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
parser = runner.build_parser()
cases = [
    [],
    ["--preset", "original"],
    ["--preset", "fixed"],
    ["--preset", "original", "--amp", "--num-workers", "2", "--debug", "--fix-bn"],
    ["--preset", "fixed", "--no-amp", "--num-workers", "0", "--no-kd-seen-only"],
]
configuration = [
    [vars(args), runner.build_config_from_args(args).to_dict()]
    for args in map(parser.parse_args, cases)
]
out_dir = Path(sys.argv[2])
def fixture_result(cfg):
    return {
        "seed": cfg.seed, "preset": cfg.preset, "config": cfg.to_dict(),
        "one_shot_test_acc": 1, "overall_test_acc": 2,
        "class_il": {"avg_acc": 3, "avg_forgetting": 4},
        "task_il": {"avg_acc": 5, "avg_forgetting": 6},
    }
runner.run_seeds(parser.parse_args(["--seeds", "42", "--output-dir", str(out_dir)]),
                 runner_fn=fixture_result)
summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
summary["metrics"]["duration_sec"] = sorted(summary["metrics"]["duration_sec"])
print(json.dumps([configuration, summary]))
"""
    env = {key: value for key, value in os.environ.items() if key.upper() != "PYTHONPATH"}
    observed = []
    for root, script, out_dir in (
        (public, "run_vcl_fpft.py", tmp_path / "public"),
        (private, "scripts/run_vcl_fpft.py", tmp_path / "private"),
    ):
        result = subprocess.run(
            [sys.executable, "-c", probe, script, str(out_dir)], cwd=root, env=env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        observed.append(json.loads(result.stdout.splitlines()[-1]))
    assert observed[0] == observed[1]
