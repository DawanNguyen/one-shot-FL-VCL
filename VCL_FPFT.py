import json
import math
import os
import random
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset, WeightedRandomSampler
from tqdm import tqdm

try:
    from torchvision import transforms as T
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
except ImportError:  # pragma: no cover - allows CPU-only unit tests without torchvision
    T = None
    mobilenet_v2 = None
    MobileNet_V2_Weights = None

# =========================================================
# Config
# =========================================================
DATASET = "tissuemnist"
NUM_CLIENTS = 5
ALPHA = 0.6
NUM_ROUNDS = 1

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
PIN = (DEVICE == "cuda")

EMBED_DIM = 256

BATCH_SIZE = 128
N_WORKERS = 0

# Local embedding training (per client) - now CE-based
# EPOCHS_EMB = 8
EPOCHS_EMB = 50
# LR_EMB = 3e-4
LR_EMB = 1e-4
BACKBONE_TRAINABLE = True  # if False, only train last layer + classifier

# Partitioning mode
PARTITION_MODE = "iid_uniform" # {"iid_uniform", "iid_stratified", "dirichlet"}
PRINT_KL = True

# Gaussian modelling mode
FIT_MODE = "moments_full"

# Pyro VI
NUM_SVI_STEPS = 800
SVI_LR = 1e-3

# Full covariance
# RIDGE = 1e-3
RIDGE=1e-3
# SHRINK = 0.20
SHRINK=0.1
# USE_TIED_COV = False
USE_TIED_COV=True

# Synthetic generation + prior
# PER_CLASS_SYNTH = 8000
PER_CLASS_SYNTH =20000
# PRIOR_MIX_BETA = 0.1
PRIOR_MIX_BETA=0.5
PRIOR_CAP = 0.25
PRIOR_FLOOR = 0.05

# Head training (one-shot + continual)
# HEAD_LR = 1e-3
HEAD_LR=5e-4
HEAD_WD = 1e-4
# HEAD_EPOCHS = 30
HEAD_EPOCHS=100
HEAD_BIAS = True
LABEL_SMOOTH = 0.0

# Classifier type for the head
USE_COSINE_HEAD = False
# COS_S = 14.0
COS_S = 10.0

# Continual evaluation
USE_CONTINUAL_FED = True
NUM_TASKS = 4

# Continual recipe (replay + KD)
# REPLAY_PER_OLD_CLASS = 2000
REPLAY_PER_OLD_CLASS=8000
REPLAY_RATIO = 1.0
# DISTILL_LAMBDA = 0.5
DISTILL_LAMBDA = 0.2
DISTILL_T = 2.0


@dataclass
class VCLConfig:
    """Configuration for VCL-FPFT reproduction with toggleable Phase 1 fixes."""
    preset: str = "fixed"
    dataset: str = DATASET
    data_root: str = "./data"
    num_clients: int = NUM_CLIENTS
    alpha: float = ALPHA
    num_rounds: int = NUM_ROUNDS
    seed: int = SEED
    device: str = DEVICE
    embed_dim: int = EMBED_DIM
    batch_size: int = BATCH_SIZE
    num_workers: int = N_WORKERS
    epochs_emb: int = EPOCHS_EMB
    lr_emb: float = LR_EMB
    backbone_trainable: bool = BACKBONE_TRAINABLE
    partition_mode: str = PARTITION_MODE
    min_size: int = 50
    print_kl: bool = PRINT_KL
    fit_mode: str = FIT_MODE
    num_svi_steps: int = NUM_SVI_STEPS
    svi_lr: float = SVI_LR
    ridge: float = RIDGE
    shrink: float = SHRINK
    use_tied_cov: bool = USE_TIED_COV
    per_class_synth: int = 2000
    prior_mix_beta: float = PRIOR_MIX_BETA
    prior_cap: float = PRIOR_CAP
    prior_floor: float = PRIOR_FLOOR
    head_lr: float = HEAD_LR
    head_wd: float = HEAD_WD
    head_epochs: int = HEAD_EPOCHS
    head_bias: bool = HEAD_BIAS
    label_smooth: float = LABEL_SMOOTH
    use_cosine_head: bool = USE_COSINE_HEAD
    cos_s: float = COS_S
    use_continual_fed: bool = USE_CONTINUAL_FED
    num_tasks: int = NUM_TASKS
    replay_per_old_class: int = REPLAY_PER_OLD_CLASS
    replay_ratio: float = REPLAY_RATIO
    distill_lambda: float = DISTILL_LAMBDA
    distill_t: float = DISTILL_T
    # Phase 1 fix toggles
    fix_bn: bool = True
    fix_dirichlet: bool = True
    kd_seen_only: bool = True
    use_amp: bool = False
    fast_gpu: bool = False
    compile_backbone: bool = False
    quiet: bool = False
    progress_events: bool = False
    val_every: int | None = None
    debug: bool = False
    local_loss: str = "ce"
    vpnca_mc_samples: int = 5
    vpnca_prior_std: float | None = None
    vpnca_init_sigma: float = 0.05
    vpnca_kl_weight: float = 1.0
    vpnca_scale: float = 1.0
    vpnca_post_steps: int = 200
    vpnca_post_lr: float = 0.01
    tb_logdir: str | None = None
    fed_mode: str = "fedavg"
    cl_protocol: str = "standard"

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "VCLConfig":
        preset_norm = preset.lower()
        if preset_norm == "original":
            base = cls(
                preset="original",
                fix_bn=False,
                fix_dirichlet=False,
                kd_seen_only=False,
                per_class_synth=20000,
            )
        elif preset_norm == "fixed":
            base = cls(
                preset="fixed",
                fix_bn=True,
                fix_dirichlet=True,
                kd_seen_only=True,
                per_class_synth=2000,
            )
        else:
            raise ValueError(f"Unknown preset '{preset}'. Expected 'original' or 'fixed'.")

        for k, v in overrides.items():
            if v is not None:
                if not hasattr(base, k):
                    raise ValueError(f"Unknown config field: {k}")
                setattr(base, k, v)

        if base.debug:
            base.epochs_emb = min(base.epochs_emb, 2)
            base.head_epochs = min(base.head_epochs, 2)
            base.num_svi_steps = min(base.num_svi_steps, 20)
            base.vpnca_post_steps = min(base.vpnca_post_steps, 10)
            base.per_class_synth = min(base.per_class_synth, 100)
            base.replay_per_old_class = min(base.replay_per_old_class, 100)

        base.validate_federation()
        return base

    def validate_federation(self) -> None:
        if self.cl_protocol not in ("standard", "strict_no_leak"):
            raise ValueError(f"Unknown cl_protocol: {self.cl_protocol!r}")
        if self.cl_protocol == "strict_no_leak":
            if self.fed_mode != "fedavg":
                raise ValueError("strict_no_leak requires fed_mode='fedavg'")
            if self.fit_mode == "local_vpnca":
                raise ValueError("strict_no_leak does not support fit_mode='local_vpnca'")
        if self.fed_mode not in ("fedavg", "frozen_shared", "no_fedavg_drift"):
            raise ValueError(f"Unknown fed_mode: {self.fed_mode!r}")
        if self.local_loss not in ("ce", "vpnca"):
            raise ValueError("local_loss must be 'ce' or 'vpnca'")
        if (
            (self.fit_mode == "local_vpnca" or self.fed_mode == "no_fedavg_drift")
            and (self.fed_mode, self.local_loss, self.fit_mode) != ("no_fedavg_drift", "vpnca", "local_vpnca")
        ):
            raise ValueError("local_vpnca and no_fedavg_drift require each other and local_loss='vpnca'")
        if self.fed_mode == "frozen_shared" and (self.local_loss, self.fit_mode) != ("vpnca", "vpnca_full"):
            raise ValueError("frozen_shared requires local_loss='vpnca' and fit_mode='vpnca_full'")

    @property
    def resolved_vpnca_prior_std(self) -> float:
        if self.vpnca_prior_std is None:
            return 1 / math.sqrt(self.embed_dim)
        return float(self.vpnca_prior_std)

    @property
    def resolved_val_every(self) -> int:
        interval = int(not self.fast_gpu) if self.val_every is None else self.val_every
        if type(interval) is not int or interval < 0:
            raise ValueError("val_every must be a nonnegative integer")
        return interval

    def progress(self, event, **fields):
        emit_progress(self.progress_events, event, **fields)

    def info(self, *args):
        if not self.quiet:
            print(*args)

    def to_dict(self) -> dict[str, Any]:
        config = asdict(self)
        del config["tb_logdir"]
        return {**config, "vpnca_prior_std": self.resolved_vpnca_prior_std,
                "val_every": self.resolved_val_every}


@contextmanager
def tensorboard_writer(cfg: VCLConfig):
    if cfg.tb_logdir is None:
        yield None
        return

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:
        raise ImportError("TensorBoard logging requires tensorboard. Run pip install tensorboard.") from error

    logdir = Path(cfg.tb_logdir) / f"seed_{cfg.seed}"
    stale_events = tuple(path for path in logdir.glob("events.out.tfevents.*") if path.is_file())
    writer = SummaryWriter(log_dir=str(logdir))
    try:
        writer.add_text("config/json", json.dumps(cfg.to_dict(), indent=2, sort_keys=True), 0)
        for path in stale_events:
            path.unlink(missing_ok=True)
        yield writer
    finally:
        writer.close()


# =========================================================
# Utils
# =========================================================
def emit_progress(enabled, event, **fields):
    if enabled:
        print("@@PROGRESS " + json.dumps({"event": event, **fields}, separators=(",", ":")),
              flush=True)


def _tqdm(iterable, description, quiet=False):
    return tqdm(iterable, desc=description, ncols=0, leave=False,
                disable=quiet or not sys.stderr.isatty())


def _amp_dtype(device, use_amp=False, fast_gpu=False):
    if torch.device(device).type != "cuda":
        return None
    if fast_gpu:
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported(including_emulation=False):
                return torch.bfloat16
    return torch.float16 if use_amp or fast_gpu else None


def _autocast(dtype):
    return torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None)


def _grad_scaler(dtype):
    return torch.amp.GradScaler("cuda") if dtype == torch.float16 else None


def _adamw(params, *, device, fast_gpu=False, **kwargs):
    params = list(params)
    if fast_gpu and torch.device(device).type == "cuda":
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (TypeError, RuntimeError, ValueError):
            pass
    return torch.optim.AdamW(params, **kwargs)


def _epoch_loss(total, count, context):
    value = float(total) / max(1, count)
    if not math.isfinite(value):
        raise FloatingPointError(f"Nonfinite {context} loss")
    return value


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if "pyro" in sys.modules:
        sys.modules["pyro"].set_rng_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def kl_div(p: np.ndarray, q: np.ndarray, eps=1e-12) -> float:
    p = p.astype(np.float64) + eps
    q = q.astype(np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    return float((p * np.log(p / q)).sum())


def cycle_loader(loader):
    while True:
        yield from loader


def mask_logits_to_classes(logits: torch.Tensor, class_ids: list[int]) -> torch.Tensor:
    """Set excluded logits to -inf while preserving global class indices.

    An empty selection or any ID outside [0, number of classes) raises ValueError.
    """
    if not class_ids:
        raise ValueError("class_ids must contain at least one class")
    if min(class_ids) < 0 or max(class_ids) >= logits.size(1):
        raise ValueError("class_ids must be within the logits class range")

    keep = torch.zeros(logits.size(1), dtype=torch.bool, device=logits.device)
    keep[class_ids] = True
    return logits.masked_fill(~keep, float("-inf"))


def distill_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float) -> torch.Tensor:
    log_p_s = F.log_softmax(student_logits / T, dim=1)
    p_t = F.softmax(teacher_logits / T, dim=1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (T * T)


def compute_replay_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    seen_classes: list[int],
    T: float,
    kd_seen_only: bool = True,
) -> torch.Tensor:
    """Compute replay KD loss, optionally restricted to seen_classes logits."""
    if kd_seen_only and len(seen_classes) > 0:
        return distill_kl(student_logits[:, seen_classes], teacher_logits[:, seen_classes], T)
    return distill_kl(student_logits, teacher_logits, T)


# =========================================================
# Data: MedMNIST
# =========================================================
def build_medmnist(name: str, data_root: str = "./data", *, quiet=False):
    if T is None:
        raise ImportError("torchvision is required to build MedMNIST transforms.")
    from medmnist import (
        INFO,
        OCTMNIST,
        BloodMNIST,
        DermaMNIST,
        OrganAMNIST,
        OrganSMNIST,
        PathMNIST,
        TissueMNIST,
    )

    name = name.lower()
    info = INFO[name]
    DataClass = {
        "tissuemnist": TissueMNIST,
        "pathmnist": PathMNIST,
        "organamnist": OrganAMNIST,
        "organsmnist": OrganSMNIST,
        "octmnist": OCTMNIST,
        "dermamnist": DermaMNIST,
        "bloodmnist": BloodMNIST,
    }[name]

    n_channels = info["n_channels"]
    n_classes = len(info["label"])
    if not quiet:
        print(f"MedMNIST={name}, in_ch={n_channels}, num_classes={n_classes}")

    channel_transforms = [T.Grayscale(num_output_channels=3)] if n_channels == 1 else []

    tr_transform = T.Compose([
        *channel_transforms,
        T.ToTensor(),
        T.Resize((224, 224)),
        T.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ])
    te_transform = tr_transform

    os.makedirs(data_root, exist_ok=True)
    train_ds = DataClass(split="train", transform=tr_transform, download=True, root=data_root)
    val_ds = DataClass(split="val", transform=te_transform, download=True, root=data_root)
    test_ds = DataClass(split="test", transform=te_transform, download=True, root=data_root)

    y_train = _extract_labels(train_ds)
    return train_ds, val_ds, test_ds, y_train, n_channels, n_classes


# =========================================================
# Partitioners
# =========================================================
class IIDUniformPartitioner:
    def __init__(self, num_samples: int, num_partitions: int, seed: int = 0):
        self.num_samples = int(num_samples)
        self.num_partitions = int(num_partitions)
        self.seed = seed

    def load_partition(self, cid: int) -> list[int]:
        rng = np.random.default_rng(self.seed)
        indices = np.arange(self.num_samples)
        rng.shuffle(indices)
        parts = np.array_split(indices, self.num_partitions)
        return parts[cid].tolist()


class IIDStratifiedPartitioner:
    def __init__(self, labels: np.ndarray, num_partitions: int, seed: int = 0):
        self.labels = labels.astype(int)
        self.num_partitions = num_partitions
        self.seed = seed
        self.classes = np.unique(self.labels)

    def load_partition(self, cid: int) -> list[int]:
        rng = np.random.default_rng(self.seed)
        indices_by_c = {c: np.where(self.labels == c)[0] for c in self.classes}
        for c in self.classes:
            rng.shuffle(indices_by_c[c])

        buckets = [[] for _ in range(self.num_partitions)]
        for c in self.classes:
            idx = indices_by_c[c]
            parts = np.array_split(idx, self.num_partitions)
            for k in range(self.num_partitions):
                buckets[k].extend(parts[k].tolist())
        return buckets[cid]


class DirichletPartitioner:
    """Non-IID partition based on Dirichlet(alpha) over labels."""
    def __init__(
        self,
        labels: np.ndarray,
        num_partitions: int,
        alpha: float,
        min_size: int = 10,
        seed: int = 0,
        fix_dirichlet: bool = False,
        max_retries: int = 1000,
    ):
        self.labels = np.asarray(labels, dtype=int)
        self.num_partitions = int(num_partitions)
        self.alpha = float(alpha)
        self.min_size = int(min_size)
        self.seed = int(seed)
        self.fix_dirichlet = bool(fix_dirichlet)
        self.max_retries = int(max_retries)
        self.classes = np.unique(self.labels)
        self._buckets: list[list[int]] | None = None
        if self.fix_dirichlet:
            self._buckets = self._build_fixed_buckets()

    def _build_fixed_buckets(self) -> list[list[int]]:
        if len(self.labels) < self.num_partitions * self.min_size:
            raise ValueError(
                f"Cannot partition {len(self.labels)} samples into {self.num_partitions} "
                f"clients with min_size={self.min_size}."
            )
        rng = np.random.default_rng(self.seed)
        indices_by_c = {c: np.where(self.labels == c)[0] for c in self.classes}

        for _ in range(self.max_retries):
            buckets: list[list[int]] = [[] for _ in range(self.num_partitions)]
            for c in self.classes:
                idx = indices_by_c[c].copy()
                rng.shuffle(idx)
                props = rng.dirichlet([self.alpha] * self.num_partitions)
                raw_counts = props * len(idx)
                counts = np.floor(raw_counts).astype(int)
                rem = len(idx) - int(counts.sum())
                if rem > 0:
                    frac = raw_counts - counts
                    top_clients = np.argsort(-frac, kind="mergesort")[:rem]
                    counts[top_clients] += 1
                start = 0
                for k in range(self.num_partitions):
                    end = start + int(counts[k])
                    if start < end:
                        buckets[k].extend(idx[start:end].tolist())
                    start = end
            if all(len(b) >= self.min_size for b in buckets):
                return buckets

        raise RuntimeError(
            f"DirichletPartitioner failed to satisfy min_size={self.min_size} "
            f"across {self.num_partitions} clients (alpha={self.alpha}) after {self.max_retries} retries."
        )

    def load_partition(self, cid: int) -> list[int]:
        if self.fix_dirichlet:
            assert self._buckets is not None
            return list(self._buckets[cid])

        rng = np.random.default_rng(self.seed)
        indices_by_c = {c: np.where(self.labels == c)[0] for c in self.classes}
        for c in self.classes:
            rng.shuffle(indices_by_c[c])

        props = rng.dirichlet([self.alpha] * len(self.classes), self.num_partitions)
        buckets = [[] for _ in range(self.num_partitions)]

        for ci, c in enumerate(self.classes):
            idx = indices_by_c[c]
            counts = (props[:, ci] * len(idx)).astype(int)
            start = 0
            for k in range(self.num_partitions):
                end = min(start + counts[k], len(idx))
                if start < end:
                    buckets[k].extend(idx[start:end].tolist())
                start = end

        # enforce minimal size (best-effort)
        for k in range(self.num_partitions):
            if len(buckets[k]) < self.min_size:
                pool = np.concatenate([np.array(b) for j, b in enumerate(buckets) if j != k],
                                      axis=0) if any(len(b) > 0 for b in buckets) else np.array([], dtype=int)
                if pool.size > 0:
                    needed = self.min_size - len(buckets[k])
                    chosen = rng.choice(pool, size=min(needed, len(pool)), replace=False)
                    buckets[k].extend(chosen.tolist())
        return buckets[cid]


# =========================================================
# Backbone + CE classifier for local embedding training
# =========================================================
class MobileNetAttentionEmbedder(nn.Module):
    def __init__(
        self,
        embed_dim: int = 128,
        backbone_trainable: bool = True,
        in_channels: int = 3,
        fix_bn: bool = False,
        base_model: nn.Module | None = None,
        pretrained: bool = True,
    ):
        super().__init__()
        self.fix_bn = bool(fix_bn)
        if base_model is None:
            if mobilenet_v2 is None:
                raise ImportError("torchvision is required when base_model is None.")
            weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
            base = mobilenet_v2(weights=weights)
        else:
            base = base_model

        if in_channels != 3:
            conv = base.features[0][0]
            new_conv = nn.Conv2d(
                in_channels,
                conv.out_channels,
                kernel_size=conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                bias=conv.bias is not None,
            )
            with torch.no_grad():
                if in_channels == 1:
                    new_conv.weight[:] = conv.weight.mean(dim=1, keepdim=True)
                else:
                    new_conv.weight[:, :3] = conv.weight
                    if in_channels > 3:
                        for c in range(3, in_channels):
                            new_conv.weight[:, c] = conv.weight[:, c % 3]
            base.features[0][0] = new_conv

        self.features = base.features

        if not backbone_trainable:
            for p in self.features.parameters():
                p.requires_grad = False

        # keep BN frozen for stability
        def _freeze_bn(mod):
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
                for param in mod.parameters():
                    param.requires_grad = False
        self.features.apply(_freeze_bn)

        # light attention + projection
        self.attn = nn.MultiheadAttention(embed_dim=1280, num_heads=8, batch_first=True)
        self.fc = nn.Linear(1280, embed_dim, bias=False)
        self.neck = nn.LayerNorm(embed_dim, elementwise_affine=True)
        nn.init.kaiming_normal_(self.fc.weight, nonlinearity="linear")

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.fix_bn:
            for mod in self.features.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.eval()
        return self

    def forward(self, x):
        f = self.features(x)  # (B, 1280, H, W)
        B, C, H, W = f.shape
        f_flat = f.view(B, C, H * W).transpose(1, 2)  # (B, N, C)
        attn_out, _ = self.attn(f_flat, f_flat, f_flat, need_weights=False)
        v = attn_out.mean(dim=1)  # (B, C)
        z = self.fc(v)
        z = self.neck(z)
        return z


# class MobileNetAttentionEmbedder(nn.Module):
#     def __init__(self, embed_dim: int = 128, backbone_trainable: bool = True, in_channels: int = 3):
#         super().__init__()
#         base = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1)  # ← only this line changes

#         if in_channels != 3:
#             conv = base.features[0][0]
#             new_conv = nn.Conv2d(
#                 in_channels, conv.out_channels, kernel_size=conv.kernel_size,
#                 stride=conv.stride, padding=conv.padding, bias=conv.bias is not None,
#             )
#             with torch.no_grad():
#                 if in_channels == 1:
#                     new_conv.weight[:] = conv.weight.mean(dim=1, keepdim=True)
#                 else:
#                     new_conv.weight[:, :3] = conv.weight
#                     if in_channels > 3:
#                         for c in range(3, in_channels):
#                             new_conv.weight[:, c] = conv.weight[:, c % 3]
#             base.features[0][0] = new_conv

#         self.features = base.features

#         if not backbone_trainable:
#             for p in self.features.parameters():
#                 p.requires_grad = False

#         def _freeze_bn(mod):
#             if isinstance(mod, nn.BatchNorm2d):
#                 mod.eval()
#                 for param in mod.parameters():
#                     param.requires_grad = False
#         self.features.apply(_freeze_bn)

#         # ← ONLY THESE THREE LINES CHANGE FROM 1280 → 960
#         self.attn = nn.MultiheadAttention(embed_dim=960, num_heads=8, batch_first=True)
#         self.fc = nn.Linear(960, embed_dim, bias=False)
#         self.neck = nn.LayerNorm(embed_dim, elementwise_affine=True)
#         nn.init.kaiming_normal_(self.fc.weight, nonlinearity="linear")

#     def forward(self, x):
#         f = self.features(x)  # (B, 960, H, W)
#         B, C, H, W = f.shape
#         f_flat = f.view(B, C, H * W).transpose(1, 2)  # (B, N, C)
#         attn_out, _ = self.attn(f_flat, f_flat, f_flat)
#         v = attn_out.mean(dim=1)  # (B, C)
#         z = self.fc(v)
#         z = self.neck(z)
#         return z



class CEClassifier(nn.Module):
    """Used only for local embedding training."""
    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(dim, num_classes, bias=True)

    def forward(self, z):
        return self.fc(z)


# =========================================================
# Heads (server)
# =========================================================
@contextmanager
def _proxy_precision(device):
    with torch.autocast(device.type, enabled=False):
        if device.type != "cuda":
            yield
            return
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(precision)


class VariationalProxyNCA(nn.Module):
    """Cosine classifier with a full-covariance Gaussian proxy per class."""
    def __init__(
        self, num_classes: int, embed_dim: int, mc_samples: int = 5,
        prior_std: float | None = None, init_sigma: float = 0.05,
        kl_weight: float = 1.0, scale: float = 1.0, min_diag: float = 1e-4,
    ):
        super().__init__()
        if num_classes < 1 or embed_dim < 1 or mc_samples < 1:
            raise ValueError("num_classes, embed_dim and mc_samples must be positive")
        if not math.isfinite(init_sigma) or not 0 < min_diag < init_sigma:
            raise ValueError("init_sigma must be finite and greater than positive min_diag")
        self.prior_std = 1 / math.sqrt(embed_dim) if prior_std is None else float(prior_std)
        if not math.isfinite(self.prior_std) or self.prior_std <= 0:
            raise ValueError("prior_std must be finite and positive")
        if not math.isfinite(kl_weight) or kl_weight < 0:
            raise ValueError("kl_weight must be finite and nonnegative")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")

        self.embed_dim = embed_dim
        self.mc_samples = mc_samples
        self.kl_weight = kl_weight
        self.scale = scale
        self.min_diag = min_diag
        bound = 1 / math.sqrt(embed_dim)
        self.mu = nn.Parameter(
            torch.empty(num_classes, embed_dim, dtype=torch.float32).uniform_(-bound, bound)
        )
        self.raw_tril = nn.Parameter(
            torch.zeros(num_classes, embed_dim, embed_dim, dtype=torch.float32)
        )
        # Stable inverse softplus of the diagonal before adding its floor.
        delta = init_sigma - min_diag
        raw_init = delta + math.log(-math.expm1(-delta))
        self.raw_diag = nn.Parameter(
            torch.full((num_classes, embed_dim), raw_init, dtype=torch.float32)
        )

    def scale_tril(self) -> torch.Tensor:
        with torch.autocast(self.mu.device.type, enabled=False):
            diag = F.softplus(self.raw_diag.float()) + self.min_diag
            return self.raw_tril.float().tril(-1) + torch.diag_embed(diag)

    def _class_ids(self, present_classes) -> torch.Tensor:
        return torch.as_tensor(present_classes, dtype=torch.long, device=self.mu.device)

    def _kl(self, mu: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
        trace_and_mean = (L.square().sum(dim=(-2, -1)) + mu.square().sum(dim=-1))
        log_diag = L.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
        offset = 2 * self.embed_dim * math.log(self.prior_std) - self.embed_dim
        return (0.5 * (trace_and_mean / self.prior_std**2 + offset - 2 * log_diag)).sum()

    def kl_divergence(self, present_classes) -> torch.Tensor:
        with torch.autocast(self.mu.device.type, enabled=False):
            classes = self._class_ids(present_classes)
            return self._kl(self.mu.float()[classes], self.scale_tril()[classes])

    def forward(self, z, y, present_classes, num_client_samples):
        with _proxy_precision(z.device):
            z_hat = F.normalize(z.float(), dim=-1)
            mu, L = self.mu.float(), self.scale_tril()
            eps = torch.randn(
                (self.mc_samples, *mu.shape), device=mu.device, dtype=torch.float32
            )
            sampled_mu = mu + torch.einsum("cij,scj->sci", L, eps)
            mu_hat = F.normalize(sampled_mu, dim=-1)
            logits = self.scale * torch.einsum("bd,scd->sbc", z_hat, mu_hat)
            targets = y.reshape(-1).repeat(self.mc_samples)
            nll = F.cross_entropy(logits.flatten(0, 1), targets)
            classes = self._class_ids(present_classes)
            return nll + self.kl_weight / max(1, num_client_samples) * self._kl(
                mu[classes], L[classes]
            )

    def eval_loss(self, z, y):
        with _proxy_precision(z.device):
            logits = self.scale * (
                F.normalize(z.float(), dim=-1) @ F.normalize(self.mu.float(), dim=-1).T
            )
            return F.cross_entropy(logits, y.reshape(-1))

    @torch.no_grad()
    def export_gaussians(self, present_classes) -> tuple[torch.Tensor, torch.Tensor]:
        classes = self._class_ids(present_classes)
        L = self.scale_tril()
        means = torch.zeros_like(self.mu, dtype=torch.float32)
        cholesky = torch.zeros_like(L)
        means[classes] = self.mu.float()[classes]
        cholesky[classes] = L[classes]
        return means.cpu(), cholesky.cpu()


class CosineHead(nn.Module):
    def __init__(self, dim, num_classes, s=COS_S, bias=HEAD_BIAS):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, dim))
        nn.init.kaiming_normal_(self.weight, nonlinearity="linear")
        self.s = s
        self.bias = nn.Parameter(torch.zeros(num_classes)) if bias else None

    def forward(self, z):
        z = F.normalize(z, dim=1)
        w = F.normalize(self.weight, dim=1)
        logits = self.s * (z @ w.t())
        if self.bias is not None:
            logits = logits + self.bias
        return logits


class LinearHead(nn.Module):
    def __init__(self, dim, num_classes, bias=True):
        super().__init__()
        self.fc = nn.Linear(dim, num_classes, bias=bias)

    def forward(self, z):
        return self.fc(z)


def make_head(num_classes: int, cfg: VCLConfig | None = None) -> nn.Module:
    embed_dim = cfg.embed_dim if cfg is not None else EMBED_DIM
    use_cosine = cfg.use_cosine_head if cfg is not None else USE_COSINE_HEAD
    cos_s = cfg.cos_s if cfg is not None else COS_S
    head_bias = cfg.head_bias if cfg is not None else HEAD_BIAS
    if use_cosine:
        return CosineHead(embed_dim, num_classes, s=cos_s, bias=head_bias)
    return LinearHead(embed_dim, num_classes, bias=True)


# =========================================================
# Data loaders per client
# =========================================================
def _resize_normalize(images):
    images = images.float().div_(255)
    if images.shape[1] == 1:
        images = images.expand(-1, 3, -1, -1)
    images = F.interpolate(images, size=(224, 224), mode="bilinear",
                           align_corners=False, antialias=max(images.shape[-2:]) > 224)
    images.sub_(0.5).div_(0.5)
    if images.is_cuda:
        images = images.contiguous(memory_format=torch.channels_last)
    return images


def _resident_images(ds, device):
    if isinstance(ds, Subset):
        images, labels = _resident_images(ds.dataset, "cpu")
        index = torch.as_tensor(ds.indices, dtype=torch.long)
        return images[index].to(device), labels[index].to(device)
    images = torch.as_tensor(ds.imgs)
    images = images.unsqueeze(1) if images.ndim == 3 else images.permute(0, 3, 1, 2)
    return images.contiguous().to(device), torch.as_tensor(_extract_ds_labels(ds), device=device)


class ResidentBatches:
    def __init__(self, x, y, batch_size, *, indices=None, shuffle=False, balanced=False,
                 image_batches=False):
        self.x, self.y = x, y
        self.batch_size = batch_size
        self.indices = indices
        self.shuffle = shuffle
        self.image_batches = image_batches
        self.weights = None
        if balanced:
            labels = y[indices]
            self.weights = 1 / (labels.bincount()[labels] + 1e-6)

    def __len__(self):
        count = len(self.y) if self.indices is None else len(self.indices)
        return math.ceil(count / self.batch_size)

    def __iter__(self):
        count = len(self.y) if self.indices is None else len(self.indices)
        if self.weights is not None:
            order = torch.multinomial(self.weights, count, replacement=True)
        elif self.shuffle:
            order = torch.randperm(count, device=self.y.device)
        else:
            order = torch.arange(count, device=self.y.device)
        if self.indices is not None:
            order = self.indices[order]
        for index in order.split(self.batch_size):
            if index.numel():
                x = self.x[index]
                yield (_resize_normalize(x) if self.image_batches else x), self.y[index]


def make_client_loaders(
    train_ds,
    val_ds,
    train_idx,
    val_idx,
    batch_size: int = BATCH_SIZE,
    num_workers: int = N_WORKERS,
    pin_memory: bool = PIN,
):
    tr_subset = Subset(train_ds, train_idx)
    va_subset = Subset(val_ds, val_idx)

    labels = _extract_ds_labels(tr_subset)
    num_classes = int(labels.max()) + 1
    class_counts = np.bincount(labels, minlength=num_classes)
    weights = 1.0 / (class_counts[labels] + 1e-6)
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    tr_loader = DataLoader(
        tr_subset, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=(num_workers > 0), drop_last=False,
    )
    va_loader = DataLoader(
        va_subset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=(num_workers > 0), drop_last=False,
    )
    return tr_loader, va_loader


# =========================================================
# Local training (CE)
# =========================================================
def train_embedder_ce(
    backbone, clf, train_loader, val_loader, epochs=EPOCHS_EMB, lr=LR_EMB,
    device=DEVICE, use_amp=False, *, fast_gpu=False, val_every=None, quiet=False,
    epoch_callback=None, training_forward=None, metrics_callback=None, target_map=None,
):
    def cross_entropy(z, y):
        return F.cross_entropy(clf(z), y if target_map is None else target_map[y])

    _train_embedder(backbone, clf, train_loader, val_loader, cross_entropy, cross_entropy,
                    epochs, lr, device, use_amp, fast_gpu, val_every, quiet, epoch_callback,
                    training_forward=training_forward, metrics_callback=metrics_callback)


def train_embedder_vpnca(
    backbone, vpnca, train_loader, val_loader, present_classes, num_client_samples,
    epochs=EPOCHS_EMB, lr=LR_EMB, device=DEVICE, use_amp=False, *, fast_gpu=False,
    val_every=None, quiet=False, epoch_callback=None, training_forward=None, metrics_callback=None,
):
    present_classes = torch.as_tensor(present_classes, dtype=torch.long, device=device)

    def proxy_loss(z, y):
        return vpnca(z, y, present_classes, num_client_samples)

    _train_embedder(backbone, vpnca, train_loader, val_loader, proxy_loss, vpnca.eval_loss,
                    epochs, lr, device, use_amp, fast_gpu, val_every, quiet, epoch_callback,
                    clip=True, training_forward=training_forward, metrics_callback=metrics_callback)


def _train_embedder(backbone, classifier, train_loader, val_loader, train_loss, val_loss,
                    epochs, lr, device, use_amp, fast_gpu, val_every, quiet, epoch_callback,
                    *, clip=False, training_forward=None, metrics_callback=None):
    backbone.to(device)
    classifier.to(device)
    forward = backbone if training_forward is None else training_forward
    interval = VCLConfig(fast_gpu=fast_gpu, val_every=val_every).resolved_val_every
    dtype = _amp_dtype(device, use_amp, fast_gpu)
    scaler = _grad_scaler(dtype)
    params = list(backbone.parameters()) + list(classifier.parameters())
    opt = _adamw(params, device=device, fast_gpu=fast_gpu, lr=lr, weight_decay=1e-4)
    mode = "VPNCA" if clip else "CE"
    label = "VPNCA " if clip else ""
    best_val = math.inf
    for epoch in range(1, epochs + 1):
        backbone.train()
        classifier.train()
        total = torch.zeros((), device=device) if fast_gpu else 0.0
        count = 0
        bar = _tqdm(train_loader, f"Train {mode} ep={epoch}", quiet)
        for x, y in bar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).reshape(-1).long()
            opt.zero_grad(set_to_none=True)
            with _autocast(dtype):
                loss = train_loss(forward(x), y)
            if clip and not fast_gpu and not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite VPNCA loss in epoch {epoch}")
            if scaler is None:
                loss.backward()
            else:
                scaler.scale(loss).backward()
            grad_norm = None
            if clip:
                if scaler is not None:
                    scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    params, max_norm=5.0, error_if_nonfinite=dtype is None and not fast_gpu,
                )
            if scaler is None:
                opt.step()
            else:
                if fast_gpu or grad_norm is None or torch.isfinite(grad_norm):
                    scaler.step(opt)
                scaler.update()
            count += y.numel()
            total += (loss.detach() if fast_gpu else loss.item()) * y.numel()
            if not fast_gpu:
                bar.set_postfix(loss=f"{total / count:.4f}")
        average = _epoch_loss(total, count, f"{mode} train epoch {epoch}")
        if not quiet:
            print(f"[Local {label}train] ep={epoch} loss={average:.4f}")
        if epoch_callback:
            epoch_callback(epoch, average)

        if epoch != epochs and (interval == 0 or epoch % interval):
            if metrics_callback:
                metrics_callback(epoch, average, None)
            continue
        backbone.eval()
        classifier.eval()
        total = torch.zeros((), device=device) if fast_gpu else 0.0
        count = 0
        # DataLoader consumes a base seed even when it is sequential and single-process.
        preserve_rng = fast_gpu or val_every is not None
        with (torch.random.fork_rng(devices=[]) if preserve_rng else nullcontext()), torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True).reshape(-1).long()
                with _autocast(dtype):
                    loss = val_loss(backbone(x), y)
                total += (loss if fast_gpu else loss.item()) * y.numel()
                count += y.numel()
        val_average = _epoch_loss(total, count, f"{mode} validation epoch {epoch}")
        if not quiet:
            print(f"[Local {label}val] ep={epoch} val_loss={val_average:.4f}")
        best_val = min(best_val, val_average)
        if metrics_callback:
            metrics_callback(epoch, average, val_average)
    if not quiet and not clip:
        print(f"Best local val_loss={best_val:.4f}")


# =========================================================
# Collect embeddings from a backbone
# =========================================================
def collect_embeddings(
    backbone,
    loader,
    normalize: bool = True,
    device: str | None = None,
    use_amp: bool = False,
    *, fast_gpu=False, resident=False,
):
    if device is None:
        device = str(next(backbone.parameters()).device)
    dtype = _amp_dtype(device, use_amp, fast_gpu)
    backbone.eval()
    Z, Y = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.view(-1).long()
            with _autocast(dtype):
                z = backbone(x)
            z = z.float()
            if normalize:
                z = F.normalize(z, p=2, dim=1)
            Z.append(z if resident else z.cpu())
            Y.append(y.to(device) if resident else y.cpu())
    return torch.cat(Z, 0), torch.cat(Y, 0)


def fit_feature_gaussians_vpnca_full(
    Z, Y, num_classes, *, mc_samples=5, prior_std=None, init_sigma=0.05,
    kl_weight=1.0, scale=1.0, steps=200, lr=0.01, batch_size=None, device=None,
    fast_gpu=False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit full Gaussian proxies to normalized features in a shared encoder space."""
    if steps < 1 or (batch_size is not None and batch_size < 1):
        raise ValueError("VPNCA post-fit steps and batch size must be positive")
    Z = Z.detach().to(device=device, dtype=torch.float32)
    Y = Y.reshape(-1).to(device=Z.device, dtype=torch.long)
    n_samples, embed_dim = Z.shape
    if n_samples == 0:
        raise ValueError("VPNCA post-fit requires at least one embedding")
    present_classes = Y.unique()
    vpnca = VariationalProxyNCA(
        num_classes, embed_dim, mc_samples, prior_std, init_sigma, kl_weight, scale,
    ).to(Z.device)
    with torch.no_grad():
        for cls in present_classes.tolist():
            vpnca.mu[cls] = Z[cls == Y].mean(dim=0)
    optimizer = _adamw(vpnca.parameters(), device=Z.device, fast_gpu=fast_gpu,
                       lr=lr, weight_decay=1e-4)
    total = torch.zeros((), device=Z.device) if fast_gpu else None
    for _ in range(steps):
        z, y = Z, Y
        if batch_size is not None and batch_size < n_samples:
            indices = torch.randint(n_samples, (batch_size,), device=Z.device)
            z, y = Z[indices], Y[indices]
        optimizer.zero_grad(set_to_none=True)
        loss = vpnca(z, y, present_classes, n_samples)
        if total is not None:
            total += loss.detach() * y.numel()
        elif not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite VPNCA post-fit loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vpnca.parameters(), max_norm=5.0, error_if_nonfinite=not fast_gpu)
        optimizer.step()
    if total is not None:
        _epoch_loss(total, steps * y.numel(), "VPNCA post-fit")
    return vpnca.export_gaussians(present_classes)


# =========================================================
# VI-based per-class diagonal Gaussians on embeddings
# =========================================================
def fit_feature_gaussians_vi_diag(
    Z: torch.Tensor,
    Y: torch.Tensor,
    num_classes: int,
    steps: int = NUM_SVI_STEPS,
    lr: float = SVI_LR,
    *, quiet=False,
) -> tuple[torch.Tensor, torch.Tensor]:
    import pyro
    import pyro.distributions as dist
    from pyro.infer import SVI, Trace_ELBO

    assert Z.ndim == 2 and Y.ndim == 1
    D = Z.size(1)
    pyro.clear_param_store()

    Z_tensor = Z.to(DEVICE)
    Y_tensor = Y.to(DEVICE)

    def model():
        with pyro.plate("classes", num_classes):
            mu = pyro.sample("mu", dist.Normal(torch.zeros(D, device=DEVICE), 1.0).to_event(1))
            log_sigma = pyro.sample("log_sigma", dist.Normal(torch.zeros(D, device=DEVICE), 1.0).to_event(1))

        with pyro.plate("data", Z_tensor.size(0)):
            c = Y_tensor
            sigma = torch.exp(log_sigma[c])
            pyro.sample("z_obs", dist.Normal(mu[c], sigma).to_event(1), obs=Z_tensor)

    def guide():
        mu_loc = pyro.param("mu_loc", torch.zeros(num_classes, D, device=DEVICE))
        mu_scale = pyro.param("mu_scale", torch.ones(num_classes, D, device=DEVICE),
                              constraint=dist.constraints.positive)
        log_sigma_loc = pyro.param("log_sigma_loc", torch.zeros(num_classes, D, device=DEVICE))
        log_sigma_scale = pyro.param("log_sigma_scale", torch.ones(num_classes, D, device=DEVICE),
                                     constraint=dist.constraints.positive)
        with pyro.plate("classes", num_classes):
            pyro.sample("mu", dist.Normal(mu_loc, mu_scale).to_event(1))
            pyro.sample("log_sigma", dist.Normal(log_sigma_loc, log_sigma_scale).to_event(1))

    svi = SVI(model, guide, pyro.optim.Adam({"lr": lr}), loss=Trace_ELBO())
    for step in _tqdm(range(steps), "SVI fit diag Gaussians", quiet):
        loss = svi.step()
        if (not quiet and (step + 1) % 200 == 0) or step == 0:
            print(f"[SVI] step={step+1}/{steps}, loss={loss:.4f}")

    mu_loc = pyro.param("mu_loc").detach().cpu()
    log_sigma_loc = pyro.param("log_sigma_loc").detach().cpu()

    mu_out = mu_loc
    L_out = torch.diag_embed(torch.exp(log_sigma_loc))  # diag as Cholesky
    return mu_out, L_out


# =========================================================
# Moment-based full covariance Gaussian per class
# =========================================================
def fit_feature_gaussians_fullrank(
    Z: torch.Tensor,
    Y: torch.Tensor,
    num_classes: int,
    ridge: float = RIDGE,
    shrink: float = SHRINK,
    tied_cov: bool = USE_TIED_COV,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert Z.ndim == 2 and Y.ndim == 1
    D = Z.size(1)
    Zc = Z.cpu()
    Yc = Y.cpu()
    mus = torch.zeros(num_classes, D)
    covs = torch.zeros(num_classes, D, D)

    eye = torch.eye(D)

    if tied_cov:
        mean_all = Zc.mean(dim=0, keepdim=True)
        S = ((Zc - mean_all).T @ (Zc - mean_all)) / max(1, Zc.size(0) - 1)
        S = (1 - shrink) * S + shrink * S.diag().mean() * eye
        S = S + ridge * eye
        for c in range(num_classes):
            idx = (Yc == c).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            zc = Zc[idx]
            mus[c] = zc.mean(dim=0)
            covs[c] = S
    else:
        for c in range(num_classes):
            idx = (Yc == c).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            zc = Zc[idx]
            mus[c] = zc.mean(dim=0)
            if zc.size(0) > 1:
                S = ((zc - mus[c]).T @ (zc - mus[c])) / max(1, zc.size(0) - 1)
            else:
                S = eye.clone()
            S = (1 - shrink) * S + shrink * S.diag().mean() * eye
            S = S + ridge * eye
            covs[c] = S

    Ls = torch.zeros_like(covs)
    for c in range(num_classes):
        if covs[c].abs().sum() == 0:
            continue
        # add a tiny jitter for safety
        Ls[c] = torch.linalg.cholesky(covs[c] + 1e-6 * eye)

    return mus, Ls


# =========================================================
# Synthetic feature generation (server-side)
# =========================================================
def make_synth_loader_weighted(agg, class_prior, total_synth, batch_size=BATCH_SIZE, *, device=None):
    return _make_synthetic_batches(
        agg, range(class_prior.numel()), class_prior, total_synth, batch_size, device,
    )


def make_synth_loader_weighted_subset(
    agg, class_ids, class_prior, total_synth, batch_size=BATCH_SIZE, *, device=None,
):
    return _make_synthetic_batches(
        agg, class_ids, class_prior / (class_prior.sum() + 1e-12), total_synth, batch_size, device,
    )


def _make_synthetic_batches(agg, class_ids, class_prior, total_synth, batch_size, device):
    features, labels = [], []
    for c, prior in zip(class_ids, class_prior.detach().cpu().numpy(), strict=True):
        items = agg.get(int(c), [])
        if not items:
            continue
        count = max(1, round(total_synth * prior))
        weights = np.array([weight for _, _, weight in items], dtype=np.float64)
        allocation = np.random.multinomial(count, weights / (weights.sum() + 1e-12))
        for (mu, chol, _), size in zip(items, allocation, strict=True):
            if size == 0:
                continue
            eps = torch.randn(size, mu.numel(), device=device)
            x = eps @ chol.to(device).T + mu.to(device)
            features.append(F.normalize(x, p=2, dim=1))
            labels.append(torch.full((size,), int(c), dtype=torch.long, device=device))
    if not features:
        raise RuntimeError("No synthetic samples generated.")
    x, y = torch.cat(features), torch.cat(labels)
    if device is not None:
        return ResidentBatches(x, y, batch_size, shuffle=True)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True,
                      num_workers=N_WORKERS, pin_memory=False, drop_last=False)


# =========================================================
# Continual helpers + evaluation
# =========================================================
def build_class_incremental_tasks(num_classes: int, num_tasks: int) -> list[list[int]]:
    num_tasks = max(1, min(num_tasks, num_classes))
    classes = np.arange(num_classes)
    splits = np.array_split(classes, num_tasks)
    return [split.astype(int).tolist() for split in splits]


def make_task_subset_indices(ds, cls_ids: list[int]) -> list[int]:
    return np.flatnonzero(np.isin(_extract_ds_labels(ds), cls_ids)).tolist()


def eval_class_il_on_subset(
    backbone,
    head,
    ds,
    eval_class_ids: list[int],
    logit_class_ids: list[int] | None = None,
    batch_size: int = BATCH_SIZE,
    num_workers: int = N_WORKERS,
    pin_memory: bool = PIN,
    device: str | None = None,
    use_amp: bool = False,
) -> float:
    """Evaluate accuracy on ds restricted to eval_class_ids, predicting among logit_class_ids."""
    if logit_class_ids is None:
        logit_class_ids = eval_class_ids
    if device is None:
        device = str(next(head.parameters()).device)
    amp_enabled = bool(use_amp and str(device).startswith("cuda"))
    idx = make_task_subset_indices(ds, eval_class_ids)
    loader = DataLoader(
        Subset(ds, idx), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    head.eval()
    backbone.eval()
    tot, cor = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).view(-1).long()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                z = F.normalize(backbone(x).float(), p=2, dim=1)
                logits = head(z)
            logits = mask_logits_to_classes(logits, logit_class_ids)
            pred = logits.argmax(1)
            tot += x.size(0)
            cor += (pred == y).sum().item()
    return 100.0 * cor / max(1, tot)


@torch.no_grad()
def _cached_eval_predictions(head, cache, eval_class_ids, logit_class_ids, batch_size, dtype):
    z, y = cache
    indices = torch.where(torch.isin(y, y.new_tensor(eval_class_ids)))[0]
    head.eval()
    if indices.numel() == 0:
        return y[:0], y[:0]
    predictions = []
    for batch in indices.split(batch_size):
        with _autocast(dtype):
            logits = head(z[batch])
        predictions.append(mask_logits_to_classes(logits, logit_class_ids).argmax(1))
    return torch.cat(predictions), y[indices]


def compute_cl_metrics(acc_matrix: np.ndarray) -> dict[str, Any]:
    """Compute AvgAcc (mean final accuracy across tasks) and Forgetting per paper Section 4."""
    T_tasks = acc_matrix.shape[0]
    avg_acc = float(np.mean(acc_matrix[T_tasks - 1, :]))
    per_task_forgetting: list[float] = []
    for i in range(T_tasks - 1):
        best_pre_final = float(acc_matrix[:T_tasks - 1, i].max())
        final = float(acc_matrix[T_tasks - 1, i])
        per_task_forgetting.append(best_pre_final - final)
    avg_forgetting = float(np.mean(per_task_forgetting)) if per_task_forgetting else 0.0
    return {
        "avg_acc": avg_acc,
        "avg_forgetting": avg_forgetting,
        "per_task_forgetting": per_task_forgetting,
    }


# =========================================================
# Continual shared-head (replay CE + KD on replay)
# =========================================================
def run_continual_shared_head(
    global_backbone: nn.Module,
    agg: dict[int, list[tuple[torch.Tensor, torch.Tensor, int]]],
    prior: torch.Tensor,
    val_ds,
    test_ds,
    num_classes: int,
    client_gauss: list[tuple[torch.Tensor, torch.Tensor]] | None,
    cfg: VCLConfig | None = None,
    *, test_loader=None, writer=None, task_splits=None, upload_task=None, seen_counts=None,
) -> dict[str, Any] | None:
    if cfg is None:
        cfg = VCLConfig.from_preset("original")

    if upload_task is None and not cfg.use_continual_fed:
        cfg.info("[Continual] disabled.")
        return None

    device = next(global_backbone.parameters()).device
    pin_memory = (device.type == "cuda")
    global_backbone.eval()
    for p in global_backbone.parameters():
        p.requires_grad = False

    cache = None
    dtype = _amp_dtype(device, cfg.use_amp, cfg.fast_gpu)
    if cfg.fast_gpu:
        loader = test_loader if test_loader is not None else _image_loader(test_ds, cfg, device)
        cache = collect_embeddings(global_backbone, loader, device=device,
                                   use_amp=cfg.use_amp, fast_gpu=True, resident=True)

    def evaluate(eval_classes, logit_classes):
        if cache is not None:
            pred, y = _cached_eval_predictions(
                head, cache, eval_classes, logit_classes, cfg.batch_size, dtype,
            )
            return 100.0 * (pred == y).sum().item() / max(1, y.numel())
        return eval_class_il_on_subset(
            global_backbone, head, test_ds, eval_classes, logit_classes,
            cfg.batch_size, cfg.num_workers, pin_memory, str(device), cfg.use_amp,
        )

    if task_splits is None:
        task_splits = build_class_incremental_tasks(num_classes, cfg.num_tasks)
    num_tasks = len(task_splits)

    cfg.info("\n=== Continual federated evaluation (single-head class-incremental) ===")
    for t, cls_ids in enumerate(task_splits):
        cfg.info(f"[Task {t}] classes: {cls_ids}")

    # -------------------------------------------------
    # Accuracy matrices A_{t,k} for Class-IL and Task-IL
    # -------------------------------------------------
    class_il_acc_matrix = np.zeros((num_tasks, num_tasks), dtype=np.float32)
    task_il_acc_matrix = np.zeros((num_tasks, num_tasks), dtype=np.float32)

    head = make_head(num_classes, cfg=cfg).to(device)
    opt = _adamw(head.parameters(), device=device, fast_gpu=cfg.fast_gpu,
                 lr=cfg.head_lr, weight_decay=cfg.head_wd)

    if upload_task is None:
        # init head from average mu
        with torch.no_grad():
            avg_mu = _head_initial_means(agg, client_gauss)
            init_w = F.normalize(avg_mu, p=2, dim=1)
            if cfg.use_cosine_head and hasattr(head, "weight") and head.weight.shape == init_w.shape:
                head.weight.copy_(init_w.to(device))
                if getattr(head, "bias", None) is not None:
                    head.bias.zero_()
            elif hasattr(head, "fc") and head.fc.weight.shape == init_w.shape:
                head.fc.weight.copy_(init_w.to(device))
                if head.fc.bias is not None:
                    head.fc.bias.zero_()

    seen_classes: list[int] = []

    # =========================================================
    # Continual training loop
    # =========================================================
    for task_id, cls_ids in enumerate(task_splits):
        emit_progress(cfg.progress_events, "cl_task", task=task_id + 1, num_tasks=num_tasks)
        cls_ids = list(map(int, cls_ids))
        cfg.info(f"\n--- Task {task_id} --- classes={cls_ids}")

        if upload_task is not None:
            upload_task(task_id, cls_ids)

        if upload_task is None or task_id > 0:
            teacher = make_head(num_classes, cfg=cfg).to(device)
            teacher.load_state_dict(head.state_dict())
            teacher.requires_grad_(False).eval()

        # Current task synthetic data
        if upload_task is None:
            prior_task = prior[cls_ids]
            prior_task = prior_task / prior_task.sum().clamp_min(1e-8)
        else:
            _initialize_task_rows(head, agg, cls_ids)
            prior_task = _mixed_class_prior(seen_counts[cls_ids], cfg)
        synth_loader = make_synth_loader_weighted_subset(
            agg, cls_ids, prior_task,
            cfg.per_class_synth * len(cls_ids),
            cfg.batch_size, device=device if cfg.fast_gpu else None,
        )

        # Replay loader
        replay_iter = None
        if len(seen_classes) > 0:
            if upload_task is None:
                prior_old = prior[seen_classes]
                prior_old = prior_old / prior_old.sum().clamp_min(1e-8)
            else:
                prior_old = _mixed_class_prior(seen_counts[seen_classes], cfg)
            replay_loader = make_synth_loader_weighted_subset(
                agg, seen_classes, prior_old,
                cfg.replay_per_old_class * len(seen_classes),
                cfg.batch_size, device=device if cfg.fast_gpu else None,
            )
            replay_iter = cycle_loader(replay_loader)

        # ---- Train head ----
        for ep in range(cfg.head_epochs):
            head.train()
            epoch_loss = torch.zeros((), device=device) if cfg.fast_gpu else None
            count = 0
            for z_cur, y_cur in synth_loader:
                z_cur = z_cur.to(device)
                y_cur = y_cur.to(device)

                logits_cur = head(z_cur)
                loss = F.cross_entropy(logits_cur, y_cur)

                if replay_iter is not None:
                    z_rep, y_rep = next(replay_iter)
                    z_rep = z_rep.to(device)
                    y_rep = y_rep.to(device)

                    logits_rep = head(z_rep)
                    ce_rep = F.cross_entropy(logits_rep, y_rep)

                    with torch.no_grad():
                        logits_t = teacher(z_rep)
                    kd = compute_replay_kd_loss(
                        logits_rep, logits_t, seen_classes, cfg.distill_t, cfg.kd_seen_only
                    )

                    loss = loss + ce_rep + cfg.distill_lambda * kd

                opt.zero_grad()
                loss.backward()
                opt.step()
                if epoch_loss is not None:
                    epoch_loss += loss.detach() * y_cur.numel()
                    count += y_cur.numel()
            if epoch_loss is not None:
                _epoch_loss(epoch_loss, count, f"continual task {task_id + 1} epoch {ep + 1}")

        # Update seen classes
        for c in cls_ids:
            if c not in seen_classes:
                seen_classes.append(c)

        # =====================================================
        # Evaluate on all learned tasks (Class-IL and Task-IL)
        # =====================================================
        for k in range(task_id + 1):
            acc_cil = evaluate(task_splits[k], seen_classes)
            acc_til = evaluate(task_splits[k], task_splits[k])
            class_il_acc_matrix[task_id, k] = acc_cil
            task_il_acc_matrix[task_id, k] = acc_til
            cfg.info(f"[Task {task_id}] TEST acc on Task {k}: Class-IL={acc_cil:.2f}% | Task-IL={acc_til:.2f}%")

        if writer is not None:
            for mode, matrix in (("class_il", class_il_acc_matrix), ("task_il", task_il_acc_matrix)):
                seen = matrix[task_id, :task_id + 1]
                for k, acc in enumerate(seen):
                    writer.add_scalar(f"cl/{mode}_task_{k}_acc", float(acc), task_id)
                writer.add_scalar(f"cl/{mode}_seen_mean_acc", float(seen.mean()), task_id)
            writer.flush()

    # =========================================================
    # FINAL TEST (overall accuracy)
    # =========================================================
    cfg.info("\n=== FINAL TEST ===")
    all_classes = list(range(num_classes))
    overall = evaluate(all_classes, all_classes)
    cfg.info(f"[FINAL TEST] overall acc={overall:.2f}% (class-IL, all classes)")

    class_il_metrics = compute_cl_metrics(class_il_acc_matrix)
    task_il_metrics = compute_cl_metrics(task_il_acc_matrix)

    cfg.info("\n=== Class-IL Summary (Section 4) ===")
    cfg.info(f"Class-IL AvgAcc: {class_il_metrics['avg_acc']:.2f}% | AvgForgetting: {class_il_metrics['avg_forgetting']:.2f}%")
    for i, f in enumerate(class_il_metrics["per_task_forgetting"]):
        cfg.info(f"  Task {i} Class-IL forgetting: {f:.2f}%")

    cfg.info("\n=== Task-IL Summary (side-by-side) ===")
    cfg.info(f"Task-IL  AvgAcc: {task_il_metrics['avg_acc']:.2f}% | AvgForgetting: {task_il_metrics['avg_forgetting']:.2f}%")
    for i, f in enumerate(task_il_metrics["per_task_forgetting"]):
        cfg.info(f"  Task {i} Task-IL  forgetting: {f:.2f}%")

    return {
        "head": head,
        "task_splits": task_splits,
        "overall_test_acc": float(overall),
        "class_il_acc_matrix": class_il_acc_matrix.tolist(),
        "task_il_acc_matrix": task_il_acc_matrix.tolist(),
        "class_il": class_il_metrics,
        "task_il": task_il_metrics,
    }


def _extract_labels(ds):
    return _extract_ds_labels(ds)


def _extract_ds_labels(ds) -> np.ndarray:
    """Extract integer labels from a dataset without triggering transforms if .labels exists."""
    if isinstance(ds, Subset):
        return _extract_ds_labels(ds.dataset)[np.asarray(ds.indices, dtype=int)]
    raw = getattr(ds, "labels", None)
    if raw is not None:
        arr = np.asarray(raw)
        return arr.reshape(-1).astype(int)
    ys = []
    for i in range(len(ds)):
        y = ds[i][1]
        if np.ndim(y) > 0:
            y = y[0]
        ys.append(int(y))
    return np.array(ys, dtype=int)


def _make_debug_subset(ds, max_samples: int = 400, seed: int = 42, labels: np.ndarray | None = None):
    """Stratified deterministic subsampling for --debug smoke checks so every class is covered."""
    if len(ds) <= max_samples:
        return ds
    rng = np.random.default_rng(seed)
    ys = labels if labels is not None else _extract_ds_labels(ds)
    classes = np.unique(ys)
    per_cls = max(1, max_samples // max(1, len(classes)))
    chosen_parts = []
    chosen_set = set()
    for c in classes:
        cls_idx = np.where(ys == c)[0]
        take = min(len(cls_idx), per_cls)
        picked = rng.choice(cls_idx, size=take, replace=False)
        chosen_parts.append(picked)
        chosen_set.update(picked.tolist())
    chosen = np.concatenate(chosen_parts) if chosen_parts else np.array([], dtype=int)
    if len(chosen) < max_samples:
        remaining = np.array([i for i in range(len(ds)) if i not in chosen_set], dtype=int)
        if len(remaining) > 0:
            extra = rng.choice(remaining, size=min(max_samples - len(chosen), len(remaining)), replace=False)
            chosen = np.concatenate([chosen, extra])
    return Subset(ds, np.sort(chosen).tolist())


# =========================================================
# Main
# =========================================================
def _has_raw_images(ds):
    while isinstance(ds, Subset):
        ds = ds.dataset
    return hasattr(ds, "imgs")


def _image_loader(ds, cfg, device):
    if cfg.fast_gpu and _has_raw_images(ds):
        return ResidentBatches(*_resident_images(ds, device), cfg.batch_size, image_batches=True)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                      num_workers=cfg.num_workers, pin_memory=torch.device(device).type == "cuda",
                      persistent_workers=cfg.num_workers > 0)


def _configure_fast_cuda():
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True


def main(cfg: VCLConfig | None = None, *, writer=None) -> dict[str, Any]:
    if cfg is None:
        cfg = VCLConfig.from_preset("original")
    cfg.validate_federation()

    with (tensorboard_writer(cfg) if writer is None else nullcontext(writer)) as active_writer:
        if not cfg.fast_gpu or torch.device(cfg.device).type != "cuda":
            return _run(cfg, writer=active_writer)
        benchmark = torch.backends.cudnn.benchmark
        cudnn_tf32 = torch.backends.cudnn.allow_tf32
        precision = torch.get_float32_matmul_precision()
        try:
            _configure_fast_cuda()
            return _run(cfg, writer=active_writer)
        finally:
            torch.backends.cudnn.benchmark = benchmark
            torch.backends.cudnn.allow_tf32 = cudnn_tf32
            torch.set_float32_matmul_precision(precision)


def _backbone_snapshot(backbone):
    return {key: value.to("cpu", copy=True) for key, value in backbone.state_dict().items()}


def _train_client_backbones(
    cfg, make_backbone, new_backbone, train_loaders, val_loaders, label_counts,
    num_classes, vpnca_options, *, writer=None, shared_init=None, record_local=None,
    participating=None, backbone_classes=None,
):
    if cfg.local_loss not in ("ce", "vpnca"):
        raise ValueError("local_loss must be 'ce' or 'vpnca'")

    clients = list(range(cfg.num_clients)) if participating is None else participating
    training_forward = None
    if shared_init is not None:
        raw, init_state = shared_init
        states = [init_state] * cfg.num_clients
        backbones = [raw] * cfg.num_clients
    elif cfg.compile_backbone:
        raw = new_backbone()
        # All backbone initializations precede the classifiers and the training draws.
        # Later temporary models stay on CPU because only their initialized state is needed.
        states = [_backbone_snapshot(raw)]
        for _ in clients[1:]:
            states.append(_backbone_snapshot(make_backbone()))
        backbones = [raw] * len(clients)
    else:
        backbones = [new_backbone() for _ in clients]
    if (
        cfg.compile_backbone and torch.device(cfg.device).type == "cuda"
        and callable(compile_model := getattr(torch, "compile", None))
    ):
        training_forward = compile_model(raw, mode="default", dynamic=True)

    if cfg.local_loss == "ce":
        output_classes = num_classes if backbone_classes is None else len(backbone_classes)
        classifiers = [CEClassifier(cfg.embed_dim, output_classes).to(cfg.device) for _ in backbones]
        if backbone_classes is not None:
            target_map = torch.full((num_classes,), -1, dtype=torch.long, device=cfg.device)
            target_map[backbone_classes] = torch.arange(output_classes, device=cfg.device)

    def report_epoch(client, epoch, loss):
        cfg.progress("client_epoch", client=client + 1, num_clients=len(clients),
                     epoch=epoch, epochs=cfg.epochs_emb, loss=loss)

    def log_epoch(client, epoch, train_loss, val_loss):
        writer.add_scalar(f"local/client_{client}/train_loss", train_loss, epoch)
        if val_loss is not None:
            writer.add_scalar(f"local/client_{client}/val_loss", val_loss, epoch)
        writer.flush()

    training_options = {"epochs": cfg.epochs_emb, "lr": cfg.lr_emb, "device": cfg.device,
                        "use_amp": cfg.use_amp, "fast_gpu": cfg.fast_gpu,
                        "val_every": cfg.val_every, "quiet": cfg.quiet}

    for index, (cid, backbone) in enumerate(zip(clients, backbones, strict=True)):
        if cfg.compile_backbone or shared_init is not None:
            # Copy weights and BN buffers into the existing tensors so strides and
            # Dynamo's parameter identities stay stable. Local training resets modes.
            backbone.load_state_dict(states[index])
            backbone.zero_grad(set_to_none=True)
        options = {
            **training_options,
            "training_forward": training_forward,
            "epoch_callback": lambda epoch, loss, client=index: report_epoch(client, epoch, loss),
        }
        if writer is not None:
            options["metrics_callback"] = lambda epoch, train, val, client=cid: log_epoch(client, epoch, train, val)
        if cfg.local_loss == "ce":
            cfg.info(f"\n--- Client {cid} (CE) ---")
            if backbone_classes is not None:
                options["target_map"] = target_map
            train_embedder_ce(backbone, classifiers[index], train_loaders[cid], val_loaders[cid], **options)
        else:
            cfg.info(f"\n--- Client {cid} (VPNCA) ---")
            counts = label_counts[cid]
            present_classes = np.flatnonzero(counts)
            # Task 0 starts at label 0 and contains consecutive classes.
            proxy_classes = num_classes if backbone_classes is None else len(backbone_classes)
            vpnca = VariationalProxyNCA(proxy_classes, cfg.embed_dim, **vpnca_options)
            train_embedder_vpnca(
                backbone, vpnca, train_loaders[cid], val_loaders[cid],
                present_classes, int(counts.sum()), **options,
            )
            if record_local is not None:
                record_local(cid, backbone, vpnca.export_gaussians(present_classes))
        if cfg.compile_backbone and shared_init is None:
            states[index] = _backbone_snapshot(backbone)

    if shared_init is not None:
        return None
    return states if cfg.compile_backbone else [backbone.state_dict() for backbone in backbones]


def _parameter_vector(backbone):
    return torch.cat([
        parameter.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
        for parameter in backbone.parameters() if parameter.is_floating_point()
    ])


def _drift_diagnostics(agg, initial_parameters, client_parameters):
    cosines = [
        F.cosine_similarity(left, right, dim=0).item()
        for uploads in agg.values()
        for (left, _, _), (right, _, _) in combinations(uploads, 2)
    ]
    pairwise_distances = [
        torch.linalg.vector_norm(left - right).item()
        for left, right in combinations(client_parameters, 2)
    ]
    return {
        "mean_pairwise_mu_cosine": sum(cosines) / len(cosines) if cosines else None,
        "mean_backbone_l2_drift": sum(
            torch.linalg.vector_norm(parameters - initial_parameters).item()
            for parameters in client_parameters
        ) / len(client_parameters),
        "mean_pairwise_backbone_l2": sum(pairwise_distances) / len(pairwise_distances) if pairwise_distances else None,
    }


def _head_initial_means(agg, client_gauss):
    if client_gauss is not None:
        return torch.stack([mu for mu, _ in client_gauss]).mean(0)
    means = [
        torch.stack([mu for mu, _, _ in uploads]).mean(0) if uploads else None
        for uploads in agg.values()
    ]
    zero = torch.zeros_like(next(mu for mu in means if mu is not None))
    return torch.stack([zero if mu is None else mu for mu in means])


@torch.no_grad()
def _load_fedavg(backbone, states, device):
    average = {}
    for key, value in states[0].items():
        if value.dtype.is_floating_point:
            # Reduce on the same device and in the same client order as the eager path.
            average[key] = torch.stack([state[key].to(device) for state in states]).mean(0)
        else:
            average[key] = value
    backbone.load_state_dict(average)


@torch.no_grad()
def _evaluate_one_shot(backbone, head, test_loader, cfg):
    device = cfg.device
    head.eval()
    backbone.eval()
    tot = 0
    cor = 0
    run = 0.0
    dtype = _amp_dtype(device, cfg.use_amp, cfg.fast_gpu)
    with torch.no_grad():
        pbar = _tqdm(test_loader, "Head(EVAL real)", cfg.quiet)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).view(-1).long()
            with _autocast(dtype):
                z = F.normalize(backbone(x).float(), p=2, dim=1)
                logits = head(z)
                loss = F.cross_entropy(logits, y)
            bs = x.size(0)
            tot += bs
            run += loss.item() * bs
            cor += (logits.argmax(1) == y).sum().item()
            pbar.set_postfix(acc=f"{100*cor/max(1,tot):.2f}%")
    one_shot_test_acc = 100.0 * cor / max(1, tot)
    one_shot_test_loss = run / max(1, tot)
    return one_shot_test_acc, one_shot_test_loss


def _fit_client_features(cfg, Z, Y, num_classes, vpnca_options):
    if cfg.fit_mode == "vi_diag":
        return fit_feature_gaussians_vi_diag(Z, Y, num_classes, steps=cfg.num_svi_steps, lr=cfg.svi_lr, quiet=cfg.quiet)
    if cfg.fit_mode == "moments_full":
        return fit_feature_gaussians_fullrank(
            Z, Y, num_classes, ridge=cfg.ridge, shrink=cfg.shrink, tied_cov=cfg.use_tied_cov
        )
    if cfg.fit_mode == "vpnca_full":
        steps = min(cfg.vpnca_post_steps, 10) if cfg.debug else cfg.vpnca_post_steps
        return fit_feature_gaussians_vpnca_full(
            Z, Y, num_classes, **vpnca_options, steps=steps, lr=cfg.vpnca_post_lr,
            batch_size=cfg.batch_size, device=cfg.device, fast_gpu=cfg.fast_gpu,
        )
    raise ValueError("FIT_MODE must be 'vi_diag', 'moments_full' or 'vpnca_full'")


def _mixed_class_prior(counts, cfg):
    emp = torch.from_numpy(counts.astype(np.float32))
    emp = emp / max(1, emp.sum())
    uniform = torch.full_like(emp, 1.0 / len(counts))
    prior = cfg.prior_mix_beta * emp + (1 - cfg.prior_mix_beta) * uniform
    prior = torch.clamp(prior, cfg.prior_floor, cfg.prior_cap)
    prior = prior / prior.sum()
    return prior


def _fit_one_shot_head(cfg, agg, prior, client_gauss, num_classes, writer):
    device = cfg.device
    total_synth = int(cfg.per_class_synth * num_classes)
    # ---- One-shot synthetic loader ----
    synth_loader = make_synth_loader_weighted(
        agg, prior, total_synth, cfg.batch_size, device=device if cfg.fast_gpu else None,
    )

    # ---- Train one-shot head on synthetic features ----
    head = make_head(num_classes, cfg=cfg).to(device)
    opt_head = _adamw(head.parameters(), device=device, fast_gpu=cfg.fast_gpu,
                     lr=cfg.head_lr, weight_decay=cfg.head_wd)

    with torch.no_grad():
        avg_mu = _head_initial_means(agg, client_gauss)
        init_w = F.normalize(avg_mu, p=2, dim=1)
        if cfg.use_cosine_head and hasattr(head, "weight") and head.weight.shape == init_w.shape:
            head.weight.copy_(init_w.to(device))
            if getattr(head, "bias", None) is not None:
                head.bias.zero_()
        if (not cfg.use_cosine_head) and hasattr(head, "fc") and head.fc.weight.shape == init_w.shape:
            head.fc.weight.copy_(init_w.to(device))
            if head.fc.bias is not None:
                head.fc.bias.zero_()

    for ep in range(1, cfg.head_epochs + 1):
        head.train()
        total = 0
        run_loss = torch.zeros((), device=device) if cfg.fast_gpu else 0.0
        correct = torch.zeros((), device=device, dtype=torch.long) if cfg.fast_gpu else 0
        pbar = _tqdm(synth_loader, f"Head(SYN) ep={ep}/{cfg.head_epochs}", cfg.quiet)
        for z_cpu, y_cpu in pbar:
            z = z_cpu.to(device, non_blocking=True)
            y = y_cpu.to(device, non_blocking=True).view(-1).long()
            logits = head(z)
            loss = F.cross_entropy(logits, y, label_smoothing=cfg.label_smooth)

            opt_head.zero_grad(set_to_none=True)
            loss.backward()
            opt_head.step()

            bs = z.size(0)
            total += bs
            run_loss += (loss.detach() if cfg.fast_gpu else loss.item()) * bs
            if not cfg.quiet:
                matches = (logits.argmax(1) == y).sum()
                correct += matches if cfg.fast_gpu else matches.item()
                if not cfg.fast_gpu:
                    pbar.set_postfix(avg_loss=f"{run_loss / total:.4f}", acc=f"{100 * correct / total:.2f}%")
        average = _epoch_loss(run_loss, total, f"one-shot head epoch {ep}")
        if writer is not None:
            writer.add_scalar("oneshot/head_loss", average, ep)
            writer.flush()
        if not cfg.quiet:
            cfg.info(f"[Head(SYN) ep={ep:02d}] loss={average:.4f} acc={100 * int(correct) / max(1, total):.2f}%")
        if ep == 1 or ep % 10 == 0 or ep == cfg.head_epochs:
            emit_progress(cfg.progress_events, "oneshot_head", epoch=ep, epochs=cfg.head_epochs,
                          loss=average)

    return head


def _fit_and_evaluate_one_shot(
    cfg, global_backbone, agg, prior, client_gauss, num_classes, test_ds, writer, *, test_loader=None,
):
    head = _fit_one_shot_head(cfg, agg, prior, client_gauss, num_classes, writer)
    if test_loader is None:
        test_loader = _image_loader(test_ds, cfg, cfg.device)
    one_shot_test_acc, one_shot_test_loss = _evaluate_one_shot(global_backbone, head, test_loader, cfg)
    cfg.info(f"[One-shot Head EVAL] test_loss={one_shot_test_loss:.4f} test_acc={one_shot_test_acc:.2f}%")
    if writer is not None:
        writer.add_scalar("oneshot/test_acc", one_shot_test_acc, 0)
        writer.add_scalar("oneshot/test_loss", one_shot_test_loss, 0)

    return head, one_shot_test_acc, one_shot_test_loss, test_loader


@torch.no_grad()
def _initialize_task_rows(head, agg, classes):
    layer = head.fc if hasattr(head, "fc") else head
    for c in classes:
        if agg[c]:
            mean = torch.stack([mu for mu, _, _ in agg[c]]).mean(0)
            layer.weight[c].copy_(F.normalize(mean, dim=0))
            if getattr(layer, "bias", None) is not None:
                layer.bias[c].zero_()


def _upload_task_features(
    cfg, backbone, agg, seen_counts, train_ds, train_labels, partitions, resident_train,
    task, classes, vpnca_options,
):
    participating = []
    num_uploads = 0
    device = cfg.device
    current = np.isin(train_labels, classes)
    for cid, partition in enumerate(partitions):
        indices = partition[current[partition]]
        if not indices.size:
            continue
        participating.append(cid)
        if resident_train is not None:
            loader = ResidentBatches(
                *resident_train, cfg.batch_size, image_batches=True,
                indices=torch.as_tensor(indices, dtype=torch.long, device=device),
            )
        else:
            loader = DataLoader(
                Subset(train_ds, indices), batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                pin_memory=torch.device(device).type == "cuda",
            )
        Z, Y = collect_embeddings(
            backbone, loader, normalize=True, device=device, use_amp=cfg.use_amp, fast_gpu=cfg.fast_gpu,
        )
        task_ids = torch.as_tensor(classes, dtype=torch.long, device=Y.device)
        local_labels = torch.searchsorted(task_ids, Y)
        counts = local_labels.bincount(minlength=len(classes)).tolist()
        mu, L = _fit_client_features(cfg, Z, local_labels, len(classes), vpnca_options)
        for index, (c, count) in enumerate(zip(classes, counts, strict=True)):
            if count:
                agg[c].append((mu[index].cpu(), L[index].cpu(), count))
                seen_counts[c] += count
                num_uploads += 1
    return {
        "round": task + 1,
        "task": task,
        "classes": classes,
        "participating_clients": participating,
        "num_uploads": num_uploads,
    }


def _run(cfg: VCLConfig, *, writer=None) -> dict[str, Any]:
    set_seed(cfg.seed)
    device = cfg.device
    pin_memory = torch.device(device).type == "cuda"
    fast_cuda = cfg.fast_gpu and pin_memory

    def make_backbone():
        return MobileNetAttentionEmbedder(
            cfg.embed_dim, cfg.backbone_trainable, in_channels=3, fix_bn=cfg.fix_bn,
        )

    def new_backbone():
        model = make_backbone().to(device)
        return model.to(memory_format=torch.channels_last) if fast_cuda else model

    cfg.info(f"Using device: {device} | preset={cfg.preset} | fix_bn={cfg.fix_bn} | "
          f"fix_dirichlet={cfg.fix_dirichlet} | kd_seen_only={cfg.kd_seen_only} | "
          f"per_class_synth={cfg.per_class_synth} | debug={cfg.debug}")

    train_ds, val_ds, test_ds, y_train_all, _in_ch, num_classes = build_medmnist(
        cfg.dataset, data_root=cfg.data_root, **({"quiet": True} if cfg.quiet else {})
    )
    if cfg.debug:
        train_ds = _make_debug_subset(
            train_ds, max_samples=max(400, cfg.num_clients * 40), seed=cfg.seed, labels=y_train_all
        )
        val_ds = _make_debug_subset(val_ds, max_samples=160, seed=cfg.seed)
        test_ds = _make_debug_subset(test_ds, max_samples=240, seed=cfg.seed)
    y_train_all = _extract_ds_labels(train_ds)
    resident_train = _resident_images(train_ds, device) if cfg.fast_gpu and _has_raw_images(train_ds) else None
    frozen = cfg.fed_mode == "frozen_shared"
    resident_val = _resident_images(val_ds, device) if resident_train is not None and not frozen else None

    min_size = min(cfg.min_size, max(5, len(y_train_all) // (cfg.num_clients * 4))) if cfg.debug else cfg.min_size

    # ---- partition train across clients ----
    if cfg.partition_mode == "dirichlet":
        tr_part = DirichletPartitioner(
            y_train_all, cfg.num_clients, cfg.alpha,
            min_size=min_size, seed=cfg.seed, fix_dirichlet=cfg.fix_dirichlet
        )
    elif cfg.partition_mode == "iid_uniform":
        tr_part = IIDUniformPartitioner(num_samples=len(y_train_all), num_partitions=cfg.num_clients, seed=cfg.seed)
    elif cfg.partition_mode == "iid_stratified":
        tr_part = IIDStratifiedPartitioner(labels=y_train_all, num_partitions=cfg.num_clients, seed=cfg.seed)
    else:
        raise ValueError(f"Unknown PARTITION_MODE: {cfg.partition_mode}")

    # split VAL across clients
    val_idx_all = np.arange(len(val_ds))
    val_splits = np.array_split(val_idx_all, cfg.num_clients)

    strict = cfg.cl_protocol == "strict_no_leak"
    task_splits = build_class_incremental_tasks(num_classes, cfg.num_tasks) if strict else None
    backbone_classes = task_splits[0] if strict else None
    participating = [] if strict else None
    partitions = []
    if strict:
        task0_train = np.isin(y_train_all, backbone_classes)
        task0_val = np.isin(_extract_ds_labels(val_ds), backbone_classes)

    client_tr_loaders, client_va_loaders = [], []
    client_label_counts: list[np.ndarray] = []

    for cid in range(cfg.num_clients):
        tr_idx = tr_part.load_partition(cid)
        va_idx = val_splits[cid].tolist()
        if strict:
            partition = np.asarray(tr_idx, dtype=int)
            partitions.append(partition)
            tr_idx = partition[task0_train[partition]].tolist()
            va_idx = [idx for idx in va_idx if task0_val[idx]]
        counts = np.bincount(y_train_all[tr_idx], minlength=num_classes)
        cfg.info(f"[Client {cid}] Train class distribution:", {i: int(c) for i, c in enumerate(counts) if c > 0})
        client_label_counts.append(counts)
        if strict and not tr_idx:
            client_tr_loaders.append(None)
            client_va_loaders.append(None)
            continue
        if strict:
            participating.append(cid)
        if resident_train is not None:
            loader_tr = ResidentBatches(
                *resident_train, cfg.batch_size, indices=torch.as_tensor(tr_idx, dtype=torch.long, device=device),
                balanced=not frozen, image_batches=True,
            )
            loader_va = None if resident_val is None else ResidentBatches(
                *resident_val, cfg.batch_size, indices=torch.as_tensor(va_idx, dtype=torch.long, device=device),
                image_batches=True,
            )
        elif frozen:
            loader_tr = DataLoader(
                Subset(train_ds, tr_idx), batch_size=cfg.batch_size,
                num_workers=cfg.num_workers, pin_memory=pin_memory,
            )
            loader_va = None
        else:
            loader_tr, loader_va = make_client_loaders(
                train_ds, val_ds, tr_idx, va_idx,
                batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=pin_memory,
            )
        client_tr_loaders.append(loader_tr)
        client_va_loaders.append(loader_va)

    if strict and not participating:
        raise RuntimeError("No clients have Task 0 training examples")

    client_kl: dict[str, float] = {}
    if cfg.print_kl:
        global_counts = sum(client_label_counts)
        global_freq = global_counts / max(1, global_counts.sum())
        for cid, cnt in enumerate(client_label_counts):
            freq = cnt / max(1, cnt.sum())
            dkl = kl_div(freq, global_freq)
            client_kl[str(cid)] = dkl
            cfg.info(f"[Client {cid}] KL(freq || global) = {dkl:.6f}")

    cfg.info(f"\nDataset: {cfg.dataset} | embed_dim={cfg.embed_dim} | num_classes={num_classes} | num_clients={cfg.num_clients} | "
          f"alpha={cfg.alpha} | rounds={cfg.num_rounds} | partition={cfg.partition_mode}")
    cfg.info(f"Local LR={cfg.lr_emb:g} | FIT_MODE={cfg.fit_mode} | head={'cosine' if cfg.use_cosine_head else 'linear'}")

    # ---- Local training ----
    vpnca_options = {
        "mc_samples": cfg.vpnca_mc_samples,
        "prior_std": cfg.resolved_vpnca_prior_std,
        "init_sigma": cfg.vpnca_init_sigma,
        "kl_weight": cfg.vpnca_kl_weight,
        "scale": cfg.vpnca_scale,
    }
    agg: dict[int, list[tuple[torch.Tensor, torch.Tensor, int]]] = {c: [] for c in range(num_classes)}
    client_gauss = [] if cfg.fed_mode == "fedavg" and not strict else None
    seen_counts = np.zeros(num_classes, dtype=np.int64)
    task_upload_rounds = []

    def upload_task(task, classes):
        task_upload_rounds.append(_upload_task_features(
            cfg, global_backbone, agg, seen_counts, train_ds, y_train_all,
            partitions, resident_train, task, classes, vpnca_options,
        ))
    drift_diagnostics = None

    def store_upload(cid, gaussians):
        mu, L = gaussians
        if client_gauss is not None:
            client_gauss.append(gaussians)
        for c in np.flatnonzero(client_label_counts[cid]):
            agg[c].append((mu[c].cpu(), L[c].cpu(), int(client_label_counts[cid][c])))

    if cfg.fed_mode == "fedavg":
        states = _train_client_backbones(
            cfg, make_backbone, new_backbone, client_tr_loaders, client_va_loaders,
            client_label_counts, num_classes, vpnca_options, writer=writer,
            participating=participating, backbone_classes=backbone_classes,
        )
        emit_progress(cfg.progress_events, "fedavg")
        global_backbone = new_backbone()
        _load_fedavg(global_backbone, states, device)
    else:
        global_backbone = new_backbone()

    if cfg.fed_mode == "no_fedavg_drift":
        init_state = _backbone_snapshot(global_backbone)
        initial_parameters = _parameter_vector(global_backbone)
        client_parameters = []
        client0_state = None

        def record_local(cid, backbone, gaussians):
            nonlocal client0_state
            store_upload(cid, gaussians)
            # Keep these snapshots local to the diagnostics. The heads receive only class uploads.
            client_parameters.append(_parameter_vector(backbone))
            if cid == 0:
                client0_state = _backbone_snapshot(backbone)

        _train_client_backbones(
            cfg, make_backbone, new_backbone, client_tr_loaders, client_va_loaders,
            client_label_counts, num_classes, vpnca_options, writer=writer,
            shared_init=(global_backbone, init_state), record_local=record_local,
        )
        global_backbone.load_state_dict(init_state)
        drift_diagnostics = _drift_diagnostics(agg, initial_parameters, client_parameters)
    elif frozen or strict:
        global_backbone.requires_grad_(False).eval()

    if not strict:
        emit_progress(cfg.progress_events, "gaussians")
        if cfg.fit_mode != "local_vpnca":
            for cid in range(cfg.num_clients):
                feature_loader = client_tr_loaders[cid]
                if cfg.fit_mode == "vpnca_full" and not frozen and isinstance(feature_loader, ResidentBatches):
                    feature_loader = ResidentBatches(
                        feature_loader.x, feature_loader.y, cfg.batch_size,
                        indices=feature_loader.indices, image_batches=True,
                    )
                elif cfg.fit_mode == "vpnca_full" and not frozen:
                    # Traverse the underlying subset once so replacement sampling cannot omit rare classes.
                    feature_loader = DataLoader(
                        feature_loader.dataset, batch_size=cfg.batch_size,
                        num_workers=cfg.num_workers, pin_memory=pin_memory,
                    )
                Zc, Yc = collect_embeddings(
                    global_backbone, feature_loader, normalize=True, device=device, use_amp=cfg.use_amp,
                    fast_gpu=cfg.fast_gpu
                )
                mu, L = _fit_client_features(cfg, Zc, Yc, num_classes, vpnca_options)
                store_upload(cid, (mu, L))

        # ---- Prior ----
        total_counts = np.zeros(num_classes, dtype=np.int64)
        for cnt in client_label_counts:
            total_counts += cnt
        prior = _mixed_class_prior(total_counts, cfg)
        cfg.info("Mixed class prior:", {i: f"{prior[i].item():.4f}" for i in range(num_classes)})

    if strict:
        test_loader = _image_loader(test_ds, cfg, device)
        cl_result = run_continual_shared_head(
            global_backbone, agg, None, val_ds, test_ds, num_classes, None, cfg,
            test_loader=test_loader, writer=writer, task_splits=task_splits,
            upload_task=upload_task, seen_counts=seen_counts,
        )
        prior = _mixed_class_prior(seen_counts, cfg)
        with torch.random.fork_rng(devices=[torch.device(device)] if pin_memory else []):
            head, one_shot_test_acc, one_shot_test_loss, test_loader = _fit_and_evaluate_one_shot(
                cfg, global_backbone, agg, prior, None, num_classes, test_ds, writer,
                test_loader=test_loader,
            )
    else:
        head, one_shot_test_acc, one_shot_test_loss, test_loader = _fit_and_evaluate_one_shot(
            cfg, global_backbone, agg, prior, client_gauss, num_classes, test_ds, writer,
        )
        cl_result = run_continual_shared_head(
            global_backbone=global_backbone, agg=agg, prior=prior, val_ds=val_ds, test_ds=test_ds,
            num_classes=num_classes, client_gauss=client_gauss, cfg=cfg, test_loader=test_loader, writer=writer,
        )

    # ---- Final metrics ----
    communication_rounds = len(task_splits) if strict else 1
    overall = cl_result["overall_test_acc"] if cl_result else one_shot_test_acc
    if writer is not None:
        final_metrics = {"overall_test_acc": overall, "communication_rounds": communication_rounds}
        final_step = cfg.num_tasks - 1
        if cl_result is not None:
            final_step = len(cl_result["task_splits"]) - 1
            for mode in ("class_il", "task_il"):
                for metric in ("avg_acc", "avg_forgetting"):
                    final_metrics[f"{mode}_{metric}"] = cl_result[mode][metric]
        for metric, value in final_metrics.items():
            writer.add_scalar(f"summary/{metric}", value, final_step)
        writer.add_hparams(
            {key: value for key, value in cfg.to_dict().items() if isinstance(value, (bool, int, float, str))},
            {f"hparam/{key}": value for key, value in final_metrics.items()},
            run_name=".",
        )

    if drift_diagnostics is not None:
        # Evaluate the diagnostic after the primary metrics. A DataLoader iterator
        # can consume the CPU RNG even with sequential sampling.
        with torch.random.fork_rng(devices=[torch.device(device)] if pin_memory else []):
            global_backbone.load_state_dict(client0_state)
            try:
                client0_acc, _ = _evaluate_one_shot(global_backbone, head, test_loader, cfg)
            finally:
                global_backbone.load_state_dict(init_state)
        drift_diagnostics["client0_backbone_one_shot_acc"] = client0_acc
        if writer is not None:
            for key, value in drift_diagnostics.items():
                if value is not None:
                    writer.add_scalar(f"k1_drift/{key}", value, 0)

    cfg.info("Federated one-shot + continual evaluation done.")
    return {
        "seed": cfg.seed,
        "preset": cfg.preset,
        "config": cfg.to_dict(),
        "client_kl": client_kl,
        "communication_rounds": communication_rounds,
        **({"k5_protocol": {
            "communication_rounds": communication_rounds,
            "backbone_train_classes": backbone_classes,
            "round0_participating_clients": participating,
            "task_upload_rounds": task_upload_rounds,
        }} if strict else {}),
        **({"k1_drift_diagnostics": drift_diagnostics} if drift_diagnostics is not None else {}),
        "one_shot_test_loss": float(one_shot_test_loss),
        "one_shot_test_acc": float(one_shot_test_acc),
        "overall_test_acc": overall,
        "class_il": cl_result["class_il"] if cl_result else None,
        "task_il": cl_result["task_il"] if cl_result else None,
        "class_il_acc_matrix": cl_result["class_il_acc_matrix"] if cl_result else None,
        "task_il_acc_matrix": cl_result["task_il_acc_matrix"] if cl_result else None,
        "task_splits": cl_result["task_splits"] if cl_result else None,
    }


if __name__ == "__main__":
    main()
