import math
import os
import random
import sys
from dataclasses import dataclass, asdict
from typing import Tuple, List, Dict, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, Subset, WeightedRandomSampler
from tqdm import tqdm

try:
    from torchvision import transforms as T
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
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
    debug: bool = False
    local_loss: str = "ce"
    vpnca_mc_samples: int = 5
    vpnca_prior_std: Optional[float] = None
    vpnca_init_sigma: float = 0.05
    vpnca_kl_weight: float = 1.0
    vpnca_scale: float = 1.0
    vpnca_post_steps: int = 200
    vpnca_post_lr: float = 0.01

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

        return base

    @property
    def resolved_vpnca_prior_std(self) -> float:
        if self.vpnca_prior_std is None:
            return 1 / math.sqrt(self.embed_dim)
        return float(self.vpnca_prior_std)

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "vpnca_prior_std": self.resolved_vpnca_prior_std}


# =========================================================
# Utils
# =========================================================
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
        for batch in loader:
            yield batch


def mask_logits_to_classes(logits: torch.Tensor, class_ids: List[int]) -> torch.Tensor:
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
    seen_classes: List[int],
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
def build_medmnist(name: str, data_root: str = "./data"):
    if T is None:
        raise ImportError("torchvision is required to build MedMNIST transforms.")
    from medmnist import INFO, TissueMNIST, PathMNIST, OrganAMNIST, OrganSMNIST, OCTMNIST, DermaMNIST, BloodMNIST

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

    def _extract_labels(ds):
        ys = []
        for i in range(len(ds)):
            y = ds[i][1]
            if np.ndim(y) > 0:
                y = y[0]
            ys.append(int(y))
        return np.array(ys, dtype=int)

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

    def load_partition(self, cid: int) -> List[int]:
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

    def load_partition(self, cid: int) -> List[int]:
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
        self._buckets: Optional[List[List[int]]] = None
        if self.fix_dirichlet:
            self._buckets = self._build_fixed_buckets()

    def _build_fixed_buckets(self) -> List[List[int]]:
        if len(self.labels) < self.num_partitions * self.min_size:
            raise ValueError(
                f"Cannot partition {len(self.labels)} samples into {self.num_partitions} "
                f"clients with min_size={self.min_size}."
            )
        rng = np.random.default_rng(self.seed)
        indices_by_c = {c: np.where(self.labels == c)[0] for c in self.classes}

        for _ in range(self.max_retries):
            buckets: List[List[int]] = [[] for _ in range(self.num_partitions)]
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

    def load_partition(self, cid: int) -> List[int]:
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
        base_model: Optional[nn.Module] = None,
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
        attn_out, _ = self.attn(f_flat, f_flat, f_flat)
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
class VariationalProxyNCA(nn.Module):
    """Cosine classifier with a full-covariance Gaussian proxy per class."""
    def __init__(
        self, num_classes: int, embed_dim: int, mc_samples: int = 5,
        prior_std: Optional[float] = None, init_sigma: float = 0.05,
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
        with torch.autocast(z.device.type, enabled=False):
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
        with torch.autocast(z.device.type, enabled=False):
            logits = self.scale * (
                F.normalize(z.float(), dim=-1) @ F.normalize(self.mu.float(), dim=-1).T
            )
            return F.cross_entropy(logits, y.reshape(-1))

    @torch.no_grad()
    def export_gaussians(self, present_classes) -> Tuple[torch.Tensor, torch.Tensor]:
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


def make_head(num_classes: int, cfg: Optional[VCLConfig] = None) -> nn.Module:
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

    labels = np.array([
        int(train_ds[i][1] if np.ndim(train_ds[i][1]) == 0 else train_ds[i][1][0])
        for i in train_idx
    ])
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
    backbone: nn.Module,
    clf: nn.Module,
    train_loader,
    val_loader,
    epochs: int = EPOCHS_EMB,
    lr: float = LR_EMB,
    device: str = DEVICE,
    use_amp: bool = False,
):
    backbone.to(device)
    clf.to(device)

    amp_enabled = bool(use_amp and str(device).startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    params = list(backbone.parameters()) + list(clf.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    best_val = float("inf")

    for ep in range(1, epochs + 1):
        backbone.train()
        clf.train()
        loss_accum = 0.0
        n = 0
        pbar = tqdm(train_loader, desc=f"Train CE ep={ep}", ncols=0, leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).view(-1).long()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                z = backbone(x)
                logits = clf(z)
                loss = F.cross_entropy(logits, y)

            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            bs = x.size(0)
            loss_accum += loss.item() * bs
            n += bs
            pbar.set_postfix(loss=f"{loss_accum / max(1, n):.4f}")
        print(f"[Local train] ep={ep} loss={loss_accum / max(1, n):.4f}")

        backbone.eval()
        clf.eval()
        val_loss = 0.0
        m = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True).view(-1).long()
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    z = backbone(x)
                    logits = clf(z)
                    val = F.cross_entropy(logits, y).item()
                bs = x.size(0)
                val_loss += val * bs
                m += bs
        val_loss /= max(1, m)
        print(f"[Local val] ep={ep} val_loss={val_loss:.4f}")
        best_val = min(best_val, val_loss)

    print(f"Best local val_loss={best_val:.4f}")


def train_embedder_vpnca(
    backbone, vpnca, train_loader, val_loader, present_classes, num_client_samples,
    epochs=EPOCHS_EMB, lr=LR_EMB, device=DEVICE, use_amp=False,
):
    backbone.to(device)
    vpnca.to(device)
    present_classes = torch.as_tensor(present_classes, dtype=torch.long, device=device)
    amp_enabled = bool(use_amp and torch.device(device).type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    params = list(backbone.parameters()) + list(vpnca.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    for epoch in range(1, epochs + 1):
        # MobileNetAttentionEmbedder.train() keeps BatchNorm2d in eval with fix_bn.
        backbone.train()
        vpnca.train()
        total_loss, count = 0.0, 0
        for x, y in tqdm(train_loader, desc=f"Train VPNCA ep={epoch}", ncols=0, leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).view(-1).long()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                z = backbone(x)
            loss = vpnca(z, y, present_classes, num_client_samples)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite VPNCA loss in epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # GradScaler tracks AMP overflow during unscale_. Skip a nonfinite norm.
            grad_norm = torch.nn.utils.clip_grad_norm_(
                params, max_norm=5.0, error_if_nonfinite=not amp_enabled,
            )
            if not amp_enabled or torch.isfinite(grad_norm):
                scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * y.numel()
            count += y.numel()
        print(f"[Local VPNCA train] ep={epoch} loss={total_loss / max(1, count):.4f}")

        backbone.eval()
        vpnca.eval()
        total_loss, count = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True).view(-1).long()
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    z = backbone(x)
                loss = vpnca.eval_loss(z, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite VPNCA validation loss in epoch {epoch}")
                total_loss += loss.item() * y.numel()
                count += y.numel()
        print(f"[Local VPNCA val] ep={epoch} val_loss={total_loss / max(1, count):.4f}")


# =========================================================
# Collect embeddings from a backbone
# =========================================================
def collect_embeddings(
    backbone,
    loader,
    normalize: bool = True,
    device: Optional[str] = None,
    use_amp: bool = False,
):
    if device is None:
        device = str(next(backbone.parameters()).device)
    amp_enabled = bool(use_amp and str(device).startswith("cuda"))
    backbone.eval()
    Z, Y = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.view(-1).long()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                z = backbone(x)
            z = z.float()
            if normalize:
                z = F.normalize(z, p=2, dim=1)
            Z.append(z.cpu())
            Y.append(y.cpu())
    return torch.cat(Z, 0), torch.cat(Y, 0)


def fit_feature_gaussians_vpnca_full(
    Z, Y, num_classes, *, mc_samples=5, prior_std=None, init_sigma=0.05,
    kl_weight=1.0, scale=1.0, steps=200, lr=0.01, batch_size=None, device=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit full Gaussian proxies to normalized features in the FedAvg space."""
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
            vpnca.mu[cls] = Z[Y == cls].mean(dim=0)
    optimizer = torch.optim.AdamW(vpnca.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        z, y = Z, Y
        if batch_size is not None and batch_size < n_samples:
            indices = torch.randint(n_samples, (batch_size,), device=Z.device)
            z, y = Z[indices], Y[indices]
        optimizer.zero_grad(set_to_none=True)
        loss = vpnca(z, y, present_classes, n_samples)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite VPNCA post-fit loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vpnca.parameters(), max_norm=5.0, error_if_nonfinite=True)
        optimizer.step()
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
) -> Tuple[torch.Tensor, torch.Tensor]:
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
    for step in tqdm(range(steps), desc="SVI fit diag Gaussians", ncols=0, leave=False):
        loss = svi.step()
        if (step + 1) % 200 == 0 or step == 0:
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
) -> Tuple[torch.Tensor, torch.Tensor]:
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
def make_synth_loader_weighted(
    agg: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, int]]],
    class_prior: torch.Tensor,
    total_synth: int,
    batch_size: int = BATCH_SIZE,
):
    Xs, Ys = [], []
    C = class_prior.numel()
    pr = class_prior.cpu().numpy()

    for c in range(C):
        items = agg.get(c, [])
        if len(items) == 0:
            continue
        n_c = max(1, int(round(total_synth * pr[c])))
        cnts = np.array([w for (_, _, w) in items], dtype=np.float64)
        cnts = cnts / (cnts.sum() + 1e-12)
        alloc = np.random.multinomial(n_c, cnts)

        for (mu_c, L_c, _), k in zip(items, alloc):
            if k <= 0:
                continue
            eps = torch.randn(k, mu_c.numel())
            x = eps @ L_c.T + mu_c
            x = F.normalize(x, p=2, dim=1)
            y = torch.full((k,), c, dtype=torch.long)
            Xs.append(x)
            Ys.append(y)

    if not Xs:
        raise RuntimeError("No synthetic samples generated.")
    X = torch.cat(Xs, 0)
    Y = torch.cat(Ys, 0)

    ds = TensorDataset(X, Y)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      num_workers=N_WORKERS, pin_memory=False, drop_last=False)


def make_synth_loader_weighted_subset(
    agg: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, int]]],
    class_ids: List[int],
    class_prior: torch.Tensor,
    total_synth: int,
    batch_size: int = BATCH_SIZE,
):
    Xs, Ys = [], []
    pr = class_prior.detach().cpu().numpy()
    pr = pr / (pr.sum() + 1e-12)

    for j, c_global in enumerate(class_ids):
        items = agg.get(int(c_global), [])
        if len(items) == 0:
            continue

        n_c = max(1, int(round(total_synth * pr[j])))

        cnts = np.array([w for (_, _, w) in items], dtype=np.float64)
        cnts = cnts / (cnts.sum() + 1e-12)
        alloc = np.random.multinomial(n_c, cnts)

        for (mu_c, L_c, _), k in zip(items, alloc):
            if k <= 0:
                continue
            eps = torch.randn(k, mu_c.numel())
            x = eps @ L_c.T + mu_c
            x = F.normalize(x, p=2, dim=1)
            y = torch.full((k,), int(c_global), dtype=torch.long)
            Xs.append(x)
            Ys.append(y)

    if not Xs:
        raise RuntimeError("No synthetic samples generated for subset (agg missing those classes).")

    X = torch.cat(Xs, 0)
    Y = torch.cat(Ys, 0)
    ds = TensorDataset(X, Y)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      num_workers=N_WORKERS, pin_memory=False, drop_last=False)


# =========================================================
# Continual helpers + evaluation
# =========================================================
def build_class_incremental_tasks(num_classes: int, num_tasks: int) -> List[List[int]]:
    num_tasks = max(1, min(num_tasks, num_classes))
    classes = np.arange(num_classes)
    splits = np.array_split(classes, num_tasks)
    return [split.astype(int).tolist() for split in splits]


def make_task_subset_indices(ds, cls_ids: List[int]) -> List[int]:
    cls_set = set(int(c) for c in cls_ids)
    indices = []
    for i in range(len(ds)):
        _, y = ds[i]
        y_int = int(y if np.ndim(y) == 0 else y[0])
        if y_int in cls_set:
            indices.append(i)
    return indices


def eval_class_il_on_subset(
    backbone,
    head,
    ds,
    eval_class_ids: List[int],
    logit_class_ids: Optional[List[int]] = None,
    batch_size: int = BATCH_SIZE,
    num_workers: int = N_WORKERS,
    pin_memory: bool = PIN,
    device: Optional[str] = None,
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


def compute_cl_metrics(acc_matrix: np.ndarray) -> Dict[str, Any]:
    """Compute AvgAcc (mean final accuracy across tasks) and Forgetting per paper Section 4."""
    T_tasks = acc_matrix.shape[0]
    avg_acc = float(np.mean(acc_matrix[T_tasks - 1, :]))
    per_task_forgetting: List[float] = []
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
    agg: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, int]]],
    prior: torch.Tensor,
    val_ds,
    test_ds,
    num_classes: int,
    client_gauss: List[Tuple[torch.Tensor, torch.Tensor]],
    cfg: Optional[VCLConfig] = None,
) -> Optional[Dict[str, Any]]:
    if cfg is None:
        cfg = VCLConfig.from_preset("original")

    if not cfg.use_continual_fed:
        print("[Continual] disabled.")
        return None

    device = next(global_backbone.parameters()).device
    pin_memory = (device.type == "cuda")
    global_backbone.eval()
    for p in global_backbone.parameters():
        p.requires_grad = False

    task_splits = build_class_incremental_tasks(num_classes, cfg.num_tasks)
    num_tasks = len(task_splits)

    print("\n=== Continual federated evaluation (single-head class-incremental) ===")
    for t, cls_ids in enumerate(task_splits):
        print(f"[Task {t}] classes: {cls_ids}")

    # -------------------------------------------------
    # Accuracy matrices A_{t,k} for Class-IL and Task-IL
    # -------------------------------------------------
    class_il_acc_matrix = np.zeros((num_tasks, num_tasks), dtype=np.float32)
    task_il_acc_matrix = np.zeros((num_tasks, num_tasks), dtype=np.float32)

    head = make_head(num_classes, cfg=cfg).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.head_lr, weight_decay=cfg.head_wd)

    # init head from average mu
    with torch.no_grad():
        avg_mu = torch.stack([m for m, _ in client_gauss]).mean(0)
        init_w = F.normalize(avg_mu, p=2, dim=1)
        if cfg.use_cosine_head and hasattr(head, "weight") and head.weight.shape == init_w.shape:
            head.weight.copy_(init_w.to(device))
            if getattr(head, "bias", None) is not None:
                head.bias.zero_()
        elif hasattr(head, "fc") and head.fc.weight.shape == init_w.shape:
            head.fc.weight.copy_(init_w.to(device))
            if head.fc.bias is not None:
                head.fc.bias.zero_()

    seen_classes: List[int] = []

    # =========================================================
    # Continual training loop
    # =========================================================
    for task_id, cls_ids in enumerate(task_splits):
        cls_ids = list(map(int, cls_ids))
        print(f"\n--- Task {task_id} --- classes={cls_ids}")

        teacher = make_head(num_classes, cfg=cfg).to(device)
        teacher.load_state_dict(head.state_dict())
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

        # Current task synthetic data
        prior_task = prior[cls_ids]
        prior_task = prior_task / prior_task.sum().clamp_min(1e-8)
        synth_loader = make_synth_loader_weighted_subset(
            agg, cls_ids, prior_task,
            cfg.per_class_synth * len(cls_ids),
            cfg.batch_size
        )

        # Replay loader
        replay_iter = None
        if len(seen_classes) > 0:
            prior_old = prior[seen_classes]
            prior_old = prior_old / prior_old.sum().clamp_min(1e-8)
            replay_loader = make_synth_loader_weighted_subset(
                agg, seen_classes, prior_old,
                cfg.replay_per_old_class * len(seen_classes),
                cfg.batch_size
            )
            replay_iter = cycle_loader(replay_loader)

        # ---- Train head ----
        for ep in range(cfg.head_epochs):
            head.train()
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

        # Update seen classes
        for c in cls_ids:
            if c not in seen_classes:
                seen_classes.append(c)

        # =====================================================
        # Evaluate on all learned tasks (Class-IL and Task-IL)
        # =====================================================
        for k in range(task_id + 1):
            acc_cil = eval_class_il_on_subset(
                global_backbone,
                head,
                test_ds,
                eval_class_ids=task_splits[k],
                logit_class_ids=seen_classes,
                batch_size=cfg.batch_size,
                num_workers=cfg.num_workers,
                pin_memory=pin_memory,
                device=str(device),
                use_amp=cfg.use_amp,
            )
            acc_til = eval_class_il_on_subset(
                global_backbone,
                head,
                test_ds,
                eval_class_ids=task_splits[k],
                logit_class_ids=task_splits[k],
                batch_size=cfg.batch_size,
                num_workers=cfg.num_workers,
                pin_memory=pin_memory,
                device=str(device),
                use_amp=cfg.use_amp,
            )
            class_il_acc_matrix[task_id, k] = acc_cil
            task_il_acc_matrix[task_id, k] = acc_til
            print(f"[Task {task_id}] TEST acc on Task {k}: Class-IL={acc_cil:.2f}% | Task-IL={acc_til:.2f}%")

    # =========================================================
    # FINAL TEST (overall accuracy)
    # =========================================================
    print("\n=== FINAL TEST ===")
    overall = eval_class_il_on_subset(
        global_backbone,
        head,
        test_ds,
        eval_class_ids=list(range(num_classes)),
        logit_class_ids=list(range(num_classes)),
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        device=str(device),
        use_amp=cfg.use_amp,
    )
    print(f"[FINAL TEST] overall acc={overall:.2f}% (class-IL, all classes)")

    class_il_metrics = compute_cl_metrics(class_il_acc_matrix)
    task_il_metrics = compute_cl_metrics(task_il_acc_matrix)

    print("\n=== Class-IL Summary (Section 4) ===")
    print(f"Class-IL AvgAcc: {class_il_metrics['avg_acc']:.2f}% | AvgForgetting: {class_il_metrics['avg_forgetting']:.2f}%")
    for i, f in enumerate(class_il_metrics["per_task_forgetting"]):
        print(f"  Task {i} Class-IL forgetting: {f:.2f}%")

    print("\n=== Task-IL Summary (side-by-side) ===")
    print(f"Task-IL  AvgAcc: {task_il_metrics['avg_acc']:.2f}% | AvgForgetting: {task_il_metrics['avg_forgetting']:.2f}%")
    for i, f in enumerate(task_il_metrics["per_task_forgetting"]):
        print(f"  Task {i} Task-IL  forgetting: {f:.2f}%")

    return {
        "head": head,
        "task_splits": task_splits,
        "overall_test_acc": float(overall),
        "class_il_acc_matrix": class_il_acc_matrix.tolist(),
        "task_il_acc_matrix": task_il_acc_matrix.tolist(),
        "class_il": class_il_metrics,
        "task_il": task_il_metrics,
    }


def _extract_ds_labels(ds) -> np.ndarray:
    """Extract integer labels from a dataset without triggering transforms if .labels exists."""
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


def _make_debug_subset(ds, max_samples: int = 400, seed: int = 42, labels: Optional[np.ndarray] = None):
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
def main(cfg: Optional[VCLConfig] = None) -> Dict[str, Any]:
    if cfg is None:
        cfg = VCLConfig.from_preset("original")

    set_seed(cfg.seed)
    device = cfg.device
    pin_memory = (device == "cuda")
    print(f"Using device: {device} | preset={cfg.preset} | fix_bn={cfg.fix_bn} | "
          f"fix_dirichlet={cfg.fix_dirichlet} | kd_seen_only={cfg.kd_seen_only} | "
          f"per_class_synth={cfg.per_class_synth} | debug={cfg.debug}")

    train_ds, val_ds, test_ds, y_train_all, in_ch, num_classes = build_medmnist(
        cfg.dataset, data_root=cfg.data_root
    )
    if cfg.debug:
        train_ds = _make_debug_subset(
            train_ds, max_samples=max(400, cfg.num_clients * 40), seed=cfg.seed, labels=y_train_all
        )
        val_ds = _make_debug_subset(val_ds, max_samples=160, seed=cfg.seed)
        test_ds = _make_debug_subset(test_ds, max_samples=240, seed=cfg.seed)
        y_train_all = np.array([
            int(train_ds[i][1] if np.ndim(train_ds[i][1]) == 0 else train_ds[i][1][0])
            for i in range(len(train_ds))
        ], dtype=int)

    total_synth = int(cfg.per_class_synth * num_classes)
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

    client_tr_loaders, client_va_loaders = [], []
    client_label_counts: List[np.ndarray] = []

    for cid in range(cfg.num_clients):
        tr_idx = tr_part.load_partition(cid)
        va_idx = val_splits[cid].tolist()
        loader_tr, loader_va = make_client_loaders(
            train_ds, val_ds, tr_idx, va_idx,
            batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=pin_memory
        )
        client_tr_loaders.append(loader_tr)
        client_va_loaders.append(loader_va)

        ys = [int(train_ds[i][1] if np.ndim(train_ds[i][1]) == 0 else train_ds[i][1][0]) for i in tr_idx]
        counts = np.bincount(np.array(ys), minlength=num_classes)
        print(f"[Client {cid}] Train class distribution:", {i: int(c) for i, c in enumerate(counts) if c > 0})
        client_label_counts.append(counts)

    client_kl: Dict[str, float] = {}
    if cfg.print_kl:
        global_counts = sum(client_label_counts)
        global_freq = global_counts / max(1, global_counts.sum())
        for cid, cnt in enumerate(client_label_counts):
            freq = cnt / max(1, cnt.sum())
            dkl = kl_div(freq, global_freq)
            client_kl[str(cid)] = dkl
            print(f"[Client {cid}] KL(freq || global) = {dkl:.6f}")

    print(f"\nDataset: {cfg.dataset} | embed_dim={cfg.embed_dim} | num_classes={num_classes} | num_clients={cfg.num_clients} | "
          f"alpha={cfg.alpha} | rounds={cfg.num_rounds} | partition={cfg.partition_mode}")
    print(f"Local LR={cfg.lr_emb:g} | FIT_MODE={cfg.fit_mode} | head={'cosine' if cfg.use_cosine_head else 'linear'}")

    if cfg.local_loss not in ("ce", "vpnca"):
        raise ValueError("local_loss must be 'ce' or 'vpnca'")
    vpnca_options = {
        "mc_samples": cfg.vpnca_mc_samples,
        "prior_std": cfg.resolved_vpnca_prior_std,
        "init_sigma": cfg.vpnca_init_sigma,
        "kl_weight": cfg.vpnca_kl_weight,
        "scale": cfg.vpnca_scale,
    }

    # ---- Local training ----
    client_backbones = [
        MobileNetAttentionEmbedder(cfg.embed_dim, cfg.backbone_trainable, in_channels=3, fix_bn=cfg.fix_bn).to(device)
        for _ in range(cfg.num_clients)
    ]
    if cfg.local_loss == "ce":
        client_clfs = [CEClassifier(cfg.embed_dim, num_classes).to(device) for _ in range(cfg.num_clients)]
        for cid in range(cfg.num_clients):
            print(f"\n--- Client {cid} (CE) ---")
            train_embedder_ce(
                client_backbones[cid], client_clfs[cid],
                client_tr_loaders[cid], client_va_loaders[cid],
                epochs=cfg.epochs_emb, lr=cfg.lr_emb, device=device, use_amp=cfg.use_amp
            )
    else:
        for cid, counts in enumerate(client_label_counts):
            print(f"\n--- Client {cid} (VPNCA) ---")
            vpnca = VariationalProxyNCA(num_classes, cfg.embed_dim, **vpnca_options)
            train_embedder_vpnca(
                client_backbones[cid], vpnca, client_tr_loaders[cid], client_va_loaders[cid],
                np.flatnonzero(counts), int(counts.sum()),
                epochs=cfg.epochs_emb, lr=cfg.lr_emb, device=device, use_amp=cfg.use_amp,
            )

    global_backbone = MobileNetAttentionEmbedder(
        cfg.embed_dim, cfg.backbone_trainable, in_channels=3, fix_bn=cfg.fix_bn
    ).to(device)
    with torch.no_grad():
        avg = {}
        keys = client_backbones[0].state_dict().keys()
        for k in keys:
            ts = [m.state_dict()[k] for m in client_backbones]
            avg[k] = torch.stack(ts).mean(0) if ts[0].dtype.is_floating_point else ts[0]
        global_backbone.load_state_dict(avg)

    # ---- Fit per-client class Gaussians on embeddings ----
    client_gauss: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for cid in range(cfg.num_clients):
        feature_loader = client_tr_loaders[cid]
        if cfg.fit_mode == "vpnca_full":
            # Traverse the underlying subset once so replacement sampling cannot omit rare classes.
            feature_loader = DataLoader(
                feature_loader.dataset, batch_size=cfg.batch_size,
                num_workers=cfg.num_workers, pin_memory=pin_memory,
            )
        Zc, Yc = collect_embeddings(
            global_backbone, feature_loader, normalize=True, device=device, use_amp=cfg.use_amp
        )
        if cfg.fit_mode == "vi_diag":
            mu, L = fit_feature_gaussians_vi_diag(Zc, Yc, num_classes, steps=cfg.num_svi_steps, lr=cfg.svi_lr)
        elif cfg.fit_mode == "moments_full":
            mu, L = fit_feature_gaussians_fullrank(
                Zc, Yc, num_classes, ridge=cfg.ridge, shrink=cfg.shrink, tied_cov=cfg.use_tied_cov
            )
        elif cfg.fit_mode == "vpnca_full":
            steps = min(cfg.vpnca_post_steps, 10) if cfg.debug else cfg.vpnca_post_steps
            mu, L = fit_feature_gaussians_vpnca_full(
                Zc, Yc, num_classes, **vpnca_options, steps=steps, lr=cfg.vpnca_post_lr,
                batch_size=cfg.batch_size, device=device,
            )
        else:
            raise ValueError("FIT_MODE must be 'vi_diag', 'moments_full' or 'vpnca_full'")
        client_gauss.append((mu, L))

    # ---- Aggregate (server) ----
    agg: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, int]]] = {c: [] for c in range(num_classes)}
    for cid, (mu, L) in enumerate(client_gauss):
        cnts = client_label_counts[cid]
        for c in range(num_classes):
            if int(cnts[c]) > 0:
                agg[c].append((mu[c].cpu(), L[c].cpu(), int(cnts[c])))

    # ---- Prior ----
    total_counts = np.zeros(num_classes, dtype=np.int64)
    for cnt in client_label_counts:
        total_counts += cnt
    emp = torch.from_numpy(total_counts.astype(np.float32))
    emp = emp / max(1, emp.sum())
    uniform = torch.full_like(emp, 1.0 / num_classes)
    prior = cfg.prior_mix_beta * emp + (1 - cfg.prior_mix_beta) * uniform
    prior = torch.clamp(prior, cfg.prior_floor, cfg.prior_cap)
    prior = prior / prior.sum()
    print("Mixed class prior:", {i: f"{prior[i].item():.4f}" for i in range(num_classes)})

    # ---- One-shot synthetic loader ----
    synth_loader = make_synth_loader_weighted(agg, prior, total_synth, cfg.batch_size)

    # ---- Train one-shot head on synthetic features ----
    head = make_head(num_classes, cfg=cfg).to(device)
    opt_head = torch.optim.AdamW(head.parameters(), lr=cfg.head_lr, weight_decay=cfg.head_wd)

    with torch.no_grad():
        avg_mu = torch.stack([m for m, _ in client_gauss]).mean(0)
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
        run_loss = 0.0
        correct = 0
        pbar = tqdm(synth_loader, desc=f"Head(SYN) ep={ep}/{cfg.head_epochs}", ncols=0, leave=False)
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
            run_loss += loss.item() * bs
            correct += (logits.argmax(1) == y).sum().item()
            pbar.set_postfix(
                avg_loss=f"{run_loss / max(1, total):.4f}",
                acc=f"{100.0 * correct / max(1, total):.2f}%",
            )
        print(f"[Head(SYN) ep={ep:02d}] loss={run_loss / max(1, total):.4f} acc={100.0 * correct / max(1, total):.2f}%")

    # ---- Evaluate one-shot head on real test (all classes) ----
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin_memory,
        persistent_workers=(cfg.num_workers > 0),
    )
    head.eval()
    global_backbone.eval()
    tot = 0
    cor = 0
    run = 0.0
    amp_enabled = bool(cfg.use_amp and str(device).startswith("cuda"))
    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Head(EVAL real)", ncols=0, leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).view(-1).long()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                z = F.normalize(global_backbone(x).float(), p=2, dim=1)
                logits = head(z)
                loss = F.cross_entropy(logits, y)
            bs = x.size(0)
            tot += bs
            run += loss.item() * bs
            cor += (logits.argmax(1) == y).sum().item()
            pbar.set_postfix(acc=f"{100*cor/max(1,tot):.2f}%")
    one_shot_test_acc = 100.0 * cor / max(1, tot)
    one_shot_test_loss = run / max(1, tot)
    print(f"[One-shot Head EVAL] test_loss={one_shot_test_loss:.4f} test_acc={one_shot_test_acc:.2f}%")

    # ---- Continual learning evaluation ----
    cl_result = run_continual_shared_head(
        global_backbone=global_backbone,
        agg=agg,
        prior=prior,
        val_ds=val_ds,
        test_ds=test_ds,
        num_classes=num_classes,
        client_gauss=client_gauss,
        cfg=cfg,
    )

    print("Federated one-shot + continual evaluation done.")
    return {
        "seed": cfg.seed,
        "preset": cfg.preset,
        "config": cfg.to_dict(),
        "client_kl": client_kl,
        "one_shot_test_loss": float(one_shot_test_loss),
        "one_shot_test_acc": float(one_shot_test_acc),
        "overall_test_acc": cl_result["overall_test_acc"] if cl_result else float(one_shot_test_acc),
        "class_il": cl_result["class_il"] if cl_result else None,
        "task_il": cl_result["task_il"] if cl_result else None,
        "class_il_acc_matrix": cl_result["class_il_acc_matrix"] if cl_result else None,
        "task_il_acc_matrix": cl_result["task_il_acc_matrix"] if cl_result else None,
        "task_splits": cl_result["task_splits"] if cl_result else None,
    }


if __name__ == "__main__":
    main()
