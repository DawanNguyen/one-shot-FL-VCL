"""Faithful reproduction of VCL-FPFT (Barros et al., IJCAI-26), Stage 0 method code.

Every setting follows a plan that was fixed before the first run. This module only adds
code. It reuses VCL_FPFT.py and leaves Phase 1 and Phase 2 files untouched.

Two stages share one artifact folder:

* Client stage: trains the K client backbones jointly with variational Proxy-NCA
  (Eq. 1-2) from one identical full backbone state, and saves one artifact per client.
* Server stage: loads the artifacts and runs readings A, B_local, B_ensemble and C without
  retraining clients. Changing any server setting leaves the client artifacts valid.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import pickle
import random
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

try:
    from . import VCL_FPFT as vcl
except ImportError:  # pragma: no cover - script execution without the package
    import VCL_FPFT as vcl

FAITHFUL_VERSION = "0a.1"
CLIENT_CODE_VERSION = "1"
SERVER_CODE_VERSION = "1"
ARTIFACT_FORMAT = 1
RESULT_SCHEMA = "vcl-fpft-faithful/1"
READINGS = ("A", "B_local", "B_ensemble", "C")
PROXY_STARTS = ("separate", "shared")
SAMPLING = ("balanced", "shuffle")
KD_OUTPUTS = ("all", "old")
KD_DIRECTIONS = ("student_teacher", "teacher_student")
FOOTNOTE2_USES = ("init", "replace")
PAPER_IMAGE_SIZE = 224


class ArtifactMismatchError(RuntimeError):
    """A saved artifact belongs to another configuration, client or code version."""


class IncompleteClientStageError(RuntimeError):
    """The server stage found a missing or partial client artifact."""


# =========================================================
# Configuration
# =========================================================
@dataclass(frozen=True)
class ClientConfig:
    """Everything that changes what a client artifact contains."""

    dataset: str = "bloodmnist"
    partition_mode: str = "iid_uniform"
    alpha: float = 0.3
    min_size: int = 50
    num_clients: int = 5
    seed: int = 42
    embed_dim: int = 256
    batch_size: int = 128
    epochs: int = 50
    lr: float = 1e-4
    proxy_start: str = "separate"
    prior_std: float = 1 / 16
    kl_weight: float = 1.0
    init_sigma: float = 0.05
    mc_samples: int = 5
    sampling: str = "balanced"
    fix_bn: bool = True
    backbone: str = "mobilenet_v2_attn"
    pretrained: bool = True
    image_size: int = PAPER_IMAGE_SIZE
    synthetic_classes: int = 6
    synthetic_per_class: int = 40

    def __post_init__(self) -> None:
        if self.proxy_start not in PROXY_STARTS:
            raise ValueError(f"proxy_start must be one of {PROXY_STARTS}")
        if self.sampling not in SAMPLING:
            raise ValueError(f"sampling must be one of {SAMPLING}")
        if self.partition_mode not in ("iid_uniform", "iid_stratified", "dirichlet"):
            raise ValueError(f"Unknown partition_mode: {self.partition_mode!r}")
        if self.num_clients < 1 or self.epochs < 0 or self.batch_size < 1:
            raise ValueError("num_clients and batch_size must be positive, epochs nonnegative")
        if not (self.prior_std > 0 and self.init_sigma > 0 and self.kl_weight >= 0):
            raise ValueError("prior_std and init_sigma must be positive, kl_weight nonnegative")


@dataclass(frozen=True)
class ServerConfig:
    """Server-side settings. None of these invalidates a client artifact."""

    num_tasks: int = 4
    readings: tuple[str, ...] = READINGS
    kd_outputs: str = "all"
    kd_direction: str = "student_teacher"
    footnote2_steps: int = 200
    footnote2_use: str = "init"
    footnote2_lr: float = 0.01
    prior_beta: float = 0.5
    prior_floor: float = 0.05
    prior_cap: float = 0.25
    per_class_synth: int = 2000
    replay_per_old_class: int = 8000
    batch_size: int = 128
    head_epochs: int = 100
    head_lr: float = 5e-4
    head_wd: float = 1e-4
    head_type: str = "linear"
    cos_s: float = 10.0
    distill_lambda: float = 0.2
    distill_t: float = 2.0
    refit_steps: int = 200
    refit_lr: float = 0.01

    def __post_init__(self) -> None:
        if self.kd_outputs not in KD_OUTPUTS:
            raise ValueError(f"kd_outputs must be one of {KD_OUTPUTS}")
        if self.kd_direction not in KD_DIRECTIONS:
            raise ValueError(f"kd_direction must be one of {KD_DIRECTIONS}")
        if self.footnote2_use not in FOOTNOTE2_USES:
            raise ValueError(f"footnote2_use must be one of {FOOTNOTE2_USES}")
        if self.footnote2_steps < 0 or self.num_tasks < 1:
            raise ValueError("footnote2_steps must be nonnegative and num_tasks positive")
        if self.head_type not in ("linear", "cosine"):
            raise ValueError("head_type must be 'linear' or 'cosine'")
        unknown = set(self.readings) - set(READINGS)
        if unknown or not self.readings:
            raise ValueError(f"readings must be a nonempty subset of {READINGS}")


@dataclass(frozen=True)
class RuntimeConfig:
    """Hardware and logging options. Only the numerics enter the client fingerprint."""

    device: str = "cpu"
    data_root: str = "./data"
    use_amp: bool = False
    fast_gpu: bool = False
    compile_backbone: bool = False
    quiet: bool = False
    tb_logdir: str | None = None


@dataclass(frozen=True)
class FaithfulConfig:
    client: ClientConfig = field(default_factory=ClientConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "client": asdict(self.client),
            "server": {**asdict(self.server), "readings": list(self.server.readings)},
            "runtime": asdict(self.runtime),
        }

    def to_vcl(self) -> vcl.VCLConfig:
        """Build the VCLConfig that the reused Phase 1 helpers read."""
        c, s, r = self.client, self.server, self.runtime
        return vcl.VCLConfig(
            preset="fixed", dataset=c.dataset, data_root=r.data_root, num_clients=c.num_clients,
            alpha=c.alpha, seed=c.seed, device=r.device, embed_dim=c.embed_dim,
            batch_size=s.batch_size, epochs_emb=c.epochs, lr_emb=c.lr, partition_mode=c.partition_mode,
            fix_bn=c.fix_bn, per_class_synth=s.per_class_synth, prior_mix_beta=s.prior_beta,
            prior_cap=s.prior_cap, prior_floor=s.prior_floor, head_lr=s.head_lr, head_wd=s.head_wd,
            head_epochs=s.head_epochs, use_cosine_head=s.head_type == "cosine", cos_s=s.cos_s,
            num_tasks=s.num_tasks, replay_per_old_class=s.replay_per_old_class,
            distill_lambda=s.distill_lambda, distill_t=s.distill_t, use_amp=r.use_amp,
            fast_gpu=r.fast_gpu, compile_backbone=r.compile_backbone, quiet=r.quiet,
            local_loss="vpnca", fit_mode="vpnca_full", vpnca_mc_samples=c.mc_samples,
            vpnca_prior_std=c.prior_std, vpnca_init_sigma=c.init_sigma,
            vpnca_kl_weight=c.kl_weight, vpnca_scale=1.0, tb_logdir=r.tb_logdir,
        )


def debug_config(base: FaithfulConfig | None = None, **client_overrides: Any) -> FaithfulConfig:
    """A tiny CPU configuration: synthetic images, a small input size, 2 epochs."""
    base = base or FaithfulConfig()
    values = {
        "dataset": "synthetic", "pretrained": False, "image_size": 32, "batch_size": 16, "epochs": 2,
        "min_size": 5, **client_overrides,
    }
    client = replace(base.client, **values)
    server = replace(
        base.server, per_class_synth=40, replay_per_old_class=40, batch_size=32, head_epochs=2,
        footnote2_steps=min(base.server.footnote2_steps, 5), refit_steps=5,
    )
    return replace(base, client=client, server=server)


# =========================================================
# Seeds and RNG isolation
# =========================================================
def derive_seed(seed: int, *tags: object) -> int:
    digest = hashlib.sha256(json.dumps([seed, *map(str, tags)]).encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


@contextmanager
def rng_scope(seed: int):
    """Seed every generator inside the block and restore the outer state afterwards."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            vcl.set_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


# =========================================================
# Data
# =========================================================
@dataclass
class ImageSet:
    """Resident images. x is uint8 until prepared, then float, resized and normalised."""

    x: torch.Tensor
    y: torch.Tensor
    prepared: bool = False

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class DataBundle:
    train: ImageSet
    val: ImageSet
    test: ImageSet
    num_classes: int
    data_id: str


def _prepare_images(x: torch.Tensor, size: int) -> torch.Tensor:
    x = x.float().div(255)
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x.sub(0.5).div(0.5).contiguous()


def synthetic_splits(
    seed: int, num_classes: int = 6, per_class: int = 40, size: int = 28, channels: int = 1,
) -> tuple[ImageSet, ImageSet, ImageSet]:
    """Class-conditional noise images for CPU debug runs. No download."""
    generator = torch.Generator().manual_seed(derive_seed(seed, "synthetic-images"))
    prototypes = torch.rand(num_classes, channels, size, size, generator=generator)

    def make(count: int) -> ImageSet:
        y = torch.arange(num_classes).repeat_interleave(count)
        noise = torch.rand(len(y), channels, size, size, generator=generator)
        x = (prototypes[y] * 190 + noise * 65).clamp(0, 255).to(torch.uint8)
        return ImageSet(x, y)

    return make(per_class), make(max(2, per_class // 4)), make(max(2, per_class // 2))


def _data_id(name: str, splits: tuple[ImageSet, ImageSet, ImageSet]) -> str:
    digest = hashlib.sha256(name.encode())
    for split in splits:
        digest.update(split.y.cpu().numpy().astype(np.int64).tobytes())
        digest.update(str(tuple(split.x.shape)).encode())
        digest.update(split.x.cpu().numpy().tobytes() if name == "synthetic" else b"")
    return digest.hexdigest()[:16]


def load_data(client: ClientConfig, runtime: RuntimeConfig) -> DataBundle:
    device = runtime.device
    if client.dataset == "synthetic":
        splits = synthetic_splits(client.seed, client.synthetic_classes, client.synthetic_per_class)
        num_classes = client.synthetic_classes
    else:
        train_ds, val_ds, test_ds, _, _, num_classes = vcl.build_medmnist(
            client.dataset, runtime.data_root, quiet=True,
        )
        splits = tuple(ImageSet(*vcl._resident_images(ds, "cpu")) for ds in (train_ds, val_ds, test_ds))
    data_id = _data_id(client.dataset, splits)
    prepared = []
    for split in splits:
        x = split.x
        if client.image_size != PAPER_IMAGE_SIZE:
            x, split = _prepare_images(x, client.image_size), replace(split, prepared=True)
        prepared.append(ImageSet(x.to(device), split.y.long().to(device), split.prepared))
    return DataBundle(*prepared, num_classes=num_classes, data_id=data_id)


def partition_clients(client: ClientConfig, y_train: np.ndarray, y_val_len: int) -> tuple[list, list]:
    """Train and validation indices per client. Same rules as VCL_FPFT._run."""
    if client.partition_mode == "dirichlet":
        part = vcl.DirichletPartitioner(
            y_train, client.num_clients, client.alpha, min_size=client.min_size, seed=client.seed,
            fix_dirichlet=True,
        )
    elif client.partition_mode == "iid_uniform":
        part = vcl.IIDUniformPartitioner(len(y_train), client.num_clients, seed=client.seed)
    else:
        part = vcl.IIDStratifiedPartitioner(y_train, client.num_clients, seed=client.seed)
    train = [np.asarray(part.load_partition(cid), dtype=np.int64) for cid in range(client.num_clients)]
    val = np.array_split(np.arange(y_val_len), client.num_clients)
    return train, [np.asarray(v, dtype=np.int64) for v in val]


def make_batches(
    images: ImageSet, indices: np.ndarray | None, batch_size: int, device: str, *,
    shuffle: bool = False, balanced: bool = False,
) -> vcl.ResidentBatches:
    index = np.arange(len(images)) if indices is None else indices
    return vcl.ResidentBatches(
        images.x, images.y, batch_size, indices=torch.as_tensor(index, dtype=torch.long, device=device),
        shuffle=shuffle, balanced=balanced, image_batches=not images.prepared,
    )


# =========================================================
# Backbone
# =========================================================
class TinyEmbedder(nn.Module):
    """A small stand-in with the same parts as the real embedder. Tests and smoke runs only."""

    def __init__(self, embed_dim: int = 16, **_: Any):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1), nn.ReLU())
        self.attn = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)
        self.fc = nn.Linear(8, embed_dim, bias=False)
        self.neck = nn.LayerNorm(embed_dim)

    def forward(self, x):
        f = self.features(x)
        tokens = f.flatten(2).transpose(1, 2)
        out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        return self.neck(self.fc(out.mean(dim=1)))


def make_backbone(client: ClientConfig) -> nn.Module:
    if client.backbone == "tiny":
        return TinyEmbedder(client.embed_dim)
    if client.backbone != "mobilenet_v2_attn":
        raise ValueError(f"Unknown backbone: {client.backbone!r}")
    return vcl.MobileNetAttentionEmbedder(
        client.embed_dim, True, in_channels=3, fix_bn=client.fix_bn, pretrained=client.pretrained,
    )


def new_backbone(client: ClientConfig, runtime: RuntimeConfig) -> nn.Module:
    model = make_backbone(client).to(runtime.device)
    fast_cuda = runtime.fast_gpu and torch.device(runtime.device).type == "cuda"
    return model.to(memory_format=torch.channels_last) if fast_cuda else model


def initial_backbone_state(client: ClientConfig) -> dict[str, torch.Tensor]:
    """The one full backbone state every client starts from (ImageNet features plus the
    attention, projection and norm layers drawn once from the run seed)."""
    with rng_scope(derive_seed(client.seed, "initial-backbone")):
        return vcl._backbone_snapshot(make_backbone(client))


def make_proxy(client: ClientConfig, num_classes: int) -> vcl.VariationalProxyNCA:
    return vcl.VariationalProxyNCA(
        num_classes, client.embed_dim, client.mc_samples, client.prior_std, client.init_sigma,
        client.kl_weight, 1.0,
    )


def initial_proxy_state(client: ClientConfig, num_classes: int) -> dict[str, torch.Tensor]:
    with rng_scope(derive_seed(client.seed, "initial-proxy")):
        return {k: v.detach().clone() for k, v in make_proxy(client, num_classes).state_dict().items()}


def client_start(
    client: ClientConfig, cid: int, num_classes: int, initial: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], vcl.VariationalProxyNCA]:
    """The state a client trains from: the shared backbone state and its own proxy start."""
    backbone_state = {k: v.clone() for k, v in initial["backbone_state"].items()}
    if client.proxy_start == "shared":
        proxy = make_proxy(client, num_classes)
        proxy.load_state_dict(initial["proxy_state"])
    else:
        with rng_scope(derive_seed(client.seed, "proxy", cid)):
            proxy = make_proxy(client, num_classes)
    return backbone_state, proxy


# =========================================================
# Fingerprints and code version
# =========================================================
def _client_code_objects() -> tuple[Any, ...]:
    return (
        vcl.VariationalProxyNCA, vcl.MobileNetAttentionEmbedder, vcl.train_embedder_vpnca,
        vcl._train_embedder, vcl.ResidentBatches, vcl._resize_normalize, vcl._adamw,
        vcl.IIDUniformPartitioner, vcl.IIDStratifiedPartitioner, vcl.DirichletPartitioner,
        TinyEmbedder, make_backbone, initial_backbone_state, initial_proxy_state, client_start,
        make_proxy, train_client, partition_clients, make_batches, _prepare_images, synthetic_splits,
    )


def client_code_fingerprint() -> str:
    """Hash of the source that decides a client artifact. Server code is not part of it."""
    digest = hashlib.sha256(CLIENT_CODE_VERSION.encode())
    for item in _client_code_objects():
        digest.update(inspect.getsource(item).encode())
    return digest.hexdigest()[:16]


def _server_code_objects() -> tuple[Any, ...]:
    """Everything that decides a server result: the reading code here and the reused helpers."""
    return (
        vcl.VariationalProxyNCA, vcl.ResidentBatches, vcl._resize_normalize, vcl._adamw,
        vcl._fit_one_shot_head, vcl.fit_feature_gaussians_vpnca_full,
        vcl.make_synth_loader_weighted_subset, vcl._make_synthetic_batches, vcl.make_head,
        vcl.CosineHead, vcl.LinearHead, vcl._head_initial_means, vcl._mixed_class_prior,
        vcl._load_fedavg, vcl.collect_embeddings, vcl.mask_logits_to_classes, vcl.cycle_loader,
        vcl._epoch_loss, vcl.build_class_incremental_tasks,
        derive_seed, rng_scope, make_batches, partition_clients, new_backbone, make_backbone,
        TinyEmbedder, kd_loss, split_tasks, paper_cl_metrics, mean_pairwise_cosine, EncoderSet,
        cached_predictions, embed_split, encode_eval_splits, average_state_backbone,
        agg_from_artifacts, footnote2_fit, set_head_rows, apply_footnote2, class_prior,
        cfg_for_prior, _make_head, train_one_shot_head, run_continual, _reading_record,
        _mean_records, _one_shot_scores, run_server_stage, refit_in_averaged_space,
    )


def server_code_fingerprint() -> str:
    """Hash of the source that decides a server result. Client code is not part of it."""
    digest = hashlib.sha256(SERVER_CODE_VERSION.encode())
    for item in _server_code_objects():
        digest.update(inspect.getsource(item).encode())
    return digest.hexdigest()[:16]


def config_fingerprint(cfg: FaithfulConfig, data_id: str) -> str:
    payload = {
        "format": ARTIFACT_FORMAT,
        "client": asdict(cfg.client),
        "numerics": {
            "device_type": torch.device(cfg.runtime.device).type, "use_amp": cfg.runtime.use_amp,
            "fast_gpu": cfg.runtime.fast_gpu, "compile": cfg.runtime.compile_backbone,
        },
        "data_id": data_id,
        "code": client_code_fingerprint(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def client_fingerprint(config_fp: str, cid: int) -> str:
    return hashlib.sha256(f"{config_fp}:{cid}".encode()).hexdigest()


def server_fingerprint(server: ServerConfig) -> str:
    payload = {**asdict(server), "readings": list(server.readings)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def git_info(source: Path | None = None) -> dict[str, Any]:
    """Commit and dirty flag of the repository that holds `source` (default: this file).

    Git runs in the file's own folder, so a flat checkout (modules at the repository root)
    and the src layout both work. The file must be tracked by the repository that git finds,
    so an unrelated repository further up never gives a commit. Untracked files do not make
    a checkout dirty; edits to tracked files do. Any failure gives None values."""
    here = Path(source or __file__).resolve()

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "--no-optional-locks", *args], cwd=here.parent, capture_output=True,
                text=True, timeout=20, check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    if git("ls-files", "--error-unmatch", here.name) is None:
        return {"git_sha": None, "git_dirty": None}
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"git_sha": git("rev-parse", "HEAD"), "git_dirty": None if status is None else bool(status)}


def environment_info() -> dict[str, Any]:
    """GPU name, torch and CUDA versions of the machine that made a result."""
    cuda = torch.cuda.is_available()
    return {
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }


def code_version() -> dict[str, Any]:
    return {
        "faithful_version": FAITHFUL_VERSION,
        **git_info(),
        "client_code_fingerprint": client_code_fingerprint(),
        "server_code_fingerprint": server_code_fingerprint(),
        "faithful_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
    }


def notify(progress, event: str, **fields: Any) -> None:
    """Call an optional progress callback. It only reads values the code already computed."""
    if progress is not None:
        progress(event, **fields)


def server_progress_steps(server: ServerConfig) -> int:
    """Steps of one server job: encode, one-shot head and T tasks, once for the local-mixture
    readings and once for reading C (refit, one-shot head and T tasks)."""
    groups = int(bool(set(server.readings) & {"A", "B_local", "B_ensemble"})) + int("C" in server.readings)
    return groups * (2 + server.num_tasks)


# =========================================================
# Client stage
# =========================================================
@dataclass
class ClientArtifact:
    client_id: int
    fingerprint: str
    backbone_state: dict[str, torch.Tensor]
    mu: torch.Tensor
    L: torch.Tensor
    counts: np.ndarray
    train_seconds: float
    final_train_loss: float
    epochs: int


@dataclass
class ClientStageReport:
    config_fingerprint: str
    initial: dict[str, Any]
    artifacts: list[ClientArtifact]
    trained: list[int]
    reused: list[int]


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_write_json(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _load_complete(path: Path, required: tuple[str, ...]) -> dict[str, Any] | None:
    """Load a saved dict. A missing, truncated or incomplete file returns None."""
    if not path.is_file():
        return None
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, OSError, RuntimeError, ValueError, pickle.UnpicklingError):  # truncated
        return None
    if not isinstance(data, dict) or not data.get("complete") or not all(k in data for k in required):
        return None
    return data


_ARTIFACT_KEYS = (
    "fingerprint", "client_id", "backbone_state", "mu", "L", "counts", "train_seconds",
    "final_train_loss", "epochs",
)


def artifact_path(client_dir: Path, cid: int) -> Path:
    return client_dir / f"client_{cid}.pt"


def _artifact_from_dict(data: dict[str, Any]) -> ClientArtifact:
    return ClientArtifact(
        client_id=int(data["client_id"]), fingerprint=data["fingerprint"],
        backbone_state=data["backbone_state"], mu=data["mu"], L=data["L"],
        counts=data["counts"].numpy().astype(np.int64), train_seconds=float(data["train_seconds"]),
        final_train_loss=float(data["final_train_loss"]), epochs=int(data["epochs"]),
    )


def _save_artifact(path: Path, artifact: ClientArtifact) -> None:
    _atomic_save({
        "complete": True, "fingerprint": artifact.fingerprint, "client_id": artifact.client_id,
        "backbone_state": artifact.backbone_state, "mu": artifact.mu, "L": artifact.L,
        "counts": torch.as_tensor(artifact.counts), "train_seconds": artifact.train_seconds,
        "final_train_loss": artifact.final_train_loss, "epochs": artifact.epochs,
    }, path)


def _check_shapes(artifact: ClientArtifact, num_classes: int, embed_dim: int) -> bool:
    return (
        tuple(artifact.mu.shape) == (num_classes, embed_dim)
        and tuple(artifact.L.shape) == (num_classes, embed_dim, embed_dim)
        and artifact.counts.shape == (num_classes,)
    )


def prepare_client_dir(
    client_dir: Path, cfg: FaithfulConfig, data_id: str, *, overwrite: bool,
) -> str:
    """Create or validate the artifact folder. A folder of another fingerprint is refused."""
    config_fp = config_fingerprint(cfg, data_id)
    client_dir.mkdir(parents=True, exist_ok=True)
    for stale in client_dir.glob("*.tmp"):
        stale.unlink()
    manifest_path = client_dir / "manifest.json"
    if overwrite:
        for old in (*client_dir.glob("client_*.pt"), client_dir / "initial.pt", manifest_path):
            old.unlink(missing_ok=True)
    if manifest_path.is_file():
        try:
            found = json.loads(manifest_path.read_text(encoding="utf-8")).get("config_fingerprint")
        except (OSError, ValueError):
            found = None
        if found != config_fp:
            raise ArtifactMismatchError(
                f"{client_dir} holds client artifacts for another configuration or code version "
                f"({str(found)[:12]} != {config_fp[:12]}). Use a new folder or overwrite."
            )
    else:
        stray = [p.name for p in (*client_dir.glob("client_*.pt"), client_dir / "initial.pt") if p.exists()]
        if stray:
            raise ArtifactMismatchError(f"{client_dir} has artifacts {stray} but no manifest.")
        _atomic_write_json({
            "config_fingerprint": config_fp, "config": cfg.to_dict()["client"], "data_id": data_id,
            "code": code_version(), "format": ARTIFACT_FORMAT,
        }, manifest_path)
    return config_fp


def load_initial(
    client_dir: Path, cfg: FaithfulConfig, config_fp: str, num_classes: int, *, create: bool,
) -> dict[str, Any]:
    path = client_dir / "initial.pt"
    data = _load_complete(path, ("fingerprint", "backbone_state"))
    if data is not None:
        if data["fingerprint"] != config_fp:
            raise ArtifactMismatchError(f"{path} belongs to another configuration")
        return data
    if not create:
        raise IncompleteClientStageError(f"Missing or partial {path}")
    state = {
        "complete": True, "fingerprint": config_fp,
        "backbone_state": initial_backbone_state(cfg.client),
        "proxy_state": initial_proxy_state(cfg.client, num_classes),
    }
    _atomic_save(state, path)
    return state


def train_client(
    cfg: FaithfulConfig, data: DataBundle, cid: int, train_idx: np.ndarray, val_idx: np.ndarray,
    initial: dict[str, Any], backbone: nn.Module, fingerprint: str, *,
    training_forward=None, writer=None, step_log=None,
) -> ClientArtifact:
    client, runtime = cfg.client, cfg.runtime
    if len(train_idx) == 0:
        raise ValueError(f"Client {cid} has no training samples")
    started = time.perf_counter()
    losses: list[float] = []
    with rng_scope(derive_seed(client.seed, "client", cid)):
        state, proxy = client_start(client, cid, data.num_classes, initial)
        backbone.load_state_dict(state)
        backbone.zero_grad(set_to_none=True)
        counts = np.bincount(data.train.y.cpu().numpy()[train_idx], minlength=data.num_classes)
        present = np.flatnonzero(counts)
        loader = make_batches(
            data.train, train_idx, client.batch_size, runtime.device,
            shuffle=client.sampling == "shuffle", balanced=client.sampling == "balanced",
        )
        val_loader = make_batches(data.val, val_idx, client.batch_size, runtime.device)

        def on_epoch(epoch, loss):
            losses.append(loss)
            if step_log is not None:
                step_log(cid, epoch, loss)

        def on_metrics(epoch, train, val):
            if writer is not None:
                writer.add_scalar(f"local/client_{cid}/train_loss", train, epoch)
                if val is not None:
                    writer.add_scalar(f"local/client_{cid}/val_loss", val, epoch)

        train_embedder_vpnca(
            backbone, proxy, loader, val_loader, present, int(counts.sum()), epochs=client.epochs,
            lr=client.lr, device=runtime.device, use_amp=runtime.use_amp, fast_gpu=runtime.fast_gpu,
            val_every=None, quiet=runtime.quiet, epoch_callback=on_epoch,
            training_forward=training_forward, metrics_callback=on_metrics,
        )
        mu, chol = proxy.export_gaussians(present)
        snapshot = vcl._backbone_snapshot(backbone)
    return ClientArtifact(
        client_id=cid, fingerprint=fingerprint, backbone_state=snapshot, mu=mu, L=chol,
        counts=counts.astype(np.int64), train_seconds=time.perf_counter() - started,
        final_train_loss=losses[-1] if losses else float("nan"), epochs=client.epochs,
    )


def train_embedder_vpnca(*args, **kwargs):
    """Module-level alias, so tests can observe or interrupt client training."""
    return vcl.train_embedder_vpnca(*args, **kwargs)


def run_client_stage(
    cfg: FaithfulConfig, client_dir: str | Path, *, data: DataBundle | None = None,
    overwrite: bool = False, writer=None, clients: list[int] | None = None, progress=None,
) -> ClientStageReport:
    """Train the missing clients. A finished client is reused, an interrupted one is retrained."""
    client_dir = Path(client_dir)
    runtime = cfg.runtime
    data = data or load_data(cfg.client, runtime)
    config_fp = prepare_client_dir(client_dir, cfg, data.data_id, overwrite=overwrite)
    initial = load_initial(client_dir, cfg, config_fp, data.num_classes, create=True)
    train_parts, val_parts = partition_clients(cfg.client, data.train.y.cpu().numpy(), len(data.val))
    wanted = list(range(cfg.client.num_clients)) if clients is None else clients

    backbone, training_forward = None, None
    artifacts: dict[int, ClientArtifact] = {}
    trained, reused = [], []
    bar = vcl._tqdm(wanted, "Clients", runtime.quiet)
    for cid in bar:
        fingerprint = client_fingerprint(config_fp, cid)
        path = artifact_path(client_dir, cid)
        data_dict = _load_complete(path, _ARTIFACT_KEYS)
        if data_dict is not None:
            artifact = _artifact_from_dict(data_dict)
            if artifact.fingerprint != fingerprint or artifact.client_id != cid:
                raise ArtifactMismatchError(f"{path} has another fingerprint than this run expects")
            if _check_shapes(artifact, data.num_classes, cfg.client.embed_dim):
                artifacts[cid] = artifact
                reused.append(cid)
                notify(progress, "client_reused", client=cid, epochs=cfg.client.epochs)
                continue
        path.unlink(missing_ok=True)  # partial or malformed: retrain
        if backbone is None:
            backbone = new_backbone(cfg.client, runtime)
            if (
                runtime.compile_backbone and torch.device(runtime.device).type == "cuda"
                and callable(compile_model := getattr(torch, "compile", None))
            ):
                training_forward = compile_model(backbone, mode="default", dynamic=True)
        artifact = train_client(
            cfg, data, cid, train_parts[cid], val_parts[cid], initial, backbone, fingerprint,
            training_forward=training_forward, writer=writer,
            step_log=None if progress is None else (
                lambda client_id, epoch, loss: progress(
                    "client_epoch", client=client_id, epoch=epoch, epochs=cfg.client.epochs, loss=loss)
            ),
        )
        _save_artifact(path, artifact)
        notify(progress, "client_done", client=cid)
        artifacts[cid] = artifact
        trained.append(cid)
    return ClientStageReport(config_fp, initial, [artifacts[c] for c in sorted(artifacts)], trained, reused)


def load_client_stage(
    cfg: FaithfulConfig, client_dir: str | Path, data: DataBundle,
) -> ClientStageReport:
    """Load finished artifacts for the server stage. Never trains."""
    client_dir = Path(client_dir)
    config_fp = config_fingerprint(cfg, data.data_id)
    manifest = client_dir / "manifest.json"
    if not manifest.is_file():
        raise IncompleteClientStageError(f"No client artifacts in {client_dir}")
    found = json.loads(manifest.read_text(encoding="utf-8")).get("config_fingerprint")
    if found != config_fp:
        raise ArtifactMismatchError(
            f"{client_dir} holds client artifacts for another configuration or code version"
        )
    initial = load_initial(client_dir, cfg, config_fp, data.num_classes, create=False)
    artifacts = []
    for cid in range(cfg.client.num_clients):
        path = artifact_path(client_dir, cid)
        loaded = _load_complete(path, _ARTIFACT_KEYS)
        if loaded is None:
            raise IncompleteClientStageError(f"Missing or partial client artifact {path}")
        artifact = _artifact_from_dict(loaded)
        if artifact.fingerprint != client_fingerprint(config_fp, cid):
            raise ArtifactMismatchError(f"{path} has another fingerprint than this run expects")
        if not _check_shapes(artifact, data.num_classes, cfg.client.embed_dim):
            raise IncompleteClientStageError(f"{path} has unexpected tensor shapes")
        artifacts.append(artifact)
    return ClientStageReport(config_fp, initial, artifacts, [], list(range(cfg.client.num_clients)))


# =========================================================
# Server: losses and metrics
# =========================================================
def kd_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float, *,
    direction: str = "student_teacher", outputs: str = "all", old_classes: list[int] | None = None,
) -> torch.Tensor:
    """T^2 times the KL divergence between temperature-softened outputs.

    student_teacher is KL(student || teacher), as printed in Eq. 4. teacher_student is
    KL(teacher || student), as in the released code. outputs='old' keeps only old_classes.
    """
    if direction not in KD_DIRECTIONS or outputs not in KD_OUTPUTS:
        raise ValueError("Unknown KD direction or outputs")
    if outputs == "old":
        if not old_classes:
            raise ValueError("outputs='old' needs old_classes")
        student_logits, teacher_logits = student_logits[:, old_classes], teacher_logits[:, old_classes]
    log_s = F.log_softmax(student_logits / T, dim=1)
    if direction == "teacher_student":
        # The same call as VCL_FPFT.distill_kl, so the two agree bit for bit.
        return F.kl_div(log_s, F.softmax(teacher_logits / T, dim=1), reduction="batchmean") * (T * T)
    log_t = F.log_softmax(teacher_logits / T, dim=1)
    return (log_s.exp() * (log_s - log_t)).sum(dim=1).mean() * (T * T)


def split_tasks(num_classes: int, num_tasks: int) -> list[list[int]]:
    """Classes 0..C-1 in order, split as evenly as possible (11 classes, 4 tasks: 3, 3, 3, 2)."""
    return vcl.build_class_incremental_tasks(num_classes, num_tasks)


def paper_cl_metrics(matrix: np.ndarray) -> dict[str, Any]:
    """Avg. Acc. = mean of the last row. Forgetting follows Sec. 4: the maximum over all rows
    t = 1..T (the last included) minus the final accuracy, averaged over tasks 1..T-1."""
    matrix = np.asarray(matrix, dtype=np.float64)
    tasks = matrix.shape[0]
    per_task = [float(matrix[:, i].max() - matrix[-1, i]) for i in range(tasks - 1)]
    return {
        "avg_acc": float(matrix[-1].mean()),
        "avg_forgetting": float(np.mean(per_task)) if per_task else 0.0,
        "per_task_forgetting": per_task,
    }


def mean_pairwise_cosine(artifacts: list[ClientArtifact]) -> float | None:
    """Mean cosine between the class means of different clients, over classes both hold."""
    values = []
    for left, right in combinations(artifacts, 2):
        for c in np.flatnonzero((left.counts > 0) & (right.counts > 0)):
            values.append(F.cosine_similarity(left.mu[c], right.mu[c], dim=0).item())
    return float(np.mean(values)) if values else None


# =========================================================
# Server: encoders, caches, evaluation
# =========================================================
@dataclass
class EncoderSet:
    """Cached, normalised embeddings of the evaluation splits. One cache per encoder.
    Several caches mean an ensemble that averages the predicted probabilities."""

    caches: dict[str, list[tuple[torch.Tensor, torch.Tensor]]]

    def accuracy(self, head, split, eval_classes, logit_classes, batch_size) -> float:
        pred, y = cached_predictions(head, self.caches[split], eval_classes, logit_classes, batch_size)
        return 100.0 * (pred == y).sum().item() / max(1, y.numel())


@torch.no_grad()
def cached_predictions(head, caches, eval_classes, logit_classes, batch_size):
    """Predict from cached embeddings. One cache: the argmax of the masked logits. Several
    caches (an ensemble): the argmax of the average of their predicted probabilities."""
    y = caches[0][1]
    indices = torch.where(torch.isin(y, y.new_tensor(eval_classes)))[0]
    head.eval()
    if indices.numel() == 0:
        return y[:0], y[:0]
    predictions = []
    for batch in indices.split(batch_size):
        if len(caches) == 1:
            masked = vcl.mask_logits_to_classes(head(caches[0][0][batch]), logit_classes)
            predictions.append(masked.argmax(1))
            continue
        probs = sum(
            F.softmax(vcl.mask_logits_to_classes(head(z[batch]), logit_classes), dim=1)
            for z, _ in caches
        ) / len(caches)
        predictions.append(probs.argmax(1))
    return torch.cat(predictions), y[indices]


def embed_split(backbone, images: ImageSet, cfg: FaithfulConfig, indices=None):
    loader = make_batches(images, indices, cfg.server.batch_size, cfg.runtime.device)
    return vcl.collect_embeddings(
        backbone, loader, normalize=True, device=cfg.runtime.device, use_amp=cfg.runtime.use_amp,
        fast_gpu=cfg.runtime.fast_gpu, resident=True,
    )


def encode_eval_splits(backbone, data: DataBundle, cfg: FaithfulConfig):
    return {"test": embed_split(backbone, data.test, cfg), "val": embed_split(backbone, data.val, cfg)}


def average_state_backbone(cfg: FaithfulConfig, artifacts: list[ClientArtifact]) -> nn.Module:
    model = new_backbone(cfg.client, cfg.runtime)
    vcl._load_fedavg(model, [a.backbone_state for a in artifacts], cfg.runtime.device)
    return model


def agg_from_artifacts(artifacts: list[ClientArtifact], num_classes: int) -> dict[int, list]:
    agg = {c: [] for c in range(num_classes)}
    for artifact in artifacts:
        for c in np.flatnonzero(artifact.counts):
            agg[int(c)].append((artifact.mu[c].cpu(), artifact.L[c].cpu(), int(artifact.counts[c])))
    return agg


# =========================================================
# Server: footnote 2 and the continual stage
# =========================================================
def footnote2_fit(
    agg: dict[int, list], cls_ids: list[int], prior_task: torch.Tensor, cfg: FaithfulConfig,
    seed: int,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Variational Proxy-NCA step on synthetic features of the new classes (footnote 2).

    Runs in its own RNG scope, so switching it on or off leaves the later synthetic draws
    of the head training unchanged.
    """
    server, runtime = cfg.server, cfg.runtime
    present = [c for c in cls_ids if agg[c]]
    if server.footnote2_steps < 1 or not present:
        return {}
    with rng_scope(seed):
        sampled = vcl.make_synth_loader_weighted_subset(
            agg, cls_ids, prior_task, server.per_class_synth * len(cls_ids), server.batch_size,
            device=runtime.device,
        )
        local = torch.searchsorted(torch.as_tensor(cls_ids, device=sampled.y.device), sampled.y)
        client = cfg.client
        mu, chol = vcl.fit_feature_gaussians_vpnca_full(
            sampled.x, local, len(cls_ids), mc_samples=client.mc_samples, prior_std=client.prior_std,
            init_sigma=client.init_sigma, kl_weight=client.kl_weight, scale=1.0,
            steps=server.footnote2_steps, lr=server.footnote2_lr, batch_size=server.batch_size,
            device=runtime.device, fast_gpu=runtime.fast_gpu,
        )
    return {c: (mu[i], chol[i]) for i, c in enumerate(cls_ids) if c in present}


@torch.no_grad()
def set_head_rows(head: nn.Module, rows: dict[int, torch.Tensor]) -> None:
    layer = head.fc if hasattr(head, "fc") else head
    for c, vector in rows.items():
        layer.weight[c].copy_(F.normalize(vector.to(layer.weight.device), dim=0))
        if getattr(layer, "bias", None) is not None:
            layer.bias[c].zero_()


def apply_footnote2(
    head: nn.Module, agg: dict[int, list], fit: dict[int, tuple[torch.Tensor, torch.Tensor]],
    use: str,
) -> dict[int, list]:
    """Initialise the new-class head rows from the fitted means. With use='replace' the fitted
    Gaussian also replaces the class mixture (the returned mapping). Nothing else changes."""
    if not fit:
        return agg
    set_head_rows(head, {c: mu for c, (mu, _) in fit.items()})
    if use != "replace":
        return agg
    replaced = dict(agg)
    for c, (mu, chol) in fit.items():
        replaced[c] = [(mu.cpu(), chol.cpu(), sum(n for _, _, n in agg[c]))]
    return replaced


def class_prior(counts: np.ndarray, server: ServerConfig) -> torch.Tensor:
    """p_c = beta * empirical + (1 - beta) / C, clipped and renormalised (Sec. 3.3)."""
    return vcl._mixed_class_prior(counts, cfg_for_prior(server))


def cfg_for_prior(server: ServerConfig) -> vcl.VCLConfig:
    return vcl.VCLConfig(
        prior_mix_beta=server.prior_beta, prior_cap=server.prior_cap, prior_floor=server.prior_floor,
    )


def _make_head(cfg: FaithfulConfig, num_classes: int) -> nn.Module:
    return vcl.make_head(num_classes, cfg.to_vcl()).to(cfg.runtime.device)


def train_one_shot_head(
    cfg: FaithfulConfig, agg: dict[int, list], prior: torch.Tensor, num_classes: int, seed: int,
) -> nn.Module:
    with rng_scope(seed):
        return vcl._fit_one_shot_head(replace(cfg.to_vcl(), quiet=True), agg, prior, None, num_classes, None)


def run_continual(
    cfg: FaithfulConfig, agg: dict[int, list], prior: torch.Tensor, num_classes: int,
    task_splits: list[list[int]], encoders: dict[str, EncoderSet], seed: int, *, writer=None,
    tag: str = "", progress=None,
) -> dict[str, Any]:
    """Continual head training with replay and KD. Returns the matrices per evaluator."""
    server, runtime = cfg.server, cfg.runtime
    device = runtime.device
    agg = dict(agg)
    num_tasks = len(task_splits)
    results = {
        name: {"class_il": np.zeros((num_tasks, num_tasks)), "task_il": np.zeros((num_tasks, num_tasks))}
        for name in encoders
    }
    seen: list[int] = []
    footnote_seconds = 0.0
    with rng_scope(seed):
        # The head is built inside the scope so the random draws follow the same order as
        # VCL_FPFT.run_continual_shared_head: head, then per task teacher, current, replay.
        head = _make_head(cfg, num_classes)
        with torch.no_grad():
            means = vcl._head_initial_means(agg, None)
            layer = head.fc if hasattr(head, "fc") else head
            layer.weight.copy_(F.normalize(means, p=2, dim=1).to(device))
            if getattr(layer, "bias", None) is not None:
                layer.bias.zero_()
        opt = vcl._adamw(head.parameters(), device=device, fast_gpu=runtime.fast_gpu,
                         lr=server.head_lr, weight_decay=server.head_wd)
        for task_id, cls_ids in enumerate(task_splits):
            cls_ids = [int(c) for c in cls_ids]
            teacher = _make_head(cfg, num_classes)
            teacher.load_state_dict(head.state_dict())
            teacher.requires_grad_(False).eval()
            prior_task = prior[cls_ids] / prior[cls_ids].sum().clamp_min(1e-8)

            started = time.perf_counter()
            fit = footnote2_fit(agg, cls_ids, prior_task, cfg, derive_seed(seed, "footnote2", task_id))
            agg = apply_footnote2(head, agg, fit, server.footnote2_use)
            footnote_seconds += time.perf_counter() - started

            synth_loader = vcl.make_synth_loader_weighted_subset(
                agg, cls_ids, prior_task, server.per_class_synth * len(cls_ids), server.batch_size,
                device=device,
            )
            replay_iter = None
            if seen:
                prior_old = prior[seen] / prior[seen].sum().clamp_min(1e-8)
                replay_iter = vcl.cycle_loader(vcl.make_synth_loader_weighted_subset(
                    agg, seen, prior_old, server.replay_per_old_class * len(seen), server.batch_size,
                    device=device,
                ))
            bar = vcl._tqdm(range(server.head_epochs), f"Head{tag} task {task_id + 1}", runtime.quiet)
            for epoch in bar:
                head.train()
                total = torch.zeros((), device=device)
                count = 0
                for z_cur, y_cur in synth_loader:
                    loss = F.cross_entropy(head(z_cur), y_cur)
                    if replay_iter is not None:
                        z_rep, y_rep = next(replay_iter)
                        with torch.no_grad():
                            teacher_logits = teacher(z_rep)
                        student_logits = head(z_rep)
                        loss = loss + F.cross_entropy(student_logits, y_rep) + server.distill_lambda * kd_loss(
                            student_logits, teacher_logits, server.distill_t,
                            direction=server.kd_direction, outputs=server.kd_outputs, old_classes=seen,
                        )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    total += loss.detach() * y_cur.numel()
                    count += y_cur.numel()
                epoch_loss = vcl._epoch_loss(total, count, f"continual task {task_id + 1} epoch {epoch + 1}")
                notify(progress, "epoch", loss=epoch_loss, task=task_id + 1, tasks=num_tasks, epoch=epoch + 1)
            seen.extend(c for c in cls_ids if c not in seen)
            notify(progress, "step", label=f"task {task_id + 1}/{num_tasks}")

            for name, encoder in encoders.items():
                for k in range(task_id + 1):
                    for mode, logit_classes in (("class_il", seen), ("task_il", task_splits[k])):
                        results[name][mode][task_id, k] = encoder.accuracy(
                            head, "test", task_splits[k], logit_classes, server.batch_size,
                        )
                if writer is not None:
                    row = results[name]["class_il"][task_id, : task_id + 1]
                    writer.add_scalar(f"server{tag}/{name}/class_il_seen_mean", float(row.mean()), task_id)
    everything = list(range(num_classes))
    for name, encoder in encoders.items():
        results[name]["overall_test"] = encoder.accuracy(head, "test", everything, everything, server.batch_size)
        results[name]["overall_val"] = encoder.accuracy(head, "val", everything, everything, server.batch_size)
    results["_footnote2_seconds"] = footnote_seconds
    results["_head"] = head
    return results


# =========================================================
# Server: readings
# =========================================================
def _reading_record(
    one_shot: dict[str, float], continual: dict[str, Any],
) -> dict[str, Any]:
    class_il, task_il = continual["class_il"], continual["task_il"]
    return {
        "one_shot_test_acc": one_shot["test"],
        "one_shot_val_acc": one_shot["val"],
        "overall_test_acc": continual["overall_test"],
        "overall_val_acc": continual["overall_val"],
        "class_il_acc_matrix": class_il.tolist(),
        "task_il_acc_matrix": task_il.tolist(),
        "class_il": paper_cl_metrics(class_il),
        "task_il": paper_cl_metrics(task_il),
    }


def _mean_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean over clients of each scalar and of each matrix. Metrics are the mean of the
    per-client metrics, because forgetting is not linear in the matrix."""
    def mean_of(path):
        values = []
        for record in records:
            value = record
            for key in path:
                value = value[key]
            values.append(value)
        return np.mean(np.asarray(values, dtype=np.float64), axis=0)

    out = {key: float(mean_of((key,))) for key in (
        "one_shot_test_acc", "one_shot_val_acc", "overall_test_acc", "overall_val_acc")}
    for key in ("class_il_acc_matrix", "task_il_acc_matrix"):
        out[key] = mean_of((key,)).tolist()
    for mode in ("class_il", "task_il"):
        out[mode] = {
            "avg_acc": float(mean_of((mode, "avg_acc"))),
            "avg_forgetting": float(mean_of((mode, "avg_forgetting"))),
            "per_task_forgetting": np.atleast_1d(mean_of((mode, "per_task_forgetting"))).tolist(),
        }
    return out


def _one_shot_scores(head, encoder: EncoderSet, num_classes: int, batch_size: int) -> dict[str, float]:
    everything = list(range(num_classes))
    return {split: encoder.accuracy(head, split, everything, everything, batch_size) for split in ("test", "val")}


def run_server_stage(
    cfg: FaithfulConfig, client_dir: str | Path, *, data: DataBundle | None = None, writer=None,
    report: ClientStageReport | None = None, progress=None,
) -> dict[str, Any]:
    """Run the requested readings from saved client artifacts. No client is retrained."""
    started = time.perf_counter()
    server, runtime, client = cfg.server, cfg.runtime, cfg.client
    data = data or load_data(client, runtime)
    report = report or load_client_stage(cfg, client_dir, data)
    artifacts = report.artifacts
    num_classes = data.num_classes
    wanted = set(server.readings)
    task_splits = split_tasks(num_classes, server.num_tasks)
    counts = sum(a.counts for a in artifacts)
    prior = class_prior(counts, server)
    timings: dict[str, float] = {}
    readings: dict[str, Any] = {}
    batch = server.batch_size

    probe = new_backbone(client, runtime)
    local_agg = agg_from_artifacts(artifacts, num_classes)

    if wanted & {"A", "B_local", "B_ensemble"}:
        tick = time.perf_counter()
        encoders: dict[str, EncoderSet] = {}
        client_sets: list[EncoderSet] = []
        if "A" in wanted:
            # Reading A: the initial backbone only. No client weight is read.
            probe.load_state_dict(report.initial["backbone_state"])
            encoders["A"] = EncoderSet({k: [v] for k, v in encode_eval_splits(probe, data, cfg).items()})
        if wanted & {"B_local", "B_ensemble"}:
            for artifact in artifacts:
                probe.load_state_dict(artifact.backbone_state)
                client_sets.append(EncoderSet({k: [v] for k, v in encode_eval_splits(probe, data, cfg).items()}))
        if "B_local" in wanted:
            for k, encoder in enumerate(client_sets):
                encoders[f"B_local_{k}"] = encoder
        if "B_ensemble" in wanted:
            encoders["B_ensemble"] = EncoderSet({
                split: [cache for encoder in client_sets for cache in encoder.caches[split]]
                for split in ("test", "val")
            })
        timings["encode_local_s"] = time.perf_counter() - tick
        notify(progress, "step", label="encoded")

        tick = time.perf_counter()
        head = train_one_shot_head(cfg, local_agg, prior, num_classes, derive_seed(client.seed, "oneshot-local"))
        one_shot = {name: _one_shot_scores(head, enc, num_classes, batch) for name, enc in encoders.items()}
        timings["one_shot_local_s"] = time.perf_counter() - tick
        notify(progress, "step", label="one-shot head")
        tick = time.perf_counter()
        continual = run_continual(
            cfg, local_agg, prior, num_classes, task_splits, encoders,
            derive_seed(client.seed, "continual-local"), writer=writer, tag="/local", progress=progress,
        )
        timings["continual_local_s"] = time.perf_counter() - tick
        records = {name: _reading_record(one_shot[name], continual[name]) for name in encoders}
        if "A" in wanted:
            readings["A"] = records["A"]
        if "B_local" in wanted:
            per_client = [records[f"B_local_{k}"] for k in range(len(client_sets))]
            readings["B_local"] = {**_mean_records(per_client), "per_client": per_client}
        if "B_ensemble" in wanted:
            readings["B_ensemble"] = records["B_ensemble"]

    if "C" in wanted:
        tick = time.perf_counter()
        averaged = average_state_backbone(cfg, artifacts)
        refit_agg = refit_in_averaged_space(cfg, data, averaged, artifacts, num_classes)
        timings["refit_c_s"] = time.perf_counter() - tick
        notify(progress, "step", label="refit (reading C)")
        tick = time.perf_counter()
        encoder = EncoderSet({k: [v] for k, v in encode_eval_splits(averaged, data, cfg).items()})
        head = train_one_shot_head(cfg, refit_agg, prior, num_classes, derive_seed(client.seed, "oneshot-c"))
        one_shot_c = _one_shot_scores(head, encoder, num_classes, batch)
        notify(progress, "step", label="one-shot head (reading C)")
        continual = run_continual(
            cfg, refit_agg, prior, num_classes, task_splits, {"C": encoder},
            derive_seed(client.seed, "continual-c"), writer=writer, tag="/C", progress=progress,
        )
        readings["C"] = _reading_record(one_shot_c, continual["C"])
        timings["server_c_s"] = time.perf_counter() - tick

    timings["server_total_s"] = time.perf_counter() - started
    return {
        "schema": RESULT_SCHEMA,
        "seed": client.seed,
        "dataset": client.dataset,
        "num_classes": num_classes,
        "task_splits": task_splits,
        "config": cfg.to_dict(),
        "client_fingerprint": report.config_fingerprint,
        "server_fingerprint": server_fingerprint(server),
        "code": code_version(),
        "client_label_counts": [a.counts.tolist() for a in artifacts],
        "mean_pairwise_mu_cosine": mean_pairwise_cosine(artifacts),
        "client_train_seconds": [a.train_seconds for a in artifacts],
        "client_final_train_loss": [
            a.final_train_loss if math.isfinite(a.final_train_loss) else None for a in artifacts
        ],
        "readings": readings,
        "timings": timings,
    }


def refit_in_averaged_space(
    cfg: FaithfulConfig, data: DataBundle, averaged: nn.Module, artifacts: list[ClientArtifact],
    num_classes: int,
) -> dict[int, list]:
    """Reading C: encode each client's training data with the averaged backbone and refit
    the class Gaussians in that space (variational Proxy-NCA, as the released code does)."""
    client, server, runtime = cfg.client, cfg.server, cfg.runtime
    train_parts, _ = partition_clients(client, data.train.y.cpu().numpy(), len(data.val))
    agg = {c: [] for c in range(num_classes)}
    for k, (artifact, indices) in enumerate(zip(artifacts, train_parts, strict=True)):
        Z, Y = embed_split(averaged, data.train, cfg, indices)
        with rng_scope(derive_seed(client.seed, "refit", k)):
            mu, chol = vcl.fit_feature_gaussians_vpnca_full(
                Z, Y, num_classes, mc_samples=client.mc_samples, prior_std=client.prior_std,
                init_sigma=client.init_sigma, kl_weight=client.kl_weight, scale=1.0,
                steps=server.refit_steps, lr=server.refit_lr, batch_size=server.batch_size,
                device=runtime.device, fast_gpu=runtime.fast_gpu,
            )
        for c in np.flatnonzero(artifact.counts):
            agg[int(c)].append((mu[c].cpu(), chol[c].cpu(), int(artifact.counts[c])))
    return agg


# =========================================================
# Orchestration
# =========================================================
def _fast_cuda_requested(runtime: RuntimeConfig) -> bool:
    return runtime.fast_gpu and torch.device(runtime.device).type == "cuda"


@contextmanager
def _cuda_fast_mode(cfg: FaithfulConfig):
    """cudnn.benchmark, TF32 and high matmul precision while the block runs, then restored."""
    if not _fast_cuda_requested(cfg.runtime):
        yield
        return
    benchmark, tf32 = torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32
    precision = torch.get_float32_matmul_precision()
    try:
        vcl._configure_fast_cuda()
        yield
    finally:
        torch.backends.cudnn.benchmark = benchmark
        torch.backends.cudnn.allow_tf32 = tf32
        torch.set_float32_matmul_precision(precision)


def run(
    cfg: FaithfulConfig, out_dir: str | Path, *, stage: str = "both", overwrite_clients: bool = False,
) -> dict[str, Any] | None:
    """Run the client stage, the server stage or both. The server stage writes one JSON."""
    if stage not in ("client", "server", "both"):
        raise ValueError("stage must be 'client', 'server' or 'both'")
    out_dir = Path(out_dir)
    client_dir = out_dir / "clients" / f"seed_{cfg.client.seed}"
    vcl_cfg = cfg.to_vcl()
    with _cuda_fast_mode(cfg), vcl.tensorboard_writer(vcl_cfg) as writer:
        data = load_data(cfg.client, cfg.runtime)
        report = None
        if stage in ("client", "both"):
            report = run_client_stage(
                cfg, client_dir, data=data, overwrite=overwrite_clients, writer=writer,
            )
        if stage == "client":
            return None
        result = run_server_stage(cfg, client_dir, data=data, writer=writer, report=report)
        if report is not None:
            result["client_stage"] = {"trained": report.trained, "reused": report.reused}
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"seed_{cfg.client.seed}_{result['server_fingerprint']}.json"
    _atomic_write_json(result, path)
    result["result_path"] = str(path)
    return result


# =========================================================
# Comparison with the paper (plan section 3)
# =========================================================
REPRODUCED = "reproduced"
NOT_REPRODUCED = "not reproduced"
EXCEEDS = "exceeds the paper"
INCONCLUSIVE = "inconclusive"
TOLERANCE = 2.0
MAX_HALF_WIDTH = 5.0
NEAR_ZERO_FORGETTING = 1.0


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_ppf(p: float, df: float) -> float:
    """Quantile of Student's t, by bisection on the exact CDF."""
    if not 0.0 < p < 1.0 or df <= 0:
        raise ValueError("p must be in (0, 1) and df positive")
    low, high = -1e4, 1e4
    for _ in range(200):
        mid = (low + high) / 2.0
        if t_cdf(mid, df) < p:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


@dataclass(frozen=True)
class Comparison:
    label: str
    mean: float
    sd: float
    n: int
    paper: float
    difference: float
    half_width: float
    lower: float
    upper: float
    p_inside: bool
    method: str


def compare_to_paper(
    values: list[float] | np.ndarray, paper: float, *, paper_sd: float | None = None,
    paper_n: int = 5,
) -> Comparison:
    """Label our seeds against one paper value (Tables 1-5) or a paper mean and SD (Table 6).

    Tables 1-5 (paper_sd=None): 95% prediction interval for one new run,
    m +/- t(0.975, n-1) * s * sqrt(1 + 1/n).
    Table 6 (paper_sd given, read as an SD over paper_n seeds): 95% Welch interval of the
    difference m - p.
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n < 2:
        raise ValueError("At least two seeds are needed")
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    d = mean - paper
    if paper_sd is None:
        half = t_ppf(0.975, n - 1) * sd * math.sqrt(1.0 + 1.0 / n)
        lower, upper = mean - half, mean + half
        inside = lower <= paper <= upper
        method = "prediction"
    else:
        va, vb = sd**2 / n, paper_sd**2 / paper_n
        se = math.sqrt(va + vb)
        if se == 0:
            half, inside = 0.0, d == 0
        else:
            df = (va + vb) ** 2 / ((va**2 / (n - 1) if va else 0.0) + (vb**2 / (paper_n - 1) if vb else 0.0))
            half = t_ppf(0.975, df) * se
            inside = abs(d) <= half
        lower, upper = d - half, d + half
        method = "welch"
    if abs(d) <= TOLERANCE and half <= MAX_HALF_WIDTH:
        label = REPRODUCED
    elif d < -TOLERANCE and not inside:
        label = NOT_REPRODUCED
    elif d > TOLERANCE and not inside:
        label = EXCEEDS
    else:
        label = INCONCLUSIVE
    return Comparison(label, mean, sd, n, paper, d, half, lower, upper, inside, method)


def table_verdict(labels: list[str]) -> dict[str, Any]:
    """A table is reproduced for a reading if every cell is reproduced or exceeds the paper."""
    counts = {name: labels.count(name) for name in (REPRODUCED, EXCEEDS, INCONCLUSIVE, NOT_REPRODUCED)}
    return {"reproduced": all(x in (REPRODUCED, EXCEEDS) for x in labels), "counts": counts}


def forgetting_near_zero(values: list[float]) -> bool:
    return float(np.mean(values)) <= NEAR_ZERO_FORGETTING


def table6_holds(labels_by_definition: dict[str, dict[str, str]]) -> dict[str, bool]:
    """Table 6 holds if one definition fits all its datasets under one partition."""
    return {
        definition: all(label in (REPRODUCED, EXCEEDS) for label in labels.values())
        for definition, labels in labels_by_definition.items()
    }


def config_from_dict(raw: dict[str, Any]) -> FaithfulConfig:
    """Rebuild a configuration from FaithfulConfig.to_dict()."""
    def build(cls, values):
        names = {f.name for f in fields(cls)}
        values = {k: v for k, v in values.items() if k in names}
        if "readings" in values:
            values["readings"] = tuple(values["readings"])
        return cls(**values)

    return FaithfulConfig(
        build(ClientConfig, raw["client"]), build(ServerConfig, raw["server"]),
        build(RuntimeConfig, raw.get("runtime", {})),
    )

