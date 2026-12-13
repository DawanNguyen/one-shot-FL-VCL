"""Stage 4a baselines: FedAvg, FedAvg(1), EWC and MAS, built on the faithful reproduction code.

FedAvg and FedAvg(1) use the same five client partitions as the method for every seed. EWC and
MAS train on the pooled images, task by task, with no replay and no access to old images.
Nothing here changes a function that the method's client or server fingerprints hash. The
baselines have their own fingerprint (`baseline_code_fingerprint`).

Penalty forms (the pre-registered settings do not fix them, so the originals are followed):
  EWC  (lambda / 2) * sum_i F_i (theta_i - theta*_i)^2, F = empirical Fisher: the mean over the
       task's training images of the squared per-image gradient of the log-likelihood.
  MAS  lambda * sum_i O_i (theta_i - theta*_i)^2, O = mean over the task's training images of the
       absolute per-image gradient of the squared L2 norm of the output logits.
In both, the importance is accumulated over the finished tasks (a sum), theta* is the parameter
vector at the end of the previous task, and the output covers the classes seen so far.
The importance of the last task is never used, so it is not computed.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import math
import pickle
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

try:
    from . import VCL_FPFT as vcl
    from . import faithful as fa
    from . import faithful_stages as stg
except ImportError:  # pragma: no cover - flat public checkout
    import faithful as fa
    import faithful_stages as stg
    import VCL_FPFT as vcl

BASELINE_CODE_VERSION = "1"
RESULT_SCHEMA = "vcl-fpft-faithful-baselines/1"
CHOICE_SCHEMA = "vcl-fpft-faithful-dev-choice/1"
STAGES = ("stage4a_dev", "stage4a_fedavg", "stage4a_cl")
METHODS = ("fedavg", "fedavg1", "ewc", "mas")
DEV_SEEDS = (42, 43)
CONFIRM_SEEDS = (47, 48, 49, 50, 51)
EWC_GRID = (10.0, 100.0, 1000.0, 10000.0)
MAS_GRID = (0.1, 1.0, 10.0, 100.0)
B2_THRESHOLD = (
    2.0  # points of validation Overall that make the alternative sampling worth running
)
FISHER_IMAGES_PER_SECOND = 35.0  # not timed: one image per forward and backward pass
TRAIN_IMAGES_PER_SECOND = 1185.0  # L4 speed test, compiled baseline cross-entropy step
DEFAULT_ROUNDS = 50

# Paper, Table 2 (Dirichlet) and Table 3 (IID): Overall accuracy of FedAvg and FedAvg(1).
TABLE23 = {
    ("bloodmnist", "a0.3"): {"fedavg": 87.49, "fedavg1": 16.92},
    ("dermamnist", "a0.3"): {"fedavg": 69.88, "fedavg1": 10.97},
    ("bloodmnist", "a0.6"): {"fedavg": 93.60, "fedavg1": 18.24},
    ("dermamnist", "a0.6"): {"fedavg": 72.72, "fedavg1": 66.88},
    ("bloodmnist", "iid"): {"fedavg": 93.51, "fedavg1": 13.74},
    ("dermamnist", "iid"): {"fedavg": 74.61, "fedavg1": 66.88},
}
# Paper, Table 6 (BloodMNIST), rows copied from Derakhshani et al. 2022: mean and SD over five seeds.
TABLE6_BASELINES = {
    "ewc": {"acc": (47.60, 7.30), "forgetting": (66.22, 14.36)},
    "mas": {"acc": (43.94, 6.96), "forgetting": (69.43, 12.90)},
}
TABLE6_NOTE = (
    "Reference only, no label. These rows come from Derakhshani et al. 2022: ResNet-18, 200 epochs "
    "per task, batch size 32. Our backbone, epochs and protocol differ, so the numbers are not "
    "comparable and the test is whether the method's lead holds under our settings."
)


class MissingDevChoiceError(RuntimeError):
    """stage4a_cl needs the strengths chosen by stage4a_dev."""


# =========================================================
# Configuration
# =========================================================
@dataclass(frozen=True)
class BaselineSettings:
    method: str  # "fedavg", "ewc" or "mas"; FedAvg(1) is FedAvg with one round
    rounds: int = DEFAULT_ROUNDS
    local_epochs: int = 1
    epochs_per_task: int = 50
    num_tasks: int = 4
    strength: float = 0.0
    weight_decay: float = 1e-4

    def __post_init__(self) -> None:
        if self.method not in ("fedavg", "ewc", "mas"):
            raise ValueError("method must be fedavg, ewc or mas")
        if (
            self.rounds < 1
            or self.local_epochs < 1
            or self.epochs_per_task < 0
            or self.num_tasks < 1
        ):
            raise ValueError("rounds, local_epochs and num_tasks must be positive")
        if self.strength < 0:
            raise ValueError("strength must be nonnegative")


@dataclass(frozen=True)
class BaselineConfig:
    client: fa.ClientConfig
    settings: BaselineSettings
    runtime: fa.RuntimeConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "client": asdict(self.client),
            "settings": asdict(self.settings),
            "runtime": asdict(self.runtime),
        }

    def identity(self) -> dict[str, Any]:
        """What a stored result must match. The runtime is not part of it."""
        return {"client": asdict(self.client), "settings": asdict(self.settings)}


@dataclass(frozen=True)
class BaselineJob:
    method: str  # fedavg, fedavg1, ewc, mas
    dataset: str
    partition: str  # a0.3, a0.6, iid for FedAvg; pooled for EWC and MAS
    seed: int
    sampling: str = "shuffle"  # FedAvg batch sampling (B2)
    strength: float = 0.0

    @property
    def key(self) -> str:
        if self.method in ("ewc", "mas"):
            return f"{self.method}_{self.dataset}_lam{self.strength:g}_seed{self.seed}"
        return f"{self.method}_{self.dataset}_{self.partition}_{self.sampling}_seed{self.seed}"


@dataclass(frozen=True)
class BaselinePlan:
    name: str
    jobs: tuple[BaselineJob, ...]
    notes: tuple[str, ...] = ()


def baseline_config(
    job: BaselineJob, runtime: fa.RuntimeConfig, *, debug: bool
) -> BaselineConfig:
    cl = job.method in ("ewc", "mas")
    mode, alpha = ("iid_uniform", 0.3) if cl else stg.PARTITIONS[job.partition]
    client = fa.ClientConfig(
        dataset=job.dataset,
        partition_mode=mode,
        alpha=alpha,
        seed=job.seed,
        sampling=job.sampling,
    )
    settings = BaselineSettings(
        method="fedavg" if job.method == "fedavg1" else job.method,
        rounds=1 if job.method == "fedavg1" else DEFAULT_ROUNDS,
        strength=job.strength,
    )
    if debug:
        client = fa.debug_config(fa.FaithfulConfig(client=client)).client
        settings = replace(settings, rounds=min(settings.rounds, 2), epochs_per_task=2)
    client = replace(
        client, epochs=settings.epochs_per_task if cl else settings.local_epochs
    )
    return BaselineConfig(client, settings, runtime)


# =========================================================
# Model, training and evaluation
# =========================================================
class BaselineModel(nn.Module):
    """The method's embedder with one linear head over all classes, trained with cross-entropy."""

    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, x):
        return self.head(self.backbone(x))


def initial_state(client: fa.ClientConfig, num_classes: int) -> dict[str, torch.Tensor]:
    """One start for every baseline run of a seed: the method's full backbone state plus a
    linear head drawn once from the run seed."""
    state = {
        f"backbone.{k}": v.clone() for k, v in fa.initial_backbone_state(client).items()
    }
    with fa.rng_scope(fa.derive_seed(client.seed, "baseline-head")):
        head = vcl.LinearHead(client.embed_dim, num_classes)
    state.update(
        {f"head.{k}": v.detach().clone() for k, v in head.state_dict().items()}
    )
    return state


def build_model(
    cfg: BaselineConfig, num_classes: int, state: dict[str, torch.Tensor]
) -> BaselineModel:
    backbone = fa.new_backbone(cfg.client, cfg.runtime)
    model = BaselineModel(backbone, vcl.LinearHead(cfg.client.embed_dim, num_classes))
    model.load_state_dict(state)
    return model.to(cfg.runtime.device)


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def weighted_average(
    states: list[dict[str, torch.Tensor]], sizes: list[int]
) -> dict[str, torch.Tensor]:
    """Average every tensor, weighted by client size. Integer tensors (BatchNorm counters)
    keep the first client's value. The sum is in float64, in client order."""
    total = float(sum(sizes))
    out: dict[str, torch.Tensor] = {}
    for key, first in states[0].items():
        if not first.is_floating_point():
            out[key] = first.clone()
            continue
        acc = torch.zeros_like(first, dtype=torch.float64)
        for state, size in zip(states, sizes, strict=True):
            acc += state[key].to(torch.float64) * (size / total)
        out[key] = acc.to(first.dtype)
    return out


def trainable(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def compile_enabled(runtime: fa.RuntimeConfig) -> bool:
    return (
        runtime.compile_backbone
        and torch.device(runtime.device).type == "cuda"
        and callable(getattr(torch, "compile", None))
    )


def _training_backbone(model: BaselineModel, runtime: fa.RuntimeConfig):
    """Wrap the live backbone for the training forward. Dynamo caches its forward code
    across jobs with fresh instances when the guards match."""
    if compile_enabled(runtime):
        return torch.compile(model.backbone, mode="default", dynamic=True)
    return None


def _train_epoch(
    model, loader, opt, loss_fn, device, dtype, scaler, training_backbone=None
):
    model.train()
    total = torch.zeros((), device=device)
    count = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).reshape(-1).long()
        opt.zero_grad(set_to_none=True)
        with vcl._autocast(dtype):
            logits = (
                model(x)
                if training_backbone is None
                else model.head(training_backbone(x))
            )
        loss = loss_fn(logits.float(), y)
        if scaler is None:
            loss.backward()
            opt.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        total += loss.detach() * y.numel()
        count += y.numel()
    return total, count


@torch.no_grad()
def predict_logits(
    model, images: fa.ImageSet, cfg: BaselineConfig, batch_size: int = 256
):
    model.eval()
    dtype = vcl._amp_dtype(
        cfg.runtime.device, cfg.runtime.use_amp, cfg.runtime.fast_gpu
    )
    logits, labels = [], []
    for x, y in fa.make_batches(images, None, batch_size, cfg.runtime.device):
        with vcl._autocast(dtype):
            out = model(x.to(cfg.runtime.device))
        logits.append(out.float().cpu())
        labels.append(y.cpu())
    return torch.cat(logits), torch.cat(labels)


def overall_accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return 100.0 * (logits.argmax(1) == y).sum().item() / max(1, y.numel())


def matrix_rows(
    logits: torch.Tensor, y: torch.Tensor, task_splits: list[list[int]], t: int
):
    """Row t of the unmasked (logits over the classes seen so far) and masked (logits of the
    task's own classes) accuracy matrices."""
    seen = [c for k in range(t + 1) for c in task_splits[k]]
    unmasked, masked = [], []
    for k in range(t + 1):
        rows = torch.isin(y, y.new_tensor(task_splits[k]))
        selected, target = logits[rows], y[rows]
        for out, classes in ((unmasked, seen), (masked, task_splits[k])):
            pred = vcl.mask_logits_to_classes(selected, classes).argmax(1)
            out.append(100.0 * (pred == target).sum().item() / max(1, target.numel()))
    return unmasked, masked


# =========================================================
# Checkpoints
# =========================================================
class Checkpoint:
    """One file per running job. Deleted when the job finishes."""

    def __init__(self, path: Path | None, cfg: BaselineConfig, data_id: str, log=print):
        self.path, self.log = path, log
        self.identity = json.dumps(
            {**cfg.identity(), "data_id": data_id}, sort_keys=True
        )
        self.code = baseline_code_fingerprint()
        self.compiled = compile_enabled(cfg.runtime)

    def load(self) -> dict[str, Any] | None:
        if self.path is None or not self.path.is_file():
            return None
        try:
            data = torch.load(self.path, map_location="cpu", weights_only=True)
        except (
            EOFError,
            OSError,
            RuntimeError,
            ValueError,
            pickle.UnpicklingError,
        ):  # truncated
            return None
        if not isinstance(data, dict) or not data.get("complete"):
            return None
        if data.get("identity") != self.identity:
            raise stg.StageMismatchError(
                f"{self.path} belongs to another configuration. "
                "Use a new Drive folder or set CLEAN_STAGE to delete this stage and rerun."
            )
        if data.get("code") != self.code:
            self.log(
                f"{self.path.name}: baseline code changed since this checkpoint, restarting the job"
            )
            return None
        if data.get("compiled") is not self.compiled:
            self.log(
                f"{self.path.name}: checkpoint compilation mode differs or is unknown, restarting the job"
            )
            return None
        return data

    def save(self, payload: dict[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fa._atomic_save(
            {
                **payload,
                "identity": self.identity,
                "code": self.code,
                "compiled": self.compiled,
                "complete": True,
            },
            self.path,
        )

    def delete(self) -> None:
        if self.path is not None:
            self.path.unlink(missing_ok=True)


class Scalars:
    """TensorBoard scalars of one job. Every value is also kept in a list that goes into the
    checkpoint, so a resumed job writes the earlier points again (the writer starts a fresh event
    file) and continues the step numbers. With no writer nothing is written and nothing else changes."""

    def __init__(self, writer=None, history: list | None = None):
        self.writer = writer
        self.history = [list(item) for item in (history or [])]
        if writer is not None:
            for tag, step, value in self.history:
                writer.add_scalar(tag, value, step)

    def add(self, tag: str, value: float, step: int) -> None:
        self.history.append([tag, int(step), float(value)])
        if self.writer is not None:
            self.writer.add_scalar(tag, float(value), int(step))


# =========================================================
# FedAvg
# =========================================================
def run_fedavg(
    cfg: BaselineConfig,
    data: fa.DataBundle,
    *,
    checkpoint: Checkpoint | None = None,
    progress=None,
    writer=None,
) -> dict[str, Any]:
    """Every client in every round, one fresh optimizer per client and round, one global model
    averaged by client size. Resumes after the last finished round."""
    client, settings, runtime = cfg.client, cfg.settings, cfg.runtime
    device = runtime.device
    parts, _ = fa.partition_clients(client, data.train.y.cpu().numpy(), len(data.val))
    sizes = [len(p) for p in parts]
    if min(sizes) == 0:
        raise ValueError("A client has no training samples")
    saved = checkpoint.load() if checkpoint else None
    if saved:
        state, done, losses = (
            saved["state"],
            int(saved["round"]),
            list(saved["round_losses"]),
        )
        scalars = Scalars(writer, saved["scalars"])
    else:
        state, done, losses = initial_state(client, data.num_classes), 0, []
        scalars = Scalars(writer)
    model = build_model(cfg, data.num_classes, state)
    training_backbone = (
        _training_backbone(model, runtime) if done < settings.rounds else None
    )
    dtype = vcl._amp_dtype(device, runtime.use_amp, runtime.fast_gpu)
    for r in range(done, settings.rounds):
        client_states, client_losses = [], []
        for cid, idx in enumerate(parts):
            with fa.rng_scope(fa.derive_seed(client.seed, "fedavg", r, cid)):
                model.load_state_dict(state)
                params = [p for _, p in trainable(model)]
                opt = vcl._adamw(
                    params,
                    device=device,
                    fast_gpu=runtime.fast_gpu,
                    lr=client.lr,
                    weight_decay=settings.weight_decay,
                )
                scaler = vcl._grad_scaler(dtype)
                loader = fa.make_batches(
                    data.train,
                    idx,
                    client.batch_size,
                    device,
                    shuffle=client.sampling == "shuffle",
                    balanced=client.sampling == "balanced",
                )
                for _ in range(settings.local_epochs):
                    total, count = _train_epoch(
                        model,
                        loader,
                        opt,
                        lambda z, y: F.cross_entropy(z, y),
                        device,
                        dtype,
                        scaler,
                        training_backbone,
                    )
                    loss = vcl._epoch_loss(
                        total, count, f"FedAvg round {r + 1} client {cid}"
                    )
                client_states.append(snapshot(model))
                client_losses.append(loss)
            fa.notify(
                progress,
                "baseline",
                advance=1,
                postfix={
                    "round": f"{r + 1}/{settings.rounds}",
                    "client": f"{cid + 1}/{len(parts)}",
                    "loss": f"{loss:.4f}",
                },
            )
        state = weighted_average(client_states, sizes)
        losses.append(float(np.mean(client_losses)))
        scalars.add("fedavg/mean_client_loss", losses[-1], r + 1)
        if checkpoint:
            checkpoint.save(
                {
                    "state": state,
                    "round": r + 1,
                    "round_losses": losses,
                    "scalars": scalars.history,
                }
            )
        fa.notify(progress, "saved", unit=r + 1)
    model.load_state_dict(state)
    test_logits, test_y = predict_logits(model, data.test, cfg)
    val_logits, val_y = predict_logits(model, data.val, cfg)
    return {
        "overall_test_acc": overall_accuracy(test_logits, test_y),
        "overall_val_acc": overall_accuracy(val_logits, val_y),
        "round_train_loss": losses,
        "client_sizes": sizes,
        "client_class_counts": [
            np.bincount(
                data.train.y.cpu().numpy()[p], minlength=data.num_classes
            ).tolist()
            for p in parts
        ],
        "_state": state,
    }


# =========================================================
# EWC and MAS
# =========================================================
def penalty_value(
    params: list[torch.Tensor],
    anchor: list[torch.Tensor] | None,
    omega: list[torch.Tensor] | None,
    strength: float,
    kind: str,
) -> torch.Tensor:
    """EWC: (strength / 2) sum omega (p - anchor)^2. MAS: strength sum omega (p - anchor)^2.
    Zero when no task has finished (no importance yet)."""
    if omega is None or anchor is None:
        return torch.zeros((), device=params[0].device)
    total = sum(
        (o * (p - a).pow(2)).sum()
        for p, a, o in zip(params, anchor, omega, strict=True)
    )
    return total * (strength / 2.0 if kind == "ewc" else strength)


def importance(
    model: nn.Module,
    images: fa.ImageSet,
    indices: np.ndarray,
    kind: str,
    n_seen: int,
    device: str,
) -> list[torch.Tensor]:
    """Per-image importance over one task's training images, averaged. EWC: squared gradient of
    the log-likelihood of the true label. MAS: absolute gradient of the squared L2 norm of the
    logits. Both use the logits of the classes seen so far."""
    model.eval()
    params = [p for _, p in trainable(model)]
    acc = [torch.zeros_like(p) for p in params]
    count = 0
    for x, y in fa.make_batches(images, indices, 1, device):
        logits = model(x.to(device))[:, :n_seen].float()
        if kind == "ewc":
            loss = F.cross_entropy(logits, y.to(device).reshape(-1).long())
        else:
            loss = logits.pow(2).sum()
        grads = torch.autograd.grad(loss, params)
        for a, g in zip(acc, grads, strict=True):
            a += g.pow(2) if kind == "ewc" else g.abs()
        count += 1
    return [a / max(1, count) for a in acc]


def run_cl(
    cfg: BaselineConfig,
    data: fa.DataBundle,
    *,
    checkpoint: Checkpoint | None = None,
    progress=None,
    writer=None,
) -> dict[str, Any]:
    """EWC or MAS over class-incremental tasks of pooled images. Task t trains on the real images of
    its own classes only. Resumes after the last finished task."""
    client, settings, runtime = cfg.client, cfg.settings, cfg.runtime
    device, kind = runtime.device, settings.method
    task_splits = fa.split_tasks(data.num_classes, settings.num_tasks)
    tasks = len(task_splits)
    y_train = data.train.y.cpu().numpy()
    saved = checkpoint.load() if checkpoint else None
    shape = (tasks, tasks)
    if saved:
        state, done = saved["state"], int(saved["task"])
        omega, anchor = saved["omega"], saved["anchor"]
        rows = {
            k: saved[k] for k in ("class_il", "task_il", "class_il_val", "task_il_val")
        }
        losses = list(saved["task_losses"])
        scalars = Scalars(writer, saved["scalars"])
    else:
        scalars = Scalars(writer)
        state, done, omega, anchor, losses = (
            initial_state(client, data.num_classes),
            0,
            None,
            None,
            [],
        )
        rows = {
            k: np.zeros(shape).tolist()
            for k in ("class_il", "task_il", "class_il_val", "task_il_val")
        }
    model = build_model(cfg, data.num_classes, state)
    training_backbone = (
        _training_backbone(model, runtime)
        if done < tasks and settings.epochs_per_task
        else None
    )
    named = trainable(model)
    params = [p for _, p in named]
    dtype = vcl._amp_dtype(device, runtime.use_amp, runtime.fast_gpu)
    if omega is not None:
        omega = [o.to(device) for o in omega]
        anchor = [a.to(device) for a in anchor]
    for t in range(done, tasks):
        n_seen = sum(len(task_splits[k]) for k in range(t + 1))
        if [c for k in range(t + 1) for c in task_splits[k]] != list(range(n_seen)):
            raise ValueError("Tasks must hold consecutive classes starting at 0")
        indices = np.flatnonzero(np.isin(y_train, task_splits[t]))
        fa.notify(
            progress,
            "baseline",
            advance=0,
            postfix={"task": f"{t + 1}/{tasks}", "phase": "train"},
        )
        with fa.rng_scope(fa.derive_seed(client.seed, "cl", t)):
            opt = vcl._adamw(
                params,
                device=device,
                fast_gpu=runtime.fast_gpu,
                lr=client.lr,
                weight_decay=settings.weight_decay,
            )
            scaler = vcl._grad_scaler(dtype)
            loader = fa.make_batches(
                data.train, indices, client.batch_size, device, shuffle=True
            )

            penalty_sum = torch.zeros((), device=device)

            def loss_fn(
                z, y, n=n_seen, importance_sum=omega, start=anchor, acc=penalty_sum
            ):
                loss = F.cross_entropy(z[:, :n], y)
                if importance_sum is not None and settings.strength > 0:
                    penalty = penalty_value(
                        params, start, importance_sum, settings.strength, kind
                    )
                    acc.add_(
                        penalty.detach() * y.numel()
                    )  # read once per epoch, with the loss
                    loss = loss + penalty
                return loss

            for epoch in range(1, settings.epochs_per_task + 1):
                penalty_sum.zero_()
                total, count = _train_epoch(
                    model,
                    loader,
                    opt,
                    loss_fn,
                    device,
                    dtype,
                    scaler,
                    training_backbone,
                )
                loss = vcl._epoch_loss(
                    total, count, f"{kind} task {t + 1} epoch {epoch}"
                )
                step = t * settings.epochs_per_task + epoch
                scalars.add(f"{kind}/total_loss", loss, step)
                scalars.add(f"{kind}/penalty", float(penalty_sum) / max(1, count), step)
                fa.notify(
                    progress,
                    "baseline",
                    advance=1,
                    postfix={
                        "task": f"{t + 1}/{tasks}",
                        "epoch": epoch,
                        "loss": f"{loss:.4f}",
                    },
                )
        losses.append(loss if settings.epochs_per_task else float("nan"))
        for split, images in (("", data.test), ("_val", data.val)):
            logits, labels = predict_logits(model, images, cfg)
            unmasked, masked = matrix_rows(logits, labels, task_splits, t)
            rows[f"class_il{split}"][t][: t + 1] = unmasked
            rows[f"task_il{split}"][t][: t + 1] = masked
            part = "val" if split else "test"
            scalars.add(
                f"{kind}/avg_acc_unmasked/{part}", float(np.mean(unmasked)), t + 1
            )
            scalars.add(f"{kind}/avg_acc_masked/{part}", float(np.mean(masked)), t + 1)
        if t < tasks - 1:
            fa.notify(
                progress,
                "baseline",
                advance=0,
                postfix={"task": f"{t + 1}/{tasks}", "phase": "importance"},
            )
            new = importance(model, data.train, indices, kind, n_seen, device)
            omega = (
                new
                if omega is None
                else [o + n for o, n in zip(omega, new, strict=True)]
            )
            anchor = [p.detach().clone() for p in params]
        if checkpoint:
            checkpoint.save(
                {
                    "state": snapshot(model),
                    "task": t + 1,
                    "task_losses": losses,
                    **rows,
                    "scalars": scalars.history,
                    "omega": None if omega is None else [o.cpu() for o in omega],
                    "anchor": None if anchor is None else [a.cpu() for a in anchor],
                }
            )
        fa.notify(progress, "saved", unit=t + 1)
    test_logits, test_y = predict_logits(model, data.test, cfg)
    val_logits, val_y = predict_logits(model, data.val, cfg)
    matrices = {k: np.asarray(v) for k, v in rows.items()}
    return {
        "overall_test_acc": overall_accuracy(test_logits, test_y),
        "overall_val_acc": overall_accuracy(val_logits, val_y),
        "class_il_acc_matrix": matrices["class_il"].tolist(),
        "task_il_acc_matrix": matrices["task_il"].tolist(),
        "class_il": fa.paper_cl_metrics(matrices["class_il"]),
        "task_il": fa.paper_cl_metrics(matrices["task_il"]),
        "class_il_val": fa.paper_cl_metrics(matrices["class_il_val"]),
        "task_il_val": fa.paper_cl_metrics(matrices["task_il_val"]),
        "task_train_loss": losses,
        "task_splits": task_splits,
        "_state": snapshot(model),
    }


# =========================================================
# Fingerprint
# =========================================================
def _baseline_code_objects() -> tuple[Any, ...]:
    return (
        vcl.MobileNetAttentionEmbedder,
        vcl.ResidentBatches,
        vcl._resize_normalize,
        vcl._adamw,
        vcl._amp_dtype,
        vcl._autocast,
        vcl._grad_scaler,
        vcl._epoch_loss,
        vcl.LinearHead,
        vcl.mask_logits_to_classes,
        vcl.IIDUniformPartitioner,
        vcl.IIDStratifiedPartitioner,
        vcl.DirichletPartitioner,
        vcl.build_class_incremental_tasks,
        fa.TinyEmbedder,
        fa.make_backbone,
        fa.new_backbone,
        fa.initial_backbone_state,
        fa.partition_clients,
        fa.make_batches,
        fa._prepare_images,
        fa.synthetic_splits,
        fa.derive_seed,
        fa.rng_scope,
        fa.split_tasks,
        fa.paper_cl_metrics,
        BaselineModel,
        initial_state,
        build_model,
        snapshot,
        weighted_average,
        trainable,
        compile_enabled,
        _training_backbone,
        _train_epoch,
        predict_logits,
        overall_accuracy,
        matrix_rows,
        run_fedavg,
        penalty_value,
        importance,
        run_cl,
    )


@functools.cache
def baseline_code_fingerprint() -> str:
    """Hash of the source that decides a baseline result. Computed once per process."""
    digest = hashlib.sha256(BASELINE_CODE_VERSION.encode())
    for item in _baseline_code_objects():
        digest.update(inspect.getsource(item).encode())
    return digest.hexdigest()[:16]


# =========================================================
# Stages
# =========================================================
def baseline_plan(
    stage: str,
    root: str | Path | None = None,
    *,
    debug: bool = False,
    runtime: fa.RuntimeConfig | None = None,
) -> BaselinePlan:
    if stage not in STAGES:
        raise ValueError(f"Unknown baseline stage {stage!r}. Choose one of {STAGES}")
    partitions = tuple(stg.PARTITIONS)
    if stage == "stage4a_dev":
        jobs = [
            BaselineJob(m, "bloodmnist", "a0.3", s, sampling=smp)
            for s in DEV_SEEDS
            for smp in ("shuffle", "balanced")
            for m in ("fedavg",)
        ]
        jobs += [
            BaselineJob(m, "bloodmnist", "pooled", s, strength=g)
            for s in DEV_SEEDS
            for m, grid in (("ewc", EWC_GRID), ("mas", MAS_GRID))
            for g in grid
        ]
        return BaselinePlan(stage, tuple(jobs))
    if stage == "stage4a_fedavg":
        jobs = [
            BaselineJob(m, d, p, s)
            for d in ("bloodmnist", "dermamnist")
            for p in partitions
            for m in ("fedavg", "fedavg1")
            for s in CONFIRM_SEEDS
        ]
        choice = (
            read_choice(root, debug=debug, required=False) if root is not None else None
        )
        notes = ()
        if (
            choice is not None
            and runtime is not None
            and compile_enabled(runtime)
            and not _compiled_choice(choice)
        ):
            notes = (
                (
                    "Ignoring choice.json from older code or without compiled provenance. "
                    "Run stage4a_dev in compiled mode for the confirmed sampling choice."
                ),
            )
            choice = None
        if choice and choice["fedavg_balanced_extra"]:
            jobs += [
                BaselineJob(m, "bloodmnist", "a0.3", s, sampling="balanced")
                for m in ("fedavg", "fedavg1")
                for s in CONFIRM_SEEDS
            ]
        return BaselinePlan(stage, tuple(jobs), notes)
    if root is None:
        raise MissingDevChoiceError(
            "stage4a_cl needs the root folder to find the strengths from stage4a_dev"
        )
    choice = read_choice(root, debug=debug, required=True)
    if (
        runtime is not None
        and compile_enabled(runtime)
        and not _compiled_choice(choice)
    ):
        raise MissingDevChoiceError(
            "choice.json came from older code or lacks compiled provenance. Run stage4a_dev in compiled mode again."
        )
    return BaselinePlan(
        stage,
        tuple(
            BaselineJob(
                m, "bloodmnist", "pooled", s, strength=float(choice[f"{m}_strength"])
            )
            for m in ("ewc", "mas")
            for s in CONFIRM_SEEDS
        ),
    )


def limit_for_debug(plan: BaselinePlan) -> BaselinePlan:
    """Debug runs use the first seed of every cell."""
    first: dict[tuple, int] = {}
    for job in plan.jobs:
        first.setdefault(replace(job, seed=0), job.seed)
    return replace(
        plan, jobs=tuple(j for j in plan.jobs if first[replace(j, seed=0)] == j.seed)
    )


def choice_path(root: str | Path) -> Path:
    return Path(root) / "stage4a_dev" / "choice.json"


def read_choice(
    root: str | Path, *, debug: bool, required: bool
) -> dict[str, Any] | None:
    path = choice_path(root)
    if not path.is_file():
        if required:
            raise MissingDevChoiceError(
                f"{path} is missing. Run stage4a_dev first: it chooses the EWC and MAS strengths."
            )
        return None
    choice = json.loads(path.read_text(encoding="utf-8"))
    if choice.get("schema") != CHOICE_SCHEMA or bool(choice.get("debug")) != debug:
        if required:
            raise MissingDevChoiceError(
                f"{path} was made for another schema or debug setting."
            )
        return None
    return choice


def _compiled_choice(choice: dict[str, Any]) -> bool:
    return (
        choice.get("baseline_code_fingerprint") == baseline_code_fingerprint()
        and choice.get("compiled") is True
    )


def grid_edge(strength: float, grid: tuple[float, ...]) -> str | None:
    """ "lowest" or "highest" when the chosen strength is an end of its grid, else None."""
    if strength == min(grid):
        return "lowest"
    return "highest" if strength == max(grid) else None


def edge_note(method: str, choice: dict[str, Any]) -> str | None:
    edge = choice.get(f"{method}_edge")
    if edge is None:
        return None
    return (
        f"{method.upper()} strength {choice[f'{method}_strength']:g} is the {edge} of its grid, so a better "
        "value may lie outside it. The grid stays fixed. Read every comparison with this baseline with that limit."
    )


def compute_choice(
    results: list[dict[str, Any]], seeds: list[int], *, debug: bool
) -> dict[str, Any] | None:
    """The pre-registered rule. Strength: highest mean unmasked validation Avg. Acc. over the dev
    seeds, the smaller strength on a tie. FedAvg sampling: balanced is also run on the confirmatory seeds
    if it raises validation Overall by more than 2.0 points over shuffling."""
    by_method: dict[str, dict[float, list[float]]] = {"ewc": {}, "mas": {}}
    sampling: dict[str, list[float]] = {"shuffle": [], "balanced": []}
    for r in results:
        record = r["record"]
        if r["method"] in by_method:
            by_method[r["method"]].setdefault(r["strength"], []).append(
                record["class_il_val"]["avg_acc"]
            )
        elif r["method"] == "fedavg":
            sampling[r["sampling"]].append(record["overall_val_acc"])
    grids = {"ewc": EWC_GRID, "mas": MAS_GRID}
    need = len(seeds)
    complete = (
        need > 0
        and all(len(by_method[m].get(g, [])) == need for m in grids for g in grids[m])
        and all(len(v) == need for v in sampling.values())
    )
    if not complete:
        return None
    table = {
        m: {f"{g:g}": float(np.mean(by_method[m][g])) for g in grids[m]} for m in grids
    }
    chosen = {
        m: min(grids[m], key=lambda g, m=m: (-table[m][f"{g:g}"], g)) for m in grids
    }
    shuffle_acc, balanced_acc = (
        float(np.mean(sampling["shuffle"])),
        float(np.mean(sampling["balanced"])),
    )
    return {
        "schema": CHOICE_SCHEMA,
        "debug": debug,
        "seeds": sorted(seeds),
        "ewc_strength": chosen["ewc"],
        "mas_strength": chosen["mas"],
        "ewc_edge": grid_edge(chosen["ewc"], EWC_GRID),
        "mas_edge": grid_edge(chosen["mas"], MAS_GRID),
        "fedavg_balanced_extra": balanced_acc - shuffle_acc > B2_THRESHOLD,
        "fedavg_val_overall": {"shuffle": shuffle_acc, "balanced": balanced_acc},
        "val_unmasked_avg_acc": table,
        "rule": (
            "strength: highest mean unmasked validation Avg. Acc. over the dev seeds, smaller strength on "
            "a tie. B2: balanced sampling is also run on seeds 47-51 if it raises validation Overall by "
            f"more than {B2_THRESHOLD} points."
        ),
        "baseline_code_fingerprint": baseline_code_fingerprint(),
    }


def choice_text(choice: dict[str, Any]) -> str:
    lines = [
        (
            f"Chosen EWC strength {choice['ewc_strength']:g}, MAS strength {choice['mas_strength']:g} "
            f"(mean unmasked validation Avg. Acc. over seeds {choice['seeds']})"
        )
    ]
    for m in ("ewc", "mas"):
        lines.append(
            f"  {m.upper()} grid: "
            + ", ".join(
                f"{k}: {v:.2f}" for k, v in choice["val_unmasked_avg_acc"][m].items()
            )
        )
    for m in ("ewc", "mas"):
        note = edge_note(m, choice)
        if note:
            lines.append(f"  Warning: {note}")
    f = choice["fedavg_val_overall"]
    lines.append(
        f"  FedAvg validation Overall: shuffle {f['shuffle']:.2f}, balanced {f['balanced']:.2f} -> "
        + (
            "balanced is also run on seeds 47-51"
            if choice["fedavg_balanced_extra"]
            else "shuffle only"
        )
    )
    return "\n".join(lines)


# ---- storage and state ------------------------------------------------
class BaselineStore:
    def __init__(self, root: str | Path, stage: str):
        self.base = Path(root) / stage

    def result_path(self, job: BaselineJob) -> Path:
        return self.base / "results" / f"{job.key}.json"

    def checkpoint_path(self, job: BaselineJob) -> Path:
        return self.base / "checkpoints" / f"{job.key}.pt"

    def tb_dir(self, job: BaselineJob) -> Path:
        return self.base / "tensorboard" / job.key


def result_state(path: Path, cfg: BaselineConfig) -> tuple[str, dict[str, Any] | None]:
    """A compiled session requires current code and a compiled result. Eager sessions
    can reuse all results from current code. Another scientific configuration raises."""
    if not path.is_file():
        return "missing", None
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return "missing", None
    expected = cfg.identity()
    config = stored.get("config", {})
    if (
        config.get("client") != expected["client"]
        or config.get("settings") != expected["settings"]
    ):
        raise stg.StageMismatchError(
            f"{path} was produced with another configuration. "
            "Use a new Drive folder or set CLEAN_STAGE to delete this stage and rerun."
        )
    if (
        stored.get("code", {}).get("baseline_code_fingerprint")
        != baseline_code_fingerprint()
    ):
        return "stale_code", stored
    if compile_enabled(cfg.runtime) and stored.get("compiled") is not True:
        return "needs_compile", stored
    return "current", stored


def _fedavg_seed_rows(
    store: BaselineStore,
    cell: BaselineJob,
    seeds: tuple[int, ...],
    runtime: fa.RuntimeConfig,
    *,
    debug: bool,
    compiled: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows, unavailable = [], []
    for seed in seeds:
        job = replace(cell, seed=seed)
        cfg = baseline_config(job, runtime, debug=debug)
        try:
            state, row = result_state(store.result_path(job), cfg)
        except stg.StageMismatchError:
            state, row = "different configuration", None
        if state == "current" and row is not None:
            identity = {
                "schema": RESULT_SCHEMA,
                "stage": stg.FEDAVG_EXTRA_STAGE,
                "job": job.key,
                "method": job.method,
                "dataset": job.dataset,
                "partition": job.partition,
                "sampling": job.sampling,
                "seed": seed,
            }
            record = row.get("record")
            value = record.get("overall_test_acc") if isinstance(record, dict) else None
            if any(row.get(key) != expected for key, expected in identity.items()):
                state = "incompatible result metadata"
            elif row.get("debug") is not debug or row.get("compiled") is not compiled:
                state = "different or unknown debug/compilation mode"
            elif not isinstance(value, (int, float)) or not math.isfinite(value):
                state = "missing or invalid Overall"
            else:
                rows.append(row)
                continue
        unavailable.append(f"seed {seed} ({state})")
    return rows, unavailable


def _overall_values(rows: list[dict[str, Any]]) -> list[float]:
    return [row["record"]["overall_test_acc"] for row in rows]


def fedavg_extra_plan(
    root: str | Path,
    *,
    debug: bool,
    runtime: fa.RuntimeConfig | None,
    selection: stg.Selection | None,
) -> BaselinePlan:
    stage = stg.FEDAVG_EXTRA_STAGE
    runtime = runtime or fa.RuntimeConfig(
        device="cpu" if debug else "cuda", compile_backbone=not debug
    )
    compiled = compile_enabled(runtime)
    if not debug and not compiled:
        raise ValueError("stage4a_fedavg EXTRA_SEEDS requires compiled CUDA training.")
    cells = tuple(
        job for job in baseline_plan(stage).jobs if job.seed == CONFIRM_SEEDS[0]
    )
    template = BaselinePlan(
        stage, tuple(replace(cell, seed=seed) for cell in cells for seed in stg.EXTRA_SEEDS)
    )
    selected = stg.select_plan(template, selection)
    store = BaselineStore(root, stage)
    eligible, notes = set(), []
    for cell in cells:
        name = f"{cell.method} {cell.dataset} {cell.partition} {cell.sampling}"
        rows, unavailable = _fedavg_seed_rows(
            store, cell, CONFIRM_SEEDS, runtime, debug=debug, compiled=compiled
        )
        if unavailable:
            notes.append(
                f"Ineligible: {name}: needs all five compatible results (seeds 47-51); "
                + ", ".join(unavailable)
            )
            continue
        paper = TABLE23[cell.dataset, cell.partition][cell.method]
        label = fa.compare_to_paper(_overall_values(rows), paper).label
        if label == fa.INCONCLUSIVE:
            notes.append(f"Eligible: {name}: inconclusive Overall")
            eligible.add(replace(cell, seed=0))
        else:
            notes.append(f"Ineligible: {name}: Overall decided ({label})")
    jobs = tuple(job for job in selected.jobs if replace(job, seed=0) in eligible)
    return BaselinePlan(stage, jobs, tuple(notes))


def job_seconds(job: BaselineJob, debug: bool = False) -> float:
    images = stg.DATASETS[job.dataset][0]
    if job.method == "fedavg1":
        return images / TRAIN_IMAGES_PER_SECOND
    if job.method == "fedavg":
        return images * DEFAULT_ROUNDS / TRAIN_IMAGES_PER_SECOND
    train = images * 50 / TRAIN_IMAGES_PER_SECOND
    return (
        train + 0.75 * images / FISHER_IMAGES_PER_SECOND
    )  # the last task needs no importance


def checkpoint_bytes(job: BaselineJob) -> int:
    state = stg.backbone_state_bytes()
    return state if job.method in ("fedavg", "fedavg1") else 3 * state


@dataclass
class BaselineRemaining:
    jobs: list[BaselineJob]
    seconds: float
    peak_drive_bytes: int
    notes: list[str]

    def describe(self) -> str:
        lines = [
            f"Remaining: {len(self.jobs)} jobs",
            *self.notes,
            (
                f"Estimated time {self.seconds / 3600:.1f} h "
                "(compiled L4 training; per-image importance speed is an estimate)"
            ),
            (
                f"Drive space: results are small; one checkpoint of up to {self.peak_drive_bytes / 2**20:.0f} "
                "MiB exists per running job and is deleted when the job finishes"
            ),
        ]
        return "\n".join(lines)


def remaining_work(
    plan: BaselinePlan, store: BaselineStore, runtime: fa.RuntimeConfig, *, debug: bool
) -> BaselineRemaining:
    todo = [
        j
        for j in plan.jobs
        if result_state(store.result_path(j), baseline_config(j, runtime, debug=debug))[
            0
        ]
        != "current"
    ]
    notes = list(plan.notes)
    if plan.name == "stage4a_dev":
        notes.append(
            "The stage ends by choosing the EWC and MAS strengths and the FedAvg sampling"
        )
    return BaselineRemaining(
        todo,
        sum(job_seconds(j) for j in todo),
        max((checkpoint_bytes(j) for j in todo), default=0),
        notes,
    )


def plan_text(
    plan: BaselinePlan, store: BaselineStore, runtime: fa.RuntimeConfig, debug: bool
) -> str:
    return (
        f"{plan.name}: {len(plan.jobs)} jobs\n"
        + remaining_work(plan, store, runtime, debug=debug).describe()
    )


def _write_choice(
    root: str | Path,
    whole: BaselinePlan,
    store: BaselineStore,
    runtime: fa.RuntimeConfig,
    debug: bool,
    say,
) -> None:
    """Choose only when every job of the whole grid has a current result in the folder, whichever session
    made it. A partial selection therefore never writes the file."""
    results = []
    for job in whole.jobs:
        state, stored = result_state(
            store.result_path(job), baseline_config(job, runtime, debug=debug)
        )
        if state == "current":
            results.append(stored)
    if len(results) < len(whole.jobs):
        say(
            f"Strengths not chosen yet: {len(results)} of {len(whole.jobs)} dev jobs are finished"
        )
        return
    modes = {_compilation_mode(result) for result in results}
    if len(modes) != 1 or "unknown" in modes:
        say(
            "Strengths not chosen: all dev results need the same recorded compilation mode. "
            "Run stage4a_dev in compiled mode for a uniform grid."
        )
        return
    choice = compute_choice(results, sorted({j.seed for j in whole.jobs}), debug=debug)
    if choice is None:
        return
    choice["compiled"] = modes == {"compiled"}
    path = choice_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if choice != read_choice(root, debug=debug, required=False):
        fa._atomic_write_json(choice, path)
    say(choice_text(choice))
    say(f"Stored in {path.name}")


def run_baseline_stage(
    stage: str,
    root: str | Path,
    *,
    debug: bool = False,
    runtime: fa.RuntimeConfig | None = None,
    clean: bool = False,
    log=print,
    progress: bool = True,
    selection: stg.Selection | None = None,
    extra_seeds: bool = False,
) -> stg.StageRun:
    """Run missing and stale jobs. A compiled run also replaces eager and unmarked results.
    FedAvg resumes after the last finished round and EWC and MAS after the last finished task."""
    if clean and extra_seeds:
        stg.clean_stage(root, stage, selection, extra_seeds=True)
    runtime = runtime or stg.runtime_config(debug=debug)
    store = BaselineStore(root, stage)
    if clean:
        import shutil

        shutil.rmtree(store.base, ignore_errors=True)
    if extra_seeds:
        plan = whole = stg.execution_plan(
            stage, root, debug=debug, extra_seeds=True, selection=selection, runtime=runtime
        )
    else:
        whole = baseline_plan(stage, root, debug=debug, runtime=runtime)
        plan = stg.select_plan(whole, selection)
        if debug:
            plan, whole = limit_for_debug(plan), limit_for_debug(whole)
    with fa._cuda_fast_mode(fa.FaithfulConfig(runtime=runtime)):
        return _run_jobs(stage, plan, whole, root, store, debug, runtime, log, progress)


def _run_jobs(
    stage, plan, whole, root, store, debug, runtime, log, progress
) -> stg.StageRun:
    todo = remaining_work(plan, store, runtime, debug=debug)
    log(f"{stage} | debug={debug} | {len(plan.jobs)} jobs")
    log(todo.describe())
    bars = stg.Progress(len(todo.jobs), enabled=progress)
    say = bars.write if (progress and log is print) else log
    started = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    ran, skipped = [], []
    data_cache: dict[tuple, fa.DataBundle] = {}
    try:
        for job in plan.jobs:
            cfg = baseline_config(job, runtime, debug=debug)
            state, stored = result_state(store.result_path(job), cfg)
            if state == "current":
                results[job.key] = stored
                skipped.append(job.key)
                continue
            if state == "stale_code":
                say(
                    f"{job.key}: baseline code changed since this result was made, rerunning the job"
                )
            elif state == "needs_compile":
                say(
                    f"{job.key}: result is eager or has unknown compilation mode, rerunning with compilation"
                )
            data_key = (
                cfg.client.dataset,
                cfg.client.seed if cfg.client.dataset == "synthetic" else 0,
            )
            if data_key not in data_cache:
                data_cache.clear()
                data_cache[data_key] = fa.load_data(cfg.client, runtime)
            data = data_cache[data_key]
            tick = time.perf_counter()
            cl = job.method in ("ewc", "mas")
            total = (
                cfg.settings.num_tasks * cfg.settings.epochs_per_task
                if cl
                else (cfg.settings.rounds * cfg.client.num_clients)
            )
            bars.begin(f"{job.key}", total)
            checkpoint = Checkpoint(store.checkpoint_path(job), cfg, data.data_id, say)
            logged = (
                replace(cfg.runtime, tb_logdir=str(store.tb_dir(job)))
                if runtime.tb_logdir
                else runtime
            )
            with vcl.tensorboard_writer(
                fa.FaithfulConfig(client=cfg.client, runtime=logged).to_vcl()
            ) as writer:
                record = (run_cl if cl else run_fedavg)(
                    cfg, data, checkpoint=checkpoint, progress=bars, writer=writer
                )
            record.pop("_state")
            result = {
                "schema": RESULT_SCHEMA,
                "stage": stage,
                "job": job.key,
                "method": job.method,
                "dataset": job.dataset,
                "partition": job.partition,
                "seed": job.seed,
                "sampling": job.sampling,
                "strength": job.strength,
                "debug": debug,
                "compiled": checkpoint.compiled,
                "config": cfg.identity(),
                "code": {
                    **fa.code_version(),
                    "baseline_code_fingerprint": baseline_code_fingerprint(),
                },
                "environment": fa.environment_info(),
                "record": record,
                "seconds": time.perf_counter() - tick,
            }
            store.result_path(job).parent.mkdir(parents=True, exist_ok=True)
            fa._atomic_write_json(result, store.result_path(job))
            checkpoint.delete()
            results[job.key] = result
            ran.append(job.key)
            bars.job_done()
            say(f"{job.key}: {time.perf_counter() - tick:.0f} s")
        if stage == "stage4a_dev":
            _write_choice(root, whole, store, runtime, debug, say)
        warning = _compilation_warning(load_results(root, stage))
        if warning:
            say(warning)
    finally:
        bars.close()
    return stg.StageRun(results, ran, skipped, time.perf_counter() - started)


# =========================================================
# Report
# =========================================================
def _ms(values: list[float]) -> str:
    return (
        f"{mean(values):.2f} +/- {stdev(values):.2f}"
        if len(values) > 1
        else f"{values[0]:.2f}"
    )


def load_results(root: str | Path, stage: str) -> list[dict[str, Any]]:
    folder = Path(root) / stage / "results"
    results = []
    for path in sorted(folder.glob("*.json")):
        try:
            results.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue  # also treated as missing on the training path
    return results


def _compilation_mode(result: dict[str, Any]) -> str:
    compiled = result.get("compiled")
    if compiled is True:
        return "compiled"
    if compiled is False:
        return "eager"
    return "unknown"


def _compilation_warning(results: list[dict[str, Any]]) -> str | None:
    modes = sorted({_compilation_mode(result) for result in results})
    if len(modes) > 1:
        return "Warning: mixed baseline compilation modes (" + ", ".join(modes) + ")."
    if modes == ["unknown"]:
        return "Warning: baseline compilation mode is unknown for these legacy results."
    return None


def _fedavg_row(
    prefix: str, values: list[float], paper: float | None, *, label: str | None = None
) -> str:
    cells = f"{prefix} | {len(values)} | {_ms(values)} | "
    if paper is not None and len(values) > 1:
        c = fa.compare_to_paper(values, paper)
        cells += (
            f"{c.paper:.2f} | {c.difference:+.2f} | {c.lower:.2f} to {c.upper:.2f} | "
            f"{label or c.label}"
        )
    else:
        cells += f"{paper if paper is not None else '-'} | - | - | -"
    return f"| {cells} |"


def _fedavg_table(results: list[dict[str, Any]], store: BaselineStore) -> str:
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in results:
        groups.setdefault(
            (r["dataset"], r["partition"], r["method"], r["sampling"]), []
        ).append(r)
    names = {"fedavg": "FedAvg (50 rounds)", "fedavg1": "FedAvg(1) (1 round)"}
    lines = [
        "| Dataset | Partition | Method | Sampling | Seeds | Overall | Paper | d | 95% interval | Label |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    notes = []
    has_ten_seeds = False
    for (dataset, partition, method, sampling), rows in sorted(groups.items()):
        prefix = f"{dataset} | {partition} | {names[method]} | {sampling}"
        paper = TABLE23.get((dataset, partition), {}).get(method)
        if sampling != "shuffle" or paper is None or not any(
            row["seed"] in stg.EXTRA_SEEDS for row in rows
        ):
            lines.append(_fedavg_row(prefix, _overall_values(rows), paper))
            continue
        original = [row for row in rows if row["seed"] in CONFIRM_SEEDS]
        debug = (original or rows)[0]["debug"]
        runtime = fa.RuntimeConfig()
        cell = BaselineJob(method, dataset, partition, CONFIRM_SEEDS[0])
        base, missing_base = _fedavg_seed_rows(
            store, cell, CONFIRM_SEEDS, runtime, debug=debug, compiled=not debug
        )
        added, missing_extra = _fedavg_seed_rows(
            store, cell, stg.EXTRA_SEEDS, runtime, debug=debug, compiled=not debug
        )
        if missing_base or missing_extra:
            if original:
                lines.append(_fedavg_row(prefix, _overall_values(original), paper))
            notes.append(
                f"Incomplete extra-seed comparison for {dataset} {partition} {method} "
                f"({len(base)}/5 original and {len(added)}/5 extra results compatible)."
            )
        else:
            values = _overall_values(base)
            first = fa.compare_to_paper(values, paper).label
            lines.append(_fedavg_row(prefix, values, paper))
            lines.append(
                _fedavg_row(
                    prefix,
                    values + _overall_values(added),
                    paper,
                    label=None if first == fa.INCONCLUSIVE else first,
                )
            )
            has_ten_seeds = True
    if has_ten_seeds:
        notes.insert(
            0,
            "Ten-seed rows show the combined statistics. Their label uses those ten seeds "
            "when the five-seed label was inconclusive and otherwise keeps the five-seed label.",
        )
    if notes:
        lines.extend(["", *notes])
    return "\n".join(lines)


def _cl_table(
    results: list[dict[str, Any]], choice: dict[str, Any] | None = None
) -> str:
    header = (
        "| Method | Strength | Seeds | Overall | Avg. Acc. unmasked | Avg. Acc. masked | Forgetting unmasked "
        "| Forgetting masked | Paper Avg. Acc. | Paper forgetting |"
    )
    lines = [TABLE6_NOTE, "", header, "|" + "---|" * 10]
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in results:
        groups.setdefault((r["method"], r["strength"]), []).append(r["record"])
    for (method, strength), records in sorted(groups.items()):
        cells = [
            _ms([x["overall_test_acc"] for x in records]),
            _ms([x["class_il"]["avg_acc"] for x in records]),
            _ms([x["task_il"]["avg_acc"] for x in records]),
            _ms([x["class_il"]["avg_forgetting"] for x in records]),
            _ms([x["task_il"]["avg_forgetting"] for x in records]),
        ]
        paper = TABLE6_BASELINES[method]
        lines.append(
            f"| {method.upper()} | {strength:g} | {len(records)} | "
            + " | ".join(cells)
            + f" | {paper['acc'][0]:.2f} +/- {paper['acc'][1]:.2f}"
            f" | {paper['forgetting'][0]:.2f} +/- {paper['forgetting'][1]:.2f} |"
        )
    notes = [n for m in ("ewc", "mas") if choice and (n := edge_note(m, choice))]
    return "\n".join(lines + ([""] + [f"Limit: {n}" for n in notes] if notes else []))


def _dev_table(results: list[dict[str, Any]], root: str | Path) -> str:
    out = []
    choice = read_choice(root, debug=any(r["debug"] for r in results), required=False)
    sampling = [r for r in results if r["method"] == "fedavg"]
    if sampling:
        out += [
            "### FedAvg batch sampling (validation Overall)\n",
            "| Sampling | Seeds | Validation Overall |",
            "|---|---|---|",
        ]
        for name in ("shuffle", "balanced"):
            values = [
                r["record"]["overall_val_acc"]
                for r in sampling
                if r["sampling"] == name
            ]
            if values:
                out.append(f"| {name} | {len(values)} | {_ms(values)} |")
        out.append("")
    for method in ("ewc", "mas"):
        rows = [r for r in results if r["method"] == method]
        if not rows:
            continue
        out += [
            f"### {method.upper()} strength grid (unmasked validation Avg. Acc.)\n",
            "| Strength | Seeds | Validation Avg. Acc. | Overall (test) |",
            "|---|---|---|---|",
        ]
        for strength in sorted({r["strength"] for r in rows}):
            sel = [r["record"] for r in rows if r["strength"] == strength]
            out.append(
                f"| {strength:g} | {len(sel)} | {_ms([x['class_il_val']['avg_acc'] for x in sel])} "
                f"| {_ms([x['overall_test_acc'] for x in sel])} |"
            )
        out.append("")
    out.append(
        choice_text(choice)
        if choice
        else "No choice stored yet: some dev jobs are missing."
    )
    return "\n".join(out)


def report_markdown(stage: str, root: str | Path) -> str:
    results = load_results(root, stage)
    if not results:
        return f"No results for {stage} yet."
    parts = [f"## Report for {stage}\n"]
    warning = _compilation_warning(results)
    if warning:
        parts.append(warning + "\n")
    else:
        parts.append(f"Training forward: {_compilation_mode(results[0])}.\n")
    parts.append(
        {
            "stage4a_dev": lambda: _dev_table(results, root),
            "stage4a_fedavg": lambda: _fedavg_table(results, BaselineStore(root, stage)),
            "stage4a_cl": lambda: _cl_table(
                results,
                read_choice(
                    root, debug=any(r["debug"] for r in results), required=False
                ),
            ),
        }[stage]()
    )
    environments = sorted(
        {json.dumps(r.get("environment"), sort_keys=True) for r in results}
    )
    parts += ["", "Environment: " + "; ".join(environments)]
    return "\n".join(parts)
