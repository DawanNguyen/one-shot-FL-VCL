"""Lean BloodMNIST baselines (Joint, Finetune, LwF, iCaRL, FedAvg(1)) for VCL-FPFT Phase 2."""

from __future__ import annotations

import math
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

try:
    from . import VCL_FPFT as vcl
except ImportError:
    import VCL_FPFT as vcl

BASELINES = ("joint", "finetune", "lwf", "icarl", "fedavg1")


@dataclass
class BaselineConfig:
    """Configuration for Step 3 lean BloodMNIST baselines."""

    baseline: str = "joint"
    preset: str = "fixed"
    dataset: str = "bloodmnist"
    data_root: str = "./data"
    num_clients: int = 5
    alpha: float = 0.3
    partition_mode: str = "dirichlet"
    min_size: int = 50
    seed: int = 42
    device: str = vcl.DEVICE
    embed_dim: int = 256
    backbone_trainable: bool = True
    batch_size: int = 128
    num_workers: int = 0
    epochs_emb: int = 50
    head_epochs: int = 100
    lr_emb: float = 1e-4
    wd_emb: float = 1e-4
    num_tasks: int = 4
    fix_bn: bool = True
    fix_dirichlet: bool = True
    distill_t: float = 2.0
    distill_lambda: float = 1.0
    icarl_memory: int = 200
    use_amp: bool = False
    fast_gpu: bool = False
    compile_backbone: bool = False
    quiet: bool = False
    progress_events: bool = False
    val_every: int | None = None
    debug: bool = False
    tb_logdir: str | None = None

    @classmethod
    def from_args(cls, **overrides: Any) -> BaselineConfig:
        base = cls()
        for key, value in overrides.items():
            if value is not None:
                if not hasattr(base, key):
                    raise ValueError(f"Unknown config field: {key}")
                setattr(base, key, value)
        if base.baseline not in BASELINES:
            raise ValueError(f"Unknown baseline: {base.baseline!r}. Expected one of {BASELINES}")
        if base.icarl_memory < 1:
            raise ValueError("icarl_memory must be >= 1")
        if base.distill_t <= 0:
            raise ValueError("distill_t must be > 0")
        if base.distill_lambda < 0:
            raise ValueError("distill_lambda must be >= 0")
        if base.debug:
            base.epochs_emb = min(base.epochs_emb, 2)
            base.head_epochs = min(base.head_epochs, 2)
        return base

    @property
    def resolved_val_every(self) -> int:
        interval = int(not self.fast_gpu) if self.val_every is None else self.val_every
        if type(interval) is not int or interval < 0:
            raise ValueError("val_every must be a nonnegative integer")
        return interval

    def progress(self, event: str, **fields: Any) -> None:
        vcl.emit_progress(self.progress_events, event, **fields)

    def info(self, *args: Any) -> None:
        if not self.quiet:
            print(*args)

    def to_dict(self) -> dict[str, Any]:
        config = asdict(self)
        del config["tb_logdir"]
        return {**config, "val_every": self.resolved_val_every}


def _compile_if_requested(backbone: nn.Module, cfg: BaselineConfig) -> nn.Module:
    if (
        cfg.compile_backbone
        and torch.device(cfg.device).type == "cuda"
        and callable(compile_fn := getattr(torch, "compile", None))
    ):
        return compile_fn(backbone, mode="default", dynamic=True)
    return backbone


def _make_subset_loader(
    ds,
    indices: list[int] | None,
    resident: tuple[torch.Tensor, torch.Tensor] | None,
    cfg: BaselineConfig,
    *,
    shuffle: bool = False,
    balanced: bool = False,
):
    device = cfg.device
    pin_memory = torch.device(device).type == "cuda"
    if resident is not None:
        idx_tensor = None if indices is None else torch.as_tensor(indices, dtype=torch.long, device=device)
        return vcl.ResidentBatches(
            *resident,
            cfg.batch_size,
            indices=idx_tensor,
            shuffle=shuffle,
            balanced=balanced,
            image_batches=True,
        )
    sub = ds if indices is None else Subset(ds, indices)
    if balanced:
        labels = vcl._extract_ds_labels(sub)
        num_classes = int(labels.max()) + 1
        counts = np.bincount(labels, minlength=num_classes)
        weights = 1.0 / (counts[labels] + 1e-6)
        sampler = torch.utils.data.WeightedRandomSampler(weights, len(weights), replacement=True)
        return DataLoader(
            sub,
            batch_size=cfg.batch_size,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=pin_memory,
            persistent_workers=cfg.num_workers > 0,
        )
    return DataLoader(
        sub,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=cfg.num_workers > 0,
    )


def _train_step_loop(
    backbone: nn.Module,
    head: nn.Module,
    loader,
    loss_fn,
    cfg: BaselineConfig,
    *,
    training_forward: nn.Module | None = None,
    epoch_callback=None,
) -> None:
    device = cfg.device
    forward = backbone if training_forward is None else training_forward
    dtype = vcl._amp_dtype(device, cfg.use_amp, cfg.fast_gpu)
    scaler = vcl._grad_scaler(dtype)
    params = list(backbone.parameters()) + list(head.parameters())
    opt = vcl._adamw(params, device=device, fast_gpu=cfg.fast_gpu, lr=cfg.lr_emb, weight_decay=cfg.wd_emb)
    for epoch in range(1, cfg.epochs_emb + 1):
        backbone.train()
        head.train()
        total = torch.zeros((), device=device) if cfg.fast_gpu else 0.0
        count = 0
        bar = vcl._tqdm(loader, f"Train ep={epoch}", cfg.quiet)
        for x, y in bar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).reshape(-1).long()
            opt.zero_grad(set_to_none=True)
            with vcl._autocast(dtype):
                logits = head(forward(x))
                loss = loss_fn(x, y, logits)
            if scaler is None:
                loss.backward()
            else:
                scaler.scale(loss).backward()
            if scaler is None:
                opt.step()
            else:
                scaler.step(opt)
                scaler.update()
            count += y.numel()
            total += (loss.detach() if cfg.fast_gpu else loss.item()) * y.numel()
            if not cfg.fast_gpu:
                bar.set_postfix(loss=f"{total / count:.4f}")
        avg_loss = vcl._epoch_loss(total, count, f"train epoch {epoch}")
        if epoch_callback is not None:
            epoch_callback(epoch, avg_loss)


def _build_target_map(active_classes: list[int], num_classes: int, device: str) -> torch.Tensor:
    target_map = torch.full((num_classes,), -1, dtype=torch.long, device=device)
    target_map[active_classes] = torch.arange(len(active_classes), device=device)
    return target_map


@torch.no_grad()
def _cached_test_embeddings(
    backbone: nn.Module, test_loader, cfg: BaselineConfig, *, normalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return vcl.collect_embeddings(
        backbone,
        test_loader,
        normalize=normalize,
        device=cfg.device,
        use_amp=cfg.use_amp,
        fast_gpu=cfg.fast_gpu,
        resident=True,
    )


@torch.no_grad()
def _eval_linear_on_cache(
    head: nn.Module,
    cache: tuple[torch.Tensor, torch.Tensor],
    eval_class_ids: list[int],
    logit_class_ids: list[int],
    cfg: BaselineConfig,
) -> float:
    dtype = vcl._amp_dtype(cfg.device, cfg.use_amp, cfg.fast_gpu)
    pred, target = vcl._cached_eval_predictions(head, cache, eval_class_ids, logit_class_ids, cfg.batch_size, dtype)
    if target.numel() == 0:
        return 0.0
    return 100.0 * float((pred == target).sum().item()) / float(target.numel())


@torch.no_grad()
def _eval_linear_overall(
    backbone: nn.Module,
    head: nn.Module,
    test_loader,
    seen_classes: list[int],
    cfg: BaselineConfig,
    cache: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[float, float]:
    if cache is None:
        cache = _cached_test_embeddings(backbone, test_loader, cfg, normalize=False)
    z, y = cache
    head.eval()
    dtype = vcl._amp_dtype(cfg.device, cfg.use_amp, cfg.fast_gpu)
    tot, cor, loss_sum = 0, 0, 0.0
    target_map = None
    for idx in torch.arange(y.numel(), device=y.device).split(cfg.batch_size):
        with vcl._autocast(dtype):
            logits = head(z[idx])
            masked = vcl.mask_logits_to_classes(logits, seen_classes)
            if target_map is None:
                target_map = _build_target_map(seen_classes, logits.shape[1], str(y.device))
            mapped_y = target_map[y[idx]]
            valid = mapped_y >= 0
            loss = F.cross_entropy(logits[valid][:, seen_classes], mapped_y[valid]) if valid.any() else None
        tot += idx.numel()
        cor += int((masked.argmax(1) == y[idx]).sum().item())
        if loss is not None:
            loss_sum += float(loss.item()) * int(valid.sum().item())
    acc = 100.0 * cor / max(1, tot)
    avg_loss = loss_sum / max(1, tot)
    return acc, avg_loss


def select_herding_exemplars(embeddings: torch.Tensor, count: int) -> list[int]:
    """Select up to `count` exemplars via canonical iCaRL herding on L2-normalized embeddings."""
    n = embeddings.shape[0]
    if n == 0 or count <= 0:
        return []
    k = min(count, n)
    z = F.normalize(embeddings.detach().float().cpu(), p=2, dim=1)
    class_mean = z.mean(dim=0)
    selected: list[int] = []
    used = torch.zeros(n, dtype=torch.bool)
    running_sum = torch.zeros_like(class_mean)
    for step in range(k):
        candidate_means = (running_sum.unsqueeze(0) + z) / float(step + 1)
        dists = torch.linalg.vector_norm(class_mean.unsqueeze(0) - candidate_means, dim=1)
        dists[used] = math.inf
        best = int(torch.argmin(dists).item())
        selected.append(best)
        used[best] = True
        running_sum = running_sum + z[best]
    return selected


@torch.no_grad()
def _compute_nme_prototypes(
    backbone: nn.Module,
    train_ds,
    resident_train: tuple[torch.Tensor, torch.Tensor] | None,
    exemplars: dict[int, list[int]],
    seen_classes: list[int],
    cfg: BaselineConfig,
) -> dict[int, torch.Tensor]:
    prototypes: dict[int, torch.Tensor] = {}
    for cls_id in seen_classes:
        indices = exemplars.get(cls_id, [])
        if not indices:
            continue
        loader = _make_subset_loader(train_ds, indices, resident_train, cfg, shuffle=False)
        z, _ = vcl.collect_embeddings(
            backbone,
            loader,
            normalize=True,
            device=cfg.device,
            use_amp=cfg.use_amp,
            fast_gpu=cfg.fast_gpu,
            resident=True,
        )
        prototypes[cls_id] = F.normalize(z.mean(dim=0), p=2, dim=0)
    return prototypes


@torch.no_grad()
def _eval_nme_on_cache(
    prototypes: dict[int, torch.Tensor],
    cache: tuple[torch.Tensor, torch.Tensor],
    eval_class_ids: list[int],
    logit_class_ids: list[int],
) -> float:
    z, y = cache
    indices = torch.where(torch.isin(y, y.new_tensor(eval_class_ids)))[0]
    if indices.numel() == 0:
        return 0.0
    valid_classes = [c for c in logit_class_ids if c in prototypes]
    if not valid_classes:
        return 0.0
    proto_mat = torch.stack([prototypes[c] for c in valid_classes], dim=0).to(z.device)
    sims = z[indices] @ proto_mat.T
    pred_idx = sims.argmax(dim=1)
    class_tensor = y.new_tensor(valid_classes)
    pred = class_tensor[pred_idx]
    return 100.0 * float((pred == y[indices]).sum().item()) / float(indices.numel())


def _frozen_teacher(backbone: nn.Module, head: nn.Module) -> tuple[nn.Module, nn.Module]:
    t_backbone = deepcopy(backbone).eval()
    t_head = deepcopy(head).eval()
    for mod in (t_backbone, t_head):
        for param in mod.parameters():
            param.requires_grad_(False)
    return t_backbone, t_head


def _non_cl_summary(
    backbone: nn.Module,
    head: nn.Module,
    test_loader,
    task_splits: list[list[int]],
    num_classes: int,
    cfg: BaselineConfig,
    *,
    communication_rounds: int,
    baseline_info: dict[str, Any],
) -> dict[str, Any]:
    all_classes = list(range(num_classes))
    cache = _cached_test_embeddings(backbone, test_loader, cfg, normalize=False)
    overall_acc, overall_loss = _eval_linear_overall(backbone, head, test_loader, all_classes, cfg, cache=cache)
    cil_accs = [_eval_linear_on_cache(head, cache, cls_ids, all_classes, cfg) for cls_ids in task_splits]
    til_accs = [_eval_linear_on_cache(head, cache, cls_ids, cls_ids, cfg) for cls_ids in task_splits]
    zero_forget = [0.0] * max(0, len(task_splits) - 1)
    return {
        "seed": cfg.seed,
        "preset": cfg.preset,
        "config": cfg.to_dict(),
        "communication_rounds": communication_rounds,
        "baseline_info": baseline_info,
        "one_shot_test_loss": float(overall_loss),
        "one_shot_test_acc": float(overall_acc),
        "overall_test_acc": float(overall_acc),
        "class_il": {
            "avg_acc": float(np.mean(cil_accs)),
            "avg_forgetting": 0.0,
            "per_task_forgetting": zero_forget,
        },
        "task_il": {
            "avg_acc": float(np.mean(til_accs)),
            "avg_forgetting": 0.0,
            "per_task_forgetting": list(zero_forget),
        },
        "class_il_acc_matrix": [cil_accs],
        "task_il_acc_matrix": [til_accs],
        "task_splits": task_splits,
    }


def _baseline_joint(
    make_backbone,
    train_ds,
    resident_train,
    test_loader,
    task_splits: list[list[int]],
    num_classes: int,
    cfg: BaselineConfig,
    writer=None,
) -> dict[str, Any]:
    device = cfg.device
    backbone = make_backbone()
    training_forward = _compile_if_requested(backbone, cfg)
    head = vcl.CEClassifier(cfg.embed_dim, num_classes).to(device)
    loader = _make_subset_loader(train_ds, None, resident_train, cfg, shuffle=True)

    def on_epoch(epoch: int, avg_loss: float) -> None:
        cfg.progress("train_epoch", epoch=epoch, epochs=cfg.epochs_emb, loss=avg_loss)
        if writer is not None:
            writer.add_scalar("joint/train_loss", avg_loss, epoch)
            writer.flush()

    _train_step_loop(
        backbone,
        head,
        loader,
        lambda _x, y, logits: F.cross_entropy(logits, y),
        cfg,
        training_forward=training_forward,
        epoch_callback=on_epoch,
    )
    return _non_cl_summary(
        backbone,
        head,
        test_loader,
        task_splits,
        num_classes,
        cfg,
        communication_rounds=0,
        baseline_info={
            "baseline": "joint",
            "setting": "centralized",
            "cl_applicable": False,
            "memory_budget": 0,
        },
    )


def _baseline_sequential_ce(
    make_backbone,
    train_ds,
    resident_train,
    test_loader,
    task_splits: list[list[int]],
    num_classes: int,
    cfg: BaselineConfig,
    *,
    use_lwf: bool,
    writer=None,
) -> dict[str, Any]:
    device = cfg.device
    backbone = make_backbone()
    training_forward = _compile_if_requested(backbone, cfg)
    head = vcl.CEClassifier(cfg.embed_dim, num_classes).to(device)
    num_tasks = len(task_splits)
    cil_mat = np.zeros((num_tasks, num_tasks), dtype=np.float64)
    til_mat = np.zeros((num_tasks, num_tasks), dtype=np.float64)
    seen_classes: list[int] = []
    dtype = vcl._amp_dtype(device, cfg.use_amp, cfg.fast_gpu)

    for task_id, cls_ids in enumerate(task_splits):
        active_classes = seen_classes + cls_ids
        target_map = _build_target_map(active_classes, num_classes, device)
        task_idx = vcl.make_task_subset_indices(train_ds, cls_ids)
        loader = _make_subset_loader(train_ds, task_idx, resident_train, cfg, shuffle=True)
        teacher = _frozen_teacher(backbone, head) if (use_lwf and task_id > 0) else None
        old_classes = list(seen_classes)

        def loss_fn(
            x, y, logits, active=active_classes, tmap=target_map, teach=teacher, old=old_classes, temp=cfg.distill_t,
        ):
            loss_ce = F.cross_entropy(logits[:, active], tmap[y])
            if teach is None or not old:
                return loss_ce
            t_backbone, t_head = teach
            with torch.no_grad(), vcl._autocast(dtype):
                t_logits = t_head(t_backbone(x))
            loss_kd = (temp**2) * F.kl_div(
                F.log_softmax(logits[:, old].float() / temp, dim=1),
                F.softmax(t_logits[:, old].float() / temp, dim=1),
                reduction="batchmean",
            )
            return loss_ce + cfg.distill_lambda * loss_kd

        def on_epoch(epoch: int, avg_loss: float, tid: int = task_id) -> None:
            cfg.progress("task_epoch", task=tid + 1, num_tasks=num_tasks, epoch=epoch, epochs=cfg.epochs_emb, loss=avg_loss)
            if writer is not None:
                writer.add_scalar(f"{cfg.baseline}/task_{tid}/train_loss", avg_loss, epoch)
                writer.flush()

        _train_step_loop(
            backbone,
            head,
            loader,
            loss_fn,
            cfg,
            training_forward=training_forward,
            epoch_callback=on_epoch,
        )
        seen_classes = active_classes
        cache = _cached_test_embeddings(backbone, test_loader, cfg, normalize=False)
        for eval_id in range(task_id + 1):
            eval_cls = task_splits[eval_id]
            cil_mat[task_id, eval_id] = _eval_linear_on_cache(head, cache, eval_cls, seen_classes, cfg)
            til_mat[task_id, eval_id] = _eval_linear_on_cache(head, cache, eval_cls, eval_cls, cfg)
        cfg.progress("cl_task", task=task_id + 1, num_tasks=num_tasks)

    overall_acc, overall_loss = _eval_linear_overall(backbone, head, test_loader, seen_classes, cfg, cache=cache)
    cil = vcl.compute_cl_metrics(cil_mat)
    til = vcl.compute_cl_metrics(til_mat)
    baseline_info: dict[str, Any] = {
        "baseline": cfg.baseline,
        "setting": "centralized",
        "cl_applicable": True,
        "memory_budget": 0,
    }
    if use_lwf:
        baseline_info["distill_t"] = float(cfg.distill_t)
        baseline_info["distill_lambda"] = float(cfg.distill_lambda)

    return {
        "seed": cfg.seed,
        "preset": cfg.preset,
        "config": cfg.to_dict(),
        "communication_rounds": 0,
        "baseline_info": baseline_info,
        "one_shot_test_loss": float(overall_loss),
        "one_shot_test_acc": float(overall_acc),
        "overall_test_acc": float(overall_acc),
        "class_il": cil,
        "task_il": til,
        "class_il_acc_matrix": cil_mat.tolist(),
        "task_il_acc_matrix": til_mat.tolist(),
        "task_splits": task_splits,
    }


def _baseline_icarl(
    make_backbone,
    train_ds,
    resident_train,
    test_loader,
    task_splits: list[list[int]],
    num_classes: int,
    cfg: BaselineConfig,
    writer=None,
) -> dict[str, Any]:
    device = cfg.device
    backbone = make_backbone()
    training_forward = _compile_if_requested(backbone, cfg)
    head = vcl.CEClassifier(cfg.embed_dim, num_classes).to(device)
    num_tasks = len(task_splits)
    cil_mat = np.zeros((num_tasks, num_tasks), dtype=np.float64)
    til_mat = np.zeros((num_tasks, num_tasks), dtype=np.float64)
    seen_classes: list[int] = []
    exemplars: dict[int, list[int]] = {}
    memory_budget = cfg.icarl_memory
    dtype = vcl._amp_dtype(device, cfg.use_amp, cfg.fast_gpu)

    for task_id, cls_ids in enumerate(task_splits):
        active_classes = seen_classes + cls_ids
        target_map = _build_target_map(active_classes, num_classes, device)
        task_idx = vcl.make_task_subset_indices(train_ds, cls_ids)
        replay_idx = [idx for cls_id in seen_classes for idx in exemplars.get(cls_id, [])]
        combined_idx = task_idx + replay_idx
        loader = _make_subset_loader(train_ds, combined_idx, resident_train, cfg, shuffle=True)
        teacher = _frozen_teacher(backbone, head) if task_id > 0 else None
        old_classes = list(seen_classes)

        def loss_fn(
            x, y, logits, active=active_classes, tmap=target_map, teach=teacher, old=old_classes, temp=cfg.distill_t,
        ):
            targets = F.one_hot(tmap[y], num_classes=len(active)).float()
            if teach is not None and old:
                t_backbone, t_head = teach
                with torch.no_grad(), vcl._autocast(dtype):
                    t_logits = t_head(t_backbone(x))
                targets[:, : len(old)] = torch.sigmoid(t_logits[:, old].float())
            return F.binary_cross_entropy_with_logits(logits[:, active].float(), targets)

        def on_epoch(epoch: int, avg_loss: float, tid: int = task_id) -> None:
            cfg.progress("task_epoch", task=tid + 1, num_tasks=num_tasks, epoch=epoch, epochs=cfg.epochs_emb, loss=avg_loss)
            if writer is not None:
                writer.add_scalar(f"icarl/task_{tid}/train_loss", avg_loss, epoch)
                writer.flush()

        _train_step_loop(
            backbone,
            head,
            loader,
            loss_fn,
            cfg,
            training_forward=training_forward,
            epoch_callback=on_epoch,
        )

        # Exemplar management after Task task_id
        seen_classes = active_classes
        m_per_class = max(1, memory_budget // len(seen_classes))
        for old_cls in old_classes:
            exemplars[old_cls] = exemplars[old_cls][:m_per_class]
        for new_cls in cls_ids:
            cls_indices = vcl.make_task_subset_indices(train_ds, [new_cls])
            cls_loader = _make_subset_loader(train_ds, cls_indices, resident_train, cfg, shuffle=False)
            z_cls, _ = vcl.collect_embeddings(
                backbone,
                cls_loader,
                normalize=True,
                device=device,
                use_amp=cfg.use_amp,
                fast_gpu=cfg.fast_gpu,
                resident=False,
            )
            picked = select_herding_exemplars(z_cls, m_per_class)
            exemplars[new_cls] = [cls_indices[i] for i in picked]

        total_exemplars = sum(len(v) for v in exemplars.values())
        if memory_budget >= len(seen_classes) and total_exemplars > memory_budget:
            raise AssertionError(f"iCaRL exemplar count {total_exemplars} exceeds budget {memory_budget}")

        prototypes = _compute_nme_prototypes(backbone, train_ds, resident_train, exemplars, seen_classes, cfg)
        raw_cache = _cached_test_embeddings(backbone, test_loader, cfg, normalize=False)
        norm_cache = (F.normalize(raw_cache[0], p=2, dim=1), raw_cache[1])
        for eval_id in range(task_id + 1):
            eval_cls = task_splits[eval_id]
            cil_mat[task_id, eval_id] = _eval_nme_on_cache(prototypes, norm_cache, eval_cls, seen_classes)
            til_mat[task_id, eval_id] = _eval_nme_on_cache(prototypes, norm_cache, eval_cls, eval_cls)
        cfg.progress("cl_task", task=task_id + 1, num_tasks=num_tasks)

    overall_acc = _eval_nme_on_cache(prototypes, norm_cache, seen_classes, seen_classes)
    linear_acc, linear_loss = _eval_linear_overall(backbone, head, test_loader, seen_classes, cfg, cache=raw_cache)
    cil = vcl.compute_cl_metrics(cil_mat)
    til = vcl.compute_cl_metrics(til_mat)
    return {
        "seed": cfg.seed,
        "preset": cfg.preset,
        "config": cfg.to_dict(),
        "communication_rounds": 0,
        "baseline_info": {
            "baseline": "icarl",
            "setting": "centralized",
            "cl_applicable": True,
            "memory_budget": memory_budget,
            "classifier": "nme",
            "exemplars_per_class_final": m_per_class,
            "total_exemplars_final": sum(len(v) for v in exemplars.values()),
            "linear_head_overall_test_acc": float(linear_acc),
        },
        "one_shot_test_loss": float(linear_loss),
        "one_shot_test_acc": float(overall_acc),
        "overall_test_acc": float(overall_acc),
        "class_il": cil,
        "task_il": til,
        "class_il_acc_matrix": cil_mat.tolist(),
        "task_il_acc_matrix": til_mat.tolist(),
        "task_splits": task_splits,
    }


def _baseline_fedavg1(
    make_backbone,
    train_ds,
    y_train_all: np.ndarray,
    resident_train,
    test_loader,
    task_splits: list[list[int]],
    num_classes: int,
    cfg: BaselineConfig,
    writer=None,
) -> dict[str, Any]:
    device = cfg.device
    min_size = min(cfg.min_size, max(5, len(y_train_all) // (cfg.num_clients * 4))) if cfg.debug else cfg.min_size
    tr_part = vcl.DirichletPartitioner(
        y_train_all,
        cfg.num_clients,
        cfg.alpha,
        min_size=min_size,
        seed=cfg.seed,
        fix_dirichlet=cfg.fix_dirichlet,
    )

    if cfg.compile_backbone:
        raw = make_backbone()
        backbone_states = [vcl._backbone_snapshot(raw)]
        for _ in range(1, cfg.num_clients):
            backbone_states.append(vcl._backbone_snapshot(vcl.MobileNetAttentionEmbedder(
                cfg.embed_dim, cfg.backbone_trainable, in_channels=3, fix_bn=cfg.fix_bn,
            )))
        backbones = [raw] * cfg.num_clients
    else:
        backbones = [make_backbone() for _ in range(cfg.num_clients)]
        backbone_states = None

    training_forward = _compile_if_requested(backbones[0], cfg) if cfg.compile_backbone else None
    heads = [vcl.CEClassifier(cfg.embed_dim, num_classes).to(device) for _ in range(cfg.num_clients)]
    head_states = []
    trained_backbone_states = []

    for cid in range(cfg.num_clients):
        backbone = backbones[cid]
        if backbone_states is not None:
            backbone.load_state_dict(backbone_states[cid])
            backbone.zero_grad(set_to_none=True)
        tr_idx = tr_part.load_partition(cid)
        loader = _make_subset_loader(train_ds, tr_idx, resident_train, cfg, balanced=True)

        def on_epoch(epoch: int, avg_loss: float, client: int = cid) -> None:
            cfg.progress(
                "client_epoch",
                client=client + 1,
                num_clients=cfg.num_clients,
                epoch=epoch,
                epochs=cfg.epochs_emb,
                loss=avg_loss,
            )
            if writer is not None:
                writer.add_scalar(f"fedavg1/client_{client}/train_loss", avg_loss, epoch)
                writer.flush()

        _train_step_loop(
            backbone,
            heads[cid],
            loader,
            lambda _x, y, logits: F.cross_entropy(logits, y),
            cfg,
            training_forward=training_forward,
            epoch_callback=on_epoch,
        )
        trained_backbone_states.append(vcl._backbone_snapshot(backbone))
        head_states.append(vcl._backbone_snapshot(heads[cid]))

    global_backbone = backbones[0]
    vcl._load_fedavg(global_backbone, trained_backbone_states, device)
    global_head = vcl.CEClassifier(cfg.embed_dim, num_classes).to(device)
    vcl._load_fedavg(global_head, head_states, device)
    cfg.progress("fedavg")

    return _non_cl_summary(
        global_backbone,
        global_head,
        test_loader,
        task_splits,
        num_classes,
        cfg,
        communication_rounds=1,
        baseline_info={
            "baseline": "fedavg1",
            "setting": "federated_1round",
            "cl_applicable": False,
            "memory_budget": 0,
        },
    )


def _run_baseline(cfg: BaselineConfig, *, writer=None) -> dict[str, Any]:
    vcl.set_seed(cfg.seed)
    device = cfg.device
    pin_memory = torch.device(device).type == "cuda"
    fast_cuda = cfg.fast_gpu and pin_memory

    def make_backbone() -> nn.Module:
        model = vcl.MobileNetAttentionEmbedder(
            cfg.embed_dim, cfg.backbone_trainable, in_channels=3, fix_bn=cfg.fix_bn,
        ).to(device)
        return model.to(memory_format=torch.channels_last) if fast_cuda else model

    cfg.info(
        f"Using device: {device} | baseline={cfg.baseline} | fix_bn={cfg.fix_bn} | "
        f"fix_dirichlet={cfg.fix_dirichlet} | debug={cfg.debug}"
    )

    train_ds, _val_ds, test_ds, y_train_all, _in_ch, num_classes = vcl.build_medmnist(
        cfg.dataset, data_root=cfg.data_root, **({"quiet": True} if cfg.quiet else {})
    )
    if cfg.debug:
        train_ds = vcl._make_debug_subset(
            train_ds, max_samples=max(400, cfg.num_clients * 40), seed=cfg.seed, labels=y_train_all
        )
        test_ds = vcl._make_debug_subset(test_ds, max_samples=240, seed=cfg.seed)
    y_train_all = vcl._extract_ds_labels(train_ds)
    resident_train = vcl._resident_images(train_ds, device) if cfg.fast_gpu and vcl._has_raw_images(train_ds) else None
    test_loader = vcl._image_loader(test_ds, cfg, device)
    task_splits = vcl.build_class_incremental_tasks(num_classes, cfg.num_tasks)

    if cfg.baseline == "joint":
        result = _baseline_joint(make_backbone, train_ds, resident_train, test_loader, task_splits, num_classes, cfg, writer)
    elif cfg.baseline == "finetune":
        result = _baseline_sequential_ce(
            make_backbone, train_ds, resident_train, test_loader, task_splits, num_classes, cfg, use_lwf=False, writer=writer
        )
    elif cfg.baseline == "lwf":
        result = _baseline_sequential_ce(
            make_backbone, train_ds, resident_train, test_loader, task_splits, num_classes, cfg, use_lwf=True, writer=writer
        )
    elif cfg.baseline == "icarl":
        result = _baseline_icarl(make_backbone, train_ds, resident_train, test_loader, task_splits, num_classes, cfg, writer)
    elif cfg.baseline == "fedavg1":
        result = _baseline_fedavg1(
            make_backbone, train_ds, y_train_all, resident_train, test_loader, task_splits, num_classes, cfg, writer
        )
    else:
        raise ValueError(f"Unsupported baseline: {cfg.baseline!r}")

    if writer is not None:
        final_metrics = {
            "overall_test_acc": result["overall_test_acc"],
            "communication_rounds": result["communication_rounds"],
            "class_il_avg_acc": result["class_il"]["avg_acc"],
            "class_il_avg_forgetting": result["class_il"]["avg_forgetting"],
            "task_il_avg_acc": result["task_il"]["avg_acc"],
            "task_il_avg_forgetting": result["task_il"]["avg_forgetting"],
        }
        final_step = max(0, len(task_splits) - 1)
        for metric, value in final_metrics.items():
            writer.add_scalar(f"summary/{metric}", value, final_step)
        writer.add_hparams(
            {key: value for key, value in cfg.to_dict().items() if isinstance(value, (bool, int, float, str))},
            {f"hparam/{key}": value for key, value in final_metrics.items()},
            run_name=".",
        )

    cfg.info(f"Baseline {cfg.baseline} evaluation done.")
    return result


def main(cfg: BaselineConfig | None = None, *, writer=None) -> dict[str, Any]:
    if cfg is None:
        cfg = BaselineConfig.from_args()
    with (vcl.tensorboard_writer(cfg) if writer is None else nullcontext(writer)) as active_writer:
        if not cfg.fast_gpu or torch.device(cfg.device).type != "cuda":
            return _run_baseline(cfg, writer=active_writer)
        benchmark = torch.backends.cudnn.benchmark
        cudnn_tf32 = torch.backends.cudnn.allow_tf32
        precision = torch.get_float32_matmul_precision()
        try:
            vcl._configure_fast_cuda()
            return _run_baseline(cfg, writer=active_writer)
        finally:
            torch.backends.cudnn.benchmark = benchmark
            torch.backends.cudnn.allow_tf32 = cudnn_tf32
            torch.set_float32_matmul_precision(precision)
