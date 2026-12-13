"""Stage 3 mixed client architectures and evaluation for the faithful reproduction.

CIFAR VGG and Wide ResNet feature extractors adapted from:
https://github.com/myeongkyunkang/E-FedISCA/blob/main/models/vgg.py
https://github.com/myeongkyunkang/E-FedISCA/blob/main/models/wresnet.py
Kang's VGG credits HobbitLong/RepDistiller. Kang's Wide ResNet credits
polo5/ZeroShotKnowledgeTransfer and original author Wei Yang.

MIT License

Copyright (c) 2025 Myeongkyun Kang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import hashlib
import inspect
import json
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from tqdm.auto import tqdm

try:
    from . import faithful as fa
    from . import faithful_stages as st
except ImportError:  # pragma: no cover - flat public checkout
    import faithful as fa
    import faithful_stages as st

NETWORKS = ("MobileNet-Attention", "ResNet34", "WRN-16-2", "VGG8-BN", "VGG16-BN")
READINGS = ("A_local", "B_local", "B_ensemble")
TARGETS = {"bloodmnist": (95.24, 99.16), "dermamnist": (75.16, 88.50)}
REFERENCES = {"bloodmnist": "stage1_main", "dermamnist": "stage2a"}
METRICS = {
    "overall": "Overall",
    "acc_masked": "Masked AvgAcc",
    "acc_unmasked": "Unmasked AvgAcc",
    "forg_masked": "Masked Forgetting",
    "forg_unmasked": "Unmasked Forgetting",
}
SETTINGS = (
    "H1. VGG16-BN. H2. ImageNet weights for MobileNet-Attention, ResNet34 and VGG16-BN. "
    "**Random initialization for Kang's WRN-16-2 and VGG8-BN.**\n\n"
    "H3. 224×224 inputs. H4. MobileNet-Attention keeps its own head. The other networks "
    "use global average pooling, bias-free Kaiming-normal projection to 256, affine "
    "LayerNorm and L2 normalization. H5. BatchNorm is frozen for clients 0/1/4 and "
    "trainable for clients 2/3. H6. Client order is " + ", ".join(NETWORKS) + ".\n\n"
    "H7. Separate proxies, AdamW at 1e-4 with weight decay 1e-4, 50 epochs, batch 128 "
    "and CUDA compilation. OOM stops the run. H8. Kang's VGG8-BN has three pools at "
    "224 pixels (28×28 before GAP). WRN-16-2 has a stride-1 stem and group strides "
    "1/2/2 (56×56 before GAP). H9. B_ensemble uses the same probability averaging "
    "as Stages 1–2. H10. Same-seed/split B_local differences use paired 95% t intervals "
    "for Overall and both AvgAcc variants."
)


class MobileNet(fa.vcl.MobileNetAttentionEmbedder):
    def forward(self, x):
        return F.normalize(super().forward(x), dim=1)


def _kang_init(features):
    for layer in features.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)


class WideBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.dropout = nn.Dropout(0.0)
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)
            if in_channels != out_channels else None
        )

    def forward(self, x):
        preactivated = F.relu(self.bn1(x), inplace=True)
        residual = x if self.shortcut is None else self.shortcut(preactivated)
        out = F.relu(self.bn2(self.conv1(preactivated)), inplace=True)
        return torch.add(residual, self.conv2(self.dropout(out)))


class WideResNetFeatures(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            WideBlock(16, 32, 1), WideBlock(32, 32, 1),
            WideBlock(32, 64, 2), WideBlock(64, 64, 1),
            WideBlock(64, 128, 2), WideBlock(128, 128, 1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        _kang_init(self)


class VGG8Features(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (3, 64, 128, 256, 512, 512)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o))
            for i, o in pairwise(channels)
        )
        self.pool = nn.MaxPool2d(2, stride=2)
        _kang_init(self)

    def forward(self, x):
        height = x.shape[2]
        x = self.pool(F.relu(self.blocks[0](x)))
        x = self.pool(F.relu(self.blocks[1](x)))
        x = self.pool(F.relu(self.blocks[2](x)))
        x = F.relu(self.blocks[3](x))
        if height == 64:
            x = self.pool(x)
        return F.relu(self.blocks[4](x))


class GapEmbedder(nn.Module):
    def __init__(self, features, feat_dim, embed_dim, *, fix_bn=False):
        super().__init__()
        self.features = features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(feat_dim, embed_dim, bias=False)
        self.neck = nn.LayerNorm(embed_dim, elementwise_affine=True)
        nn.init.kaiming_normal_(self.fc.weight, nonlinearity="linear")
        self.frozen_bn = tuple(
            module for module in features.modules()
            if fix_bn and isinstance(module, nn.modules.batchnorm._BatchNorm)
        )
        for module in self.frozen_bn:
            module.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        for module in self.frozen_bn:
            module.eval()
        return self

    def forward(self, x):
        return F.normalize(self.neck(self.fc(self.pool(self.features(x)).flatten(1))), dim=1)


def make_backbone(cid: int, *, pretrained: bool = True, embed_dim: int = 256) -> nn.Module:
    if cid == 0:
        return MobileNet(embed_dim=embed_dim, fix_bn=True, pretrained=pretrained)
    if cid == 1:
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        features = nn.Sequential(*list(models.resnet34(weights=weights).children())[:-2])
        return GapEmbedder(features, 512, embed_dim, fix_bn=True)
    if cid == 2:
        return GapEmbedder(WideResNetFeatures(), 128, embed_dim)
    if cid == 3:
        return GapEmbedder(VGG8Features(), 512, embed_dim)
    if cid == 4:
        weights = models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None
        return GapEmbedder(models.vgg16_bn(weights=weights).features, 512, embed_dim, fix_bn=True)
    raise ValueError(f"Unknown Stage 3 client {cid}")


def stage3_code_fingerprint() -> str:
    """Hash executable Stage 3 code and constants, independent of checkout layout."""
    source = inspect.getsource(inspect.getmodule(stage3_code_fingerprint))
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def stage_plan(stage):
    datasets = ("bloodmnist",) if stage == "stage3_smoke" else tuple(TARGETS)
    seeds = (42,) if stage == "stage3_smoke" else st.CONFIRM_SEEDS
    items = []
    for dataset in datasets:
        for seed in seeds:
            client = st.ClientJob(dataset, "iid", seed)
            items.append((client, [st.ServerJob(client, readings=READINGS)]))
    return st._plan(stage, items)


def job_config(job, runtime, debug):
    # The shared ServerConfig understands A rather than A_local. Only this module
    # evaluates the Stage 3 reading names. The server training primitives ignore them.
    return st.job_config(job.client, replace(job, readings=("A", "B_local", "B_ensemble")),
                         runtime, debug=debug)


def _expected_config(cfg):
    config = cfg.to_dict()
    config["server"]["readings"] = list(READINGS)
    return config


def _read_result(store, job, debug, *, strict=True):
    path = store.result_path(job)
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    expected = _expected_config(job_config(job, fa.RuntimeConfig(), debug))
    code = row.get("code", {})
    compatible = (
        row.get("debug") == debug
        and row.get("stage") == store.stage
        and row.get("job") == job.key
        and all(row.get("config", {}).get(key) == expected[key] for key in ("server", "client"))
        and code.get("stage3_code_fingerprint") == stage3_code_fingerprint()
        and code.get("client_code_fingerprint") == fa.client_code_fingerprint()
        and code.get("server_code_fingerprint") == fa.server_code_fingerprint()
    )
    if not compatible:
        if strict:
            raise st.StageMismatchError(f"{path} has different Stage 3 configuration or code.")
        return None
    if set(row.get("readings", {})) == set(READINGS):
        return row
    return None


def _rows(store, job, seeds, debug):
    return [
        row for seed in seeds
        if (row := _read_result(store, st._with_seed(job, seed), debug, strict=False)) is not None
    ]


def extra_seed_plan(root, debug, selection):
    store = st.Store(root, "stage3_iid")
    template = st._reseed(stage_plan(store.stage), store.stage, st.EXTRA_SEEDS)
    selected = st.select_plan(template, selection)
    selected_datasets = {client.dataset for client in selected.clients}
    eligible = set()
    notes = []
    for job in stage_plan(store.stage).servers[::len(st.CONFIRM_SEEDS)]:
        if job.client.dataset not in selected_datasets:
            continue
        base = _rows(store, job, st.CONFIRM_SEEDS, debug)
        if len(base) != len(st.CONFIRM_SEEDS):
            notes.append(f"{job.client.dataset}: needs five current results ({len(base)}/5).")
        elif _comparison(base, "B_local", "overall", TARGETS[job.client.dataset][0]).label == fa.INCONCLUSIVE:
            eligible.add(job.client.dataset)
            notes.append(f"{job.client.dataset}: eligible, B_local Overall inconclusive.")
        else:
            notes.append(f"{job.client.dataset}: B_local Overall already decided.")
    plan = st._with_servers(selected, tuple(job for job in selected.servers if job.client.dataset in eligible))
    return replace(plan, notes=tuple(notes))


def plan_text(plan, store, debug):
    pending = [job for job in plan.servers if _read_result(store, job, debug) is None]
    return "\n".join([
        f"{plan.name}: {len(plan.servers)} seeds selected, {len(pending)} pending seed results.",
        "Each pending seed checks its five individual client checkpoints before training.",
        *plan.notes,
    ])


@dataclass(frozen=True)
class Upload:
    """Only the VI upload crosses into synthetic server training."""

    mu: torch.Tensor
    L: torch.Tensor
    counts: np.ndarray


def _initial_backbone(cfg, cid, *, pretrained):
    seed = cfg.client.seed
    start = fa.derive_seed(seed, "initial-backbone", cid) if cid else fa.derive_seed(seed, "initial-backbone")
    with fa.rng_scope(start):
        return make_backbone(cid, pretrained=pretrained, embed_dim=cfg.client.embed_dim)


def _client_checkpoint(store, job, cfg, data, cid, indices, backbone, *, log, progress):
    path = fa.artifact_path(store.client_dir(job.client), cid)
    config_fp = fa.config_fingerprint(cfg, data.data_id)
    fingerprint = fa.client_fingerprint(f"{stage3_code_fingerprint()}:{config_fp}", cid)
    keys = (*fa._ARTIFACT_KEYS, "performance")
    checkpoint = fa._load_complete(path, keys)
    if checkpoint is not None:
        artifact = fa._artifact_from_dict(checkpoint)
        if (artifact.fingerprint != fingerprint or artifact.client_id != cid
                or not fa._check_shapes(artifact, data.num_classes, cfg.client.embed_dim)):
            raise fa.ArtifactMismatchError(f"{path} has different Stage 3 client configuration or code.")
        performance = {**checkpoint["performance"]}
        log(f"{job.key} client {cid} {NETWORKS[cid]}: checkpoint loaded")
        return artifact, performance, True

    path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.runtime.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    initial = {"backbone_state": fa.vcl._backbone_snapshot(backbone)}
    compile_settings = (
        torch._dynamo.config.patch(suppress_errors=False, fail_on_recompile_limit_hit=True)
        if cuda else nullcontext()
    )
    with compile_settings:
        forward = torch.compile(backbone, mode="default", dynamic=True) if cuda else None
        with (
            _writer(store, f"{job.key}/client_{cid}") as writer,
            tqdm(total=cfg.client.epochs, desc=f"Client {cid} {NETWORKS[cid]}",
                 disable=not progress, leave=True) as bar,
        ):
            # The faithful client helper owns the Eq. 1–2 optimizer and loss.
            def epoch_done(_cid, _epoch, loss):
                bar.set_postfix(loss=f"{loss:.4f}")
                bar.update()

            artifact = fa.train_client(
                cfg, data, cid, *indices, initial, backbone, fingerprint,
                training_forward=forward, writer=writer, step_log=epoch_done,
            )
    if cuda:
        torch.cuda.synchronize(device)
    performance = {
        "network": NETWORKS[cid],
        "wall_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
    }
    fa._atomic_save({
        "complete": True,
        "fingerprint": artifact.fingerprint,
        "client_id": cid,
        "backbone_state": artifact.backbone_state,
        "mu": artifact.mu,
        "L": artifact.L,
        "counts": torch.as_tensor(artifact.counts),
        "train_seconds": artifact.train_seconds,
        "final_train_loss": artifact.final_train_loss,
        "epochs": artifact.epochs,
        "performance": performance,
    }, path)
    return artifact, performance, False


def _writer(store, key):
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(str(store.tb_dir(key)))


def _encode(backbone, data, cfg):
    splits = fa.encode_eval_splits(backbone, data, cfg)
    return fa.EncoderSet({split: [cache] for split, cache in splits.items()})


def _evaluate(cfg, data, uploads, evaluators, writer, bar):
    num_classes = data.num_classes
    task_splits = fa.split_tasks(num_classes, cfg.server.num_tasks)
    agg = fa.agg_from_artifacts(uploads, num_classes)
    prior = fa.class_prior(sum(upload.counts for upload in uploads), cfg.server)
    seed = cfg.client.seed
    head = fa.train_one_shot_head(cfg, agg, prior, num_classes, fa.derive_seed(seed, "oneshot-local"))
    one_shot = {
        name: fa._one_shot_scores(head, encoder, num_classes, cfg.server.batch_size)
        for name, encoder in evaluators.items()
    }

    def server_step(event, **fields):
        if event == "epoch":
            step = (fields["task"] - 1) * cfg.server.head_epochs + fields["epoch"]
            writer.add_scalar("server/continual/train_loss", fields["loss"], step)
            bar.update()

    continual = fa.run_continual(
        cfg, agg, prior, num_classes, task_splits, evaluators,
        fa.derive_seed(seed, "continual-local"), writer=writer, tag="/local", progress=server_step,
    )
    readings = {}
    for reading in READINGS[:2]:
        clients = [
            fa._reading_record(one_shot[f"{reading}_{cid}"], continual[f"{reading}_{cid}"])
            for cid in range(len(NETWORKS))
        ]
        readings[reading] = {**fa._mean_records(clients), "per_client": clients}
    readings["B_ensemble"] = fa._reading_record(one_shot["B_ensemble"], continual["B_ensemble"])
    return readings, task_splits, continual["_footnote2_seconds"]


def _run_seed(store, job, cfg, debug, log, progress):
    started = time.perf_counter()
    data = fa.load_data(cfg.client, cfg.runtime)
    train, val = fa.partition_clients(cfg.client, data.train.y.cpu().numpy(), len(data.val))
    uploads, performance = [], []
    evaluators = {}
    elapsed_before_resume = 0.0
    for cid, network in enumerate(NETWORKS):
        backbone = _initial_backbone(cfg, cid, pretrained=cfg.client.pretrained).to(cfg.runtime.device)
        if cfg.runtime.fast_gpu:
            backbone.to(memory_format=torch.channels_last)
        # The caches are evaluation inputs and never participate in fitting the head.
        evaluators[f"A_local_{cid}"] = _encode(backbone, data, cfg)
        artifact, stats, resumed = _client_checkpoint(
            store, job, cfg, data, cid, (train[cid], val[cid]), backbone, log=log, progress=progress,
        )
        # Include training completed in earlier sessions in the seed duration.
        if resumed:
            elapsed_before_resume += stats["wall_seconds"]
        uploads.append(Upload(artifact.mu, artifact.L, artifact.counts))
        performance.append(stats)
        log(f"{job.key} client {cid} {network}: {format_performance(stats)}")
        if resumed:
            backbone.load_state_dict(artifact.backbone_state)
        evaluators[f"B_local_{cid}"] = _encode(backbone, data, cfg)
        del backbone, artifact
    evaluators["B_ensemble"] = fa.EncoderSet({
        split: [evaluators[f"B_local_{cid}"].caches[split][0] for cid in range(len(NETWORKS))]
        for split in ("test", "val")
    })
    server_started = time.perf_counter()
    with _writer(store, f"{job.key}/server") as writer, tqdm(
        total=cfg.server.head_epochs * cfg.server.num_tasks, desc=f"{job.key} server",
        disable=not progress, leave=True,
    ) as bar:
        readings, task_splits, footnote = _evaluate(cfg, data, uploads, evaluators, writer, bar)
    timings = {
        "seed_total_s": time.perf_counter() - started + elapsed_before_resume,
        "server_total_s": time.perf_counter() - server_started,
        "footnote2_s": footnote,
    }
    return {
        "schema": fa.RESULT_SCHEMA,
        "stage": store.stage,
        "job": job.key,
        "seed": job.client.seed,
        "dataset": job.client.dataset,
        "partition": job.client.partition,
        "client_variant": job.client.variant,
        "server_name": job.name,
        "debug": debug,
        "num_tasks": job.num_tasks,
        "num_classes": data.num_classes,
        "task_splits": task_splits,
        "data_id": data.data_id,
        "config": _expected_config(cfg),
        "code": {**fa.code_version(), "stage3_code_fingerprint": stage3_code_fingerprint()},
        "environment": fa.environment_info(),
        "client_label_counts": [upload.counts.tolist() for upload in uploads],
        "client_performance": performance,
        "readings": readings,
        "timings": timings,
    }


def format_performance(stats):
    allocated = stats["cuda_peak_allocated_bytes"]
    reserved = stats["cuda_peak_reserved_bytes"]
    memory = "CPU, CUDA peaks unavailable" if allocated is None else (
        f"CUDA peak allocated {allocated / 2**30:.2f} GiB, reserved {reserved / 2**30:.2f} GiB"
    )
    return f"{stats['wall_seconds']:.2f} s, {memory}"


def run_stage(plan, root, runtime, *, debug, log, progress):
    device = torch.device(runtime.device)
    if debug:
        runtime = replace(runtime, device="cpu", fast_gpu=False, use_amp=False, compile_backbone=False)
    elif device.type != "cuda":
        raise RuntimeError("Stage 3 requires CUDA. Use DEBUG for the CPU check.")
    else:
        runtime = replace(runtime, fast_gpu=True, use_amp=True, compile_backbone=True)
    store = st.Store(root, plan.name)
    started = time.perf_counter()
    results, ran, skipped = {}, [], []
    with fa._cuda_fast_mode(fa.FaithfulConfig(runtime=runtime)):
        for job in plan.servers:
            row = _read_result(store, job, debug)
            if row is None:
                cfg = job_config(job, runtime, debug)
                row = _run_seed(store, job, cfg, debug, log, progress)
                path = store.result_path(job)
                path.parent.mkdir(parents=True, exist_ok=True)
                fa._atomic_write_json(row, path)
                ran.append(job.key)
                log(f"{job.key}: total seed time {row['timings']['seed_total_s']:.2f} s")
            else:
                skipped.append(job.key)
                log(f"{job.key}: completed seed skipped")
            results[job.key] = row
    return st.StageRun(results, ran, skipped, time.perf_counter() - started)


def _metric_values(rows, reading, metric):
    return [st._metric(row["readings"][reading], metric) for row in rows]


def _comparison(rows, reading, metric, paper):
    return fa.compare_to_paper(_metric_values(rows, reading, metric), paper)


def _reference_row(root, row):
    dataset = row["dataset"]
    store = st.Store(root, REFERENCES[dataset])
    job = st.ServerJob(st.ClientJob(dataset, "iid", row["seed"]))
    cfg = st.job_config(job.client, job, fa.RuntimeConfig(), debug=row["debug"])
    try:
        old = st.check_result(store.result_path(job), cfg)
    except st.StageMismatchError:
        return None
    if old is None or "B_local" not in old.get("readings", {}):
        return None
    # The homogeneous result fingerprints include the data ID and partition settings.
    # Recompute with the Stage 3 data ID to check both runs used the same input split.
    old_cfg = fa.config_from_dict(old["config"])
    if old.get("client_fingerprint") != fa.config_fingerprint(old_cfg, row["data_id"]):
        return None
    if old.get("task_splits") != row["task_splits"]:
        return None
    return old


def _paired_report(root, rows):
    pairs = [(row, old) for row in rows if (old := _reference_row(root, row)) is not None]
    lines = ["**Paired Stage 3 B_local minus homogeneous IID B_local (percentage points)**", ""]
    if not pairs:
        return lines + ["No matching homogeneous IID seeds and splits in this root.", ""]
    lines.extend([
        "Paired seeds " + ", ".join(str(row["seed"]) for row, _ in pairs) + ".", "",
        "| Metric | Mean difference | 95% paired t interval |",
        "|---|---:|---:|",
    ])
    for metric, label in list(METRICS.items())[:3]:
        differences = np.asarray([
            st._metric(row["readings"]["B_local"], metric) - st._metric(old["readings"]["B_local"], metric)
            for row, old in pairs
        ])
        mean = float(differences.mean())
        interval = "Needs at least two pairs"
        if len(pairs) > 1:
            half = fa.t_ppf(0.975, len(pairs) - 1) * differences.std(ddof=1) / math.sqrt(len(pairs))
            interval = f"{mean - half:+.2f} to {mean + half:+.2f}"
        lines.append(f"| {label} | {mean:+.2f} | {interval} |")
    return [*lines, ""]


def _metric_table(rows, dataset, *, labels):
    lines = [
        "| Reading | Metric | Mean | SD | Paper | 95% prediction interval | Label |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    overall, avgacc = TARGETS[dataset]
    for reading in READINGS:
        for metric, label in METRICS.items():
            values = _metric_values(rows, reading, metric)
            sd = f"{np.std(values, ddof=1):.2f}" if len(values) > 1 else "—"
            paper = overall if metric == "overall" else avgacc if metric.startswith("acc") else None
            target, interval, verdict = "—", "—", "—"
            if paper is not None:
                target = f"{paper:.2f}"
                if labels and reading != "B_ensemble":
                    comparison = fa.compare_to_paper(values, paper)
                    interval = f"{comparison.lower:.2f} to {comparison.upper:.2f}"
                    verdict = comparison.label
            lines.append(f"| {reading} | {label} | {np.mean(values):.2f} | {sd} | {target} | {interval} | {verdict} |")
    lines += [
        "",
        "| Reading | Client | Network | Overall | Masked AvgAcc | Unmasked AvgAcc | Masked Forgetting | Unmasked Forgetting |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for reading in READINGS[:2]:
        for cid, network in enumerate(NETWORKS):
            clients = [row["readings"][reading]["per_client"][cid] for row in rows]
            cells = " | ".join(f"{np.mean([st._metric(client, metric) for client in clients]):.2f}" for metric in METRICS)
            lines.append(f"| {reading} | {cid} | {network} | {cells} |")
    return [*lines, ""]


def report_markdown(stage, root, debug):
    store = st.Store(root, stage)
    lines = [
        f"## Report for {stage}", "", SETTINGS, "",
        ("B_local is the verdict reading. A_local is the initial-encoder diagnostic. "
         "B_ensemble is reference only and explicitly breaks VI-only upload."), "",
    ]
    if debug:
        lines.extend(["CPU debug on synthetic data. Excluded from confirmatory results.", ""])
    if stage == "stage3_smoke":
        lines.extend(["BloodMNIST IID seed 42 is development only and excluded from confirmatory tables.", ""])
        job = stage_plan(stage).servers[0]
        row = _read_result(store, job, debug, strict=False)
        if row is None:
            return "\n".join([*lines, "No completed smoke result."])
        lines.extend(f"- {stats['network']}: {format_performance(stats)}" for stats in row["client_performance"])
        lines.extend([f"- Total seed time: {row['timings']['seed_total_s']:.2f} s", ""])
        return "\n".join([*lines, *_metric_table([row], job.client.dataset, labels=False)])
    for job in stage_plan(stage).servers[::len(st.CONFIRM_SEEDS)]:
        dataset = job.client.dataset
        base = _rows(store, job, st.CONFIRM_SEEDS, debug)
        extra = _rows(store, job, st.EXTRA_SEEDS, debug)
        complete = len(base) == len(st.CONFIRM_SEEDS)
        lines.extend([f"### {dataset} IID", "", f"**Five-seed results (47–51), {len(base)}/5 complete**", ""])
        if base:
            lines.extend(_metric_table(base, dataset, labels=complete and not debug))
            lines.extend(_paired_report(root, base))
        if extra:
            lines.extend([f"**Ten-seed results (47–56), {len(base) + len(extra)}/10 complete**", ""])
            if complete and len(extra) == len(st.EXTRA_SEEDS):
                combined = base + extra
                lines.extend(_metric_table(combined, dataset, labels=not debug))
                lines.extend(_paired_report(root, combined))
                if not debug:
                    lines.extend(["**Final Overall labels (Version 7)**", "",
                                  "| Reading | Final label | Seeds used |", "|---|---|---|"])
                    for reading in READINGS[:2]:
                        first = _comparison(base, reading, "overall", TARGETS[dataset][0]).label
                        label, seeds = first, "47–51"
                        if first == fa.INCONCLUSIVE:
                            label = _comparison(combined, reading, "overall", TARGETS[dataset][0]).label
                            seeds = "47–56"
                        lines.append(f"| {reading} | {label} | {seeds} |")
                    lines.append("")
    return "\n".join(lines)
