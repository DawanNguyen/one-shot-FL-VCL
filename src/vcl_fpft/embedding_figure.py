"""Extract a shared PCA view of the Stage 1 shared-proxy BloodMNIST artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tqdm import tqdm

if __package__ == "vcl_fpft" and (Path(__file__).parent / "faithful.py").is_file():
    from . import faithful, faithful_baselines, faithful_stage3, faithful_stages
else:  # The public checkout keeps the faithful modules at its root.
    import faithful
    import faithful_baselines
    import faithful_stage3
    import faithful_stages

vcl = faithful.vcl
RUN_NAME = "bloodmnist_a0.3_shared_seed47"
CONFIG_FINGERPRINT = "517c7a06502e76ede222cb285f683c2d1bc50cf755c0ca29c4b6dba3d31bcf80"
DATA_ID = "cd8d12ac37bf4342"
SAMPLING_SEED = 20261214
SUBSAMPLE_SEED = 20261214
PCA_PER_CLASS = 2000
CLIENT_CAP = 80
SERVER_CAP = 150
FILE_LIMIT = 2_500_000


@dataclass(frozen=True)
class PCA:
    mean: np.ndarray
    W: np.ndarray
    variance: np.ndarray
    ratio: np.ndarray

    def project(self, rows: np.ndarray) -> np.ndarray:
        return (rows - self.mean) @ self.W.T

    def project_gaussians(self, mu: np.ndarray, L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        factors = self.W @ L
        return self.project(mu), factors @ factors.swapaxes(-1, -2)


def fit_pca(rows: np.ndarray) -> PCA:
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or min(rows.shape) < 2 or not np.isfinite(rows).all():
        raise ValueError("PCA requires at least two finite feature rows and two dimensions")
    mean = rows.mean(axis=0)
    _, singular, W = np.linalg.svd(rows - mean, full_matrices=False)
    W = W[:2].copy()
    peak = W[np.arange(2), np.abs(W).argmax(axis=1)]
    W[peak < 0] *= -1
    variances = singular**2 / (len(rows) - 1)
    if variances.sum() == 0:
        raise ValueError("PCA fit set has zero total variance")
    return PCA(mean, W, variances[:2], variances[:2] / variances.sum())


def _read_manifest(path: Path, data_root: Path) -> tuple[dict, faithful.FaithfulConfig]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["format"] != faithful.ARTIFACT_FORMAT:
            raise ValueError(f"unexpected artifact format {manifest['format']!r}")
        # The Stage 1 manifest stores just ClientConfig. Its runtime numerics
        # must be restored for the fingerprint even on a CPU extraction host.
        client = manifest["config"]
        runtime = {"data_root": str(data_root)}
        if client["dataset"] == "bloodmnist":
            runtime.update(device="cuda", fast_gpu=True, compile_backbone=True)
        elif client["dataset"] != "synthetic":
            raise ValueError(f"unsupported dataset {client['dataset']!r}")
        cfg = faithful.config_from_dict({
            "client": client, "server": {"num_tasks": 4, "readings": ["B_local"]},
            "runtime": runtime,
        })
        for key in ("config_fingerprint", "data_id"):
            if not isinstance(manifest[key], str) or not manifest[key]:
                raise ValueError(f"invalid {key}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{path}: missing or invalid manifest: {exc}") from exc
    return manifest, cfg


def _load_data(cfg: faithful.FaithfulConfig) -> tuple[faithful.DataBundle, list[str] | None]:
    if cfg.client.dataset == "synthetic":
        return faithful.load_data(cfg.client, cfg.runtime), None
    path = Path(cfg.runtime.data_root) / "bloodmnist.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: required dataset file is missing")
    try:
        from medmnist import INFO

        found = faithful_stages._md5(path)
        expected = INFO["bloodmnist"]["MD5"]
        if found != expected:
            raise ValueError(f"MD5 mismatch: found {found}, expected {expected}")
        labels = INFO["bloodmnist"]["label"]
        data = faithful.load_data(cfg.client, cfg.runtime)
        names = [labels[str(c)] for c in range(data.num_classes)]
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, EOFError) as exc:
        raise ValueError(f"{path}: could not load BloodMNIST: {exc}") from exc
    return data, names


def _checkpoint(path: Path, fingerprint: str, required: tuple[str, ...]) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{path}: required checkpoint is missing")
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"{path}: could not read checkpoint: {exc}") from exc
    if not isinstance(data, dict) or data.get("complete") is not True:
        raise ValueError(f"{path}: checkpoint must have complete=True")
    missing = set(required) - data.keys()
    if missing:
        raise ValueError(f"{path}: missing checkpoint fields {sorted(missing)}")
    if data.get("fingerprint") != fingerprint:
        raise ValueError(f"{path}: fingerprint mismatch: {data.get('fingerprint')!r} != {fingerprint}")
    if not isinstance(data["backbone_state"], dict) or not data["backbone_state"]:
        raise ValueError(f"{path}: missing or invalid backbone_state")
    return data


def _artifacts(client_dir: Path, cfg: faithful.FaithfulConfig, data: faithful.DataBundle,
               fingerprint: str) -> tuple[list[faithful.ClientArtifact], list[np.ndarray], dict[str, int]]:
    initial = client_dir / "initial.pt"
    _checkpoint(initial, fingerprint, ("backbone_state",))
    files = {initial.name: initial.stat().st_size}
    labels = data.train.y.cpu().numpy()
    partitions, _ = faithful.partition_clients(cfg.client, labels, len(data.val.y))
    if not np.array_equal(np.sort(np.concatenate(partitions)), np.arange(len(labels))):
        raise ValueError(f"{client_dir}: client partitions do not cover each training row exactly once")
    artifacts = []
    for cid, indices in enumerate(partitions):
        path = faithful.artifact_path(client_dir, cid)
        raw = _checkpoint(path, faithful.client_fingerprint(fingerprint, cid), faithful._ARTIFACT_KEYS)
        try:
            artifact = faithful._artifact_from_dict(raw)
            if raw["client_id"] != cid:
                raise ValueError(f"client_id mismatch: {raw['client_id']!r} != {cid}")
            if not faithful._check_shapes(artifact, data.num_classes, cfg.client.embed_dim):
                raise ValueError("unexpected mu, L or counts shape")
            expected = np.bincount(labels[indices], minlength=data.num_classes)
            if not np.array_equal(raw["counts"].numpy(), expected):
                raise ValueError(f"class counts mismatch: {raw['counts'].tolist()} != {expected.tolist()}")
            if not all(
                t.is_floating_point() and torch.isfinite(t).all() for t in (artifact.mu, artifact.L)
            ):
                raise ValueError("mu and L must contain finite floating-point values")
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"{path}: invalid client checkpoint: {exc}") from exc
        artifacts.append(artifact)
        files[path.name] = path.stat().st_size
    return artifacts, partitions, files


@torch.inference_mode()
def _real_embeddings(client_dir, data, cfg, artifacts, partitions):
    features, labels, clients = [], [], []
    with faithful._cuda_fast_mode(cfg), tqdm(
        total=len(artifacts), desc="Client embeddings", unit="client", file=sys.stderr, disable=False,
    ) as progress:
        for artifact, indices in zip(artifacts, partitions, strict=True):
            cid = artifact.client_id
            path = faithful.artifact_path(client_dir, cid)
            print(f"Embedding {path.name}: {len(indices)} training rows on {cfg.runtime.device}",
                  file=sys.stderr, flush=True)
            # The full checkpoint replaces every parameter, including ImageNet weights.
            backbone = faithful.new_backbone(cfg.client, cfg.runtime)
            try:
                backbone.load_state_dict(artifact.backbone_state)
            except (RuntimeError, TypeError) as exc:
                raise ValueError(f"{path}: invalid backbone_state: {exc}") from exc
            if len(indices):
                # embed_split delegates to collect_embeddings with normalize=True.
                rows, y = faithful.embed_split(backbone.eval(), data.train, cfg, indices)
                features.append(rows.cpu().numpy())
                labels.append(y.cpu().numpy())
                clients.append(np.full(len(y), cid, dtype=np.int32))
            del backbone
            progress.update()
    return np.concatenate(features), np.concatenate(labels), np.concatenate(clients)


def _sample_by_class(agg, prior, classes, per_class, cfg):
    # A singleton subset enforces the requested quota while the faithful loader
    # still weights the client mixture by class counts and L2-normalizes samples.
    features, labels = [], []
    for cls in classes:
        batches = vcl.make_synth_loader_weighted_subset(
            agg, [cls], prior[[cls]], per_class, cfg.server.batch_size, device=cfg.runtime.device,
        )
        x, y = zip(*batches, strict=True)
        features.append(torch.cat(x).cpu().numpy())
        labels.append(torch.cat(y).cpu().numpy())
    return np.concatenate(features), np.concatenate(labels)


def _synthetic_embeddings(agg, counts, tasks, cfg):
    all_classes = list(range(len(counts)))
    prior = faithful.class_prior(counts, cfg.server)
    with faithful.rng_scope(SAMPLING_SEED):
        pool, _ = _sample_by_class(agg, prior, all_classes, PCA_PER_CLASS, cfg)
        task_1 = _sample_by_class(agg, prior, tasks[0], cfg.server.per_class_synth, cfg)
        draws = [(1, *task_1)]
        if len(tasks) > 1:
            current = _sample_by_class(agg, prior, tasks[-1], cfg.server.per_class_synth, cfg)
            replay = _sample_by_class(
                agg, prior, [c for task in tasks[:-1] for c in task], cfg.server.replay_per_old_class, cfg,
            )
            draws.extend([(len(tasks), *current), (len(tasks), *replay)])
    return pool, draws


def _sample_indices(mask: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    indices = np.flatnonzero(mask)
    return np.sort(rng.choice(indices, cap, replace=False)) if len(indices) > cap else indices


def _figure_arrays(pca, artifacts, real, draws, class_task):
    rows, labels, clients = real
    mu = np.stack([a.mu.numpy() for a in artifacts])
    L = np.stack([a.L.numpy() for a in artifacts])
    counts = np.stack([a.counts for a in artifacts])
    pi = counts / counts.sum(axis=0)
    proj_mu, proj_cov = pca.project_gaussians(mu, L)

    rng = np.random.default_rng(SUBSAMPLE_SEED)
    indices = np.concatenate([
        _sample_indices((clients == cid) & (labels == cls), CLIENT_CAP, rng)
        for cid, cls in np.ndindex(counts.shape)
    ])
    synth_xy, synth_classes, synth_tasks = [], [], []
    for task, x, y in draws:
        for cls in np.unique(y):
            selected = _sample_indices(y == cls, SERVER_CAP, rng)
            synth_xy.append(pca.project(x[selected]))
            synth_classes.append(y[selected])
            synth_tasks.append(np.full(len(selected), task, dtype=np.int32))
    arrays = {
        "W": pca.W, "pca_mean": pca.mean, "explained_variance": pca.variance,
        "explained_variance_ratio": pca.ratio, "mu": mu, "counts": counts, "pi": pi,
        "proj_mu": proj_mu, "proj_cov": proj_cov, "client_emb_xy": pca.project(rows[indices]),
        "client_emb_client": clients[indices], "client_emb_class": labels[indices],
        "client_emb_task": class_task[labels[indices]], "server_synth_xy": np.concatenate(synth_xy),
        "server_synth_class": np.concatenate(synth_classes), "server_synth_task": np.concatenate(synth_tasks),
    }
    return {name: arr.astype(np.int32 if arr.dtype.kind in "iu" else np.float32)
            for name, arr in arrays.items()}


def _csv(folder, name, header, rows):
    with (folder / name).open("w", encoding="utf-8", newline="") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(header.split(","))
        out.writerows(rows)


def _write_tables(folder, pca, arrays, class_names, class_task, real_count, synth_count):
    _csv(folder, "pca_projection.csv", "dim,mean,pc1,pc2",
         zip(range(len(pca.mean)), pca.mean, *pca.W, strict=True))
    _csv(folder, "pca_summary.csv",
         "component,explained_variance,explained_variance_ratio,percent_variance_explained,"
         "fit_real_count,fit_synth_count,fit_total_count",
         [(i + 1, ev, ratio, 100 * ratio, real_count, synth_count, real_count + synth_count)
          for i, (ev, ratio) in enumerate(zip(pca.variance, pca.ratio, strict=True))])
    a = arrays
    counts, pi = a["counts"], a["pi"]
    mu, cov = a["proj_mu"], a["proj_cov"]
    occupied = list(zip(*np.nonzero(counts), strict=True))
    _csv(folder, "client_gaussians.csv",
         "client,class,class_name,task,n,mu_x,mu_y,cov_xx,cov_xy,cov_yy",
         [(i, c, class_names[c], class_task[c], counts[i, c], *mu[i, c],
           cov[i, c, 0, 0], cov[i, c, 0, 1], cov[i, c, 1, 1]) for i, c in occupied])
    _csv(folder, "client_embeddings.csv", "client,class,task,x,y",
         zip(a["client_emb_client"], a["client_emb_class"], a["client_emb_task"],
             *a["client_emb_xy"].T, strict=True))
    _csv(folder, "server_synthetic.csv", "class,task,x,y",
         zip(a["server_synth_class"], a["server_synth_task"], *a["server_synth_xy"].T, strict=True))
    _csv(folder, "server_mixture_means.csv", "client,class,task,mu_x,mu_y,n,pi",
         [(i, c, class_task[c], *mu[i, c], counts[i, c], pi[i, c]) for i, c in occupied])
    _csv(folder, "client_class_counts.csv", "client,class,class_name,task,n,pi",
         [(i, c, class_names[c], class_task[c], counts[i, c], pi[i, c])
          for i, c in np.ndindex(counts.shape)])
    _csv(folder, "bloodmnist_classes.csv", "class,class_name,task",
         zip(range(len(class_names)), class_names, class_task, strict=True))


def _faithful_source_commit():
    source = Path(faithful.__file__).resolve()
    try:
        commit = subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", source.name],
            cwd=source.parent, text=True, stderr=subprocess.DEVNULL, timeout=20,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    return commit or "unavailable"


def _report(cfg, client_dir, manifest, data, artifacts, files, pca, pool, draws, started):
    occupied = [(a, c) for a in artifacts for c in np.flatnonzero(a.counts)]
    norms = [a.mu[c].double().norm().item() for a, c in occupied]
    traces = [a.L[c].double().square().sum().item() for a, c in occupied]

    def stats(values):
        return ", ".join(f"{v:.8g}" for v in (min(values), np.mean(values), max(values)))

    real_count, synth_count = len(data.train.y), len(pool)
    git_sha = _faithful_source_commit()
    cosine = faithful.mean_pairwise_cosine(artifacts)
    anomalies = []
    if cosine is None:
        anomalies.append("No pair of clients shares an occupied class, so mean cosine is undefined.")
    if git_sha == "unavailable":
        anomalies.append("The faithful.py source commit could not be resolved.")
    draw_lines = [
        f"- Task {task}: " + ", ".join(f"class {c} = {n}" for c, n in
                                      zip(*np.unique(y, return_counts=True), strict=True))
        for task, _, y in draws
    ]
    return "\n".join([
        "# Embedding figure extraction", "",
        "- Stage: stage1_shared", f"- Run: {client_dir.name}", "- Reading: B_local",
        f"- Client directory: {client_dir}",
        f"- faithful.py commit SHA: {git_sha}",
        f"- Manifest creation checkout SHA: {manifest.get('code', {}).get('git_sha')}",
        f"- Extraction checkout SHA: {faithful.git_info(Path(__file__))['git_sha']}",
        f"- client_code_fingerprint: {faithful.client_code_fingerprint()}",
        f"- server_code_fingerprint: {faithful.server_code_fingerprint()}",
        f"- baseline_code_fingerprint: {faithful_baselines.baseline_code_fingerprint()}",
        f"- stage3_code_fingerprint: {faithful_stage3.stage3_code_fingerprint()}",
        f"- Verified config_fingerprint: {manifest['config_fingerprint']}",
        f"- Verified data_id: {data.data_id}",
        f"- Extraction script: {Path(__file__).resolve()}",
        f"- Extraction device: {cfg.runtime.device}",
        f"- SAMPLING_SEED: {SAMPLING_SEED}", f"- SUBSAMPLE_SEED: {SUBSAMPLE_SEED}",
        "", "## Checkpoints", "",
        *[f"- {name}: {size} bytes" for name, size in files.items()],
        "", "## PCA and mixture", "",
        (f"- Fit set: {real_count} real training rows + {synth_count} independent balanced synthetic "
        f"rows ({PCA_PER_CLASS}/class) = {real_count + synth_count} x {cfg.client.embed_dim}."),
        f"- PC1: {100 * pca.ratio[0]:.8f}%, PC2: {100 * pca.ratio[1]:.8f}%.",
        f"- mean_pairwise_mu_cosine: {cosine}",
        f"- Occupied mu L2-norm min/mean/max: {stats(norms)}.",
        f"- Occupied trace(Sigma) min/mean/max: {stats(traces)}.",
        ("- Real and synthetic points are post-L2-normalization. Gaussian centers and covariances "
        "are projected from the checkpoint's pre-L2 parameters."),
        ("- Display sampling uses the faithful class prior restricted to each class for exact quotas, "
        "with count-weighted client mixtures within each class."),
        "- Task sampling counts before plot subsampling:",
        *draw_lines, "",
        f"- Anomalies observed: {' '.join(anomalies) or 'None.'}",
        f"- Wall-clock runtime: {time.perf_counter() - started:.3f} seconds.", "",
    ])


def extract(client_dir: Path, data_root: Path, output_dir: Path) -> dict[str, int]:
    """Verify saved inputs, run inference, and write only the compact figure data."""
    started = time.perf_counter()
    manifest_path = client_dir / "manifest.json"
    manifest, provenance = _read_manifest(manifest_path, data_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = replace(
        provenance,
        client=replace(provenance.client, pretrained=False),
        runtime=replace(provenance.runtime, device=device, fast_gpu=device == "cuda", compile_backbone=False),
    )
    data, names = _load_data(cfg)
    if data.data_id != manifest["data_id"]:
        raise ValueError(f"{manifest_path}: data_id mismatch for {data_root}: "
                         f"{manifest['data_id']} != {data.data_id}")
    fingerprint = faithful.config_fingerprint(provenance, data.data_id)
    if fingerprint != manifest["config_fingerprint"]:
        raise ValueError(f"{manifest_path}: config_fingerprint mismatch: "
                         f"{manifest['config_fingerprint']} != {fingerprint}")
    if names is not None and (data.data_id, fingerprint, len(data.train.y), data.num_classes) != (
        DATA_ID, CONFIG_FINGERPRINT, 11959, 8
    ):
        raise ValueError(f"{manifest_path}: expected {RUN_NAME} (data_id={DATA_ID}, "
                         f"config_fingerprint={CONFIG_FINGERPRINT}, 11959 rows, 8 classes)")
    artifacts, partitions, files = _artifacts(client_dir, cfg, data, fingerprint)
    counts = np.stack([a.counts for a in artifacts]).sum(axis=0)
    if (counts == 0).any():
        raise ValueError(f"{client_dir}: no client samples for classes {np.flatnonzero(counts == 0).tolist()}")
    agg = faithful.agg_from_artifacts(artifacts, data.num_classes)
    tasks = faithful.split_tasks(data.num_classes, cfg.server.num_tasks)
    class_task = np.empty(data.num_classes, dtype=np.int32)
    for task, classes in enumerate(tasks, start=1):
        class_task[classes] = task
    if names is None:
        names = [f"class_{c}" for c in range(data.num_classes)]

    real = _real_embeddings(client_dir, data, cfg, artifacts, partitions)
    pool, draws = _synthetic_embeddings(agg, counts, tasks, cfg)
    print(f"Fitting shared PCA on {len(real[0]) + len(pool)} rows", file=sys.stderr, flush=True)
    pca = fit_pca(np.concatenate((real[0], pool)))
    arrays = _figure_arrays(pca, artifacts, real, draws, class_task)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".embedding-figure-", dir=output_dir.parent) as temp:
        folder = Path(temp)
        _write_tables(folder, pca, arrays, names, class_task, len(real[0]), len(pool))
        np.savez_compressed(folder / "embedding_figure_data.npz", **arrays)
        (folder / "report.md").write_text(
            _report(cfg, client_dir, manifest, data, artifacts, files, pca, pool, draws, started),
            encoding="utf-8",
        )
        sizes = {path.name: path.stat().st_size for path in sorted(folder.iterdir())}
        for name, size in sizes.items():
            if size >= FILE_LIMIT:
                raise ValueError(f"{output_dir / name}: {size} bytes exceeds the strict {FILE_LIMIT}-byte cap")
        output_dir.mkdir(exist_ok=True)
        for name in sizes:
            (folder / name).replace(output_dir / name)
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        files = extract(args.client_dir, args.data_root, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    for name, size in files.items():
        print(f"{name}: {size} bytes", flush=True)


if __name__ == "__main__":
    main()
