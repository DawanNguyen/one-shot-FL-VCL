"""Stage definitions, resumable execution and report for the faithful VCL-FPFT notebook.

The notebook only chooses a STAGE and calls this module. A stage is a list of client jobs
(train 5 clients once) and server jobs (read saved clients under one server setting).
Server-only alternatives therefore never train a client.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

try:
    from . import VCL_FPFT as vcl
    from . import faithful as fa
except ImportError:  # pragma: no cover - flat public checkout
    import faithful as fa
    import VCL_FPFT as vcl

PUBLIC_URL = "https://github.com/DawanNguyen/one-shot-FL-VCL.git"
PUBLIC_BRANCH = "feat/faithful-repro"
DRIVE_FOLDER = "research-codebase/vcl_fpft_faithful"

DEV_SEEDS = (42, 43)
CONFIRM_SEEDS = (47, 48, 49, 50, 51)
EXTRA_SEEDS = (52, 53, 54, 55, 56)
DECISION_READINGS = ("A", "B_local", "C")
SMOKE_REFERENCE = (87.57, 3.0)  # Step 1a mean Overall and its 95% prediction half-width
IMAGES_PER_SECOND = 1167.0  # L4 speed test, compiled method training step
SERVER_SECONDS_ESTIMATE = (
    90.0  # BloodMNIST IID, seed 50; other datasets are extrapolations
)

PARTITIONS = {
    "a0.3": ("dirichlet", 0.3),
    "a0.6": ("dirichlet", 0.6),
    "iid": ("iid_uniform", 0.3),
}
# Training images and classes (MedMNIST v2 official split).
DATASETS = {
    "bloodmnist": (11959, 8),
    "dermamnist": (7007, 7),
    "organamnist": (34561, 11),
    "octmnist": (97477, 4),
    "pathmnist": (89996, 9),
    "tissuemnist": (165466, 8),
}

# Paper, Table 1 (p. 3): tasks, Overall, accuracy on tasks 0..3 after the last task, Avg. Acc.
TABLE1 = {
    ("tissuemnist", "a0.3"): (4, 56.25, (82.68, 81.28, 73.81, 73.33), 77.78),
    ("tissuemnist", "a0.6"): (4, 56.55, (81.36, 81.61, 75.01, 75.23), 78.30),
    ("tissuemnist", "iid"): (4, 59.92, (83.82, 84.14, 78.98, 78.55), 81.37),
    ("pathmnist", "a0.3"): (3, 90.47, (99.25, 99.69, 91.32), 96.75),
    ("pathmnist", "a0.6"): (3, 91.89, (99.17, 99.91, 90.98), 96.69),
    ("pathmnist", "iid"): (3, 91.81, (99.21, 100.00, 92.65), 97.29),
    ("dermamnist", "a0.3"): (4, 61.15, (71.60, 90.12, 80.18, 100.00), 85.48),
    ("dermamnist", "a0.6"): (4, 58.40, (69.82, 90.95, 76.98, 100.00), 84.44),
    ("dermamnist", "iid"): (4, 64.44, (71.01, 88.48, 82.03, 100.00), 85.38),
    ("bloodmnist", "a0.3"): (4, 85.44, (98.27, 95.28, 95.45, 99.65), 97.16),
    ("bloodmnist", "a0.6"): (4, 86.79, (97.81, 95.17, 95.45, 99.91), 97.09),
    ("bloodmnist", "iid"): (4, 90.59, (98.73, 96.18, 96.02, 99.91), 97.71),
    ("octmnist", "a0.3"): (2, 73.30, (86.20, 84.20), 85.20),
    ("octmnist", "a0.6"): (2, 76.10, (89.00, 82.40), 85.70),
    ("octmnist", "iid"): (2, 78.10, (91.00, 81.20), 86.10),
}
# Paper, Table 6 (p. 7), VCL-FPFT row, mean and SD over five seeds, four tasks.
TABLE6 = {
    "bloodmnist": {"acc": (90.92, 0.19), "forgetting": (0.05, 0.11)},
    "pathmnist": {"acc": (91.55, 0.61), "forgetting": (0.01, 0.01)},
    "organamnist": {"acc": (92.24, 0.56), "forgetting": (-0.01, 0.05)},
    "tissuemnist": {"acc": (60.21, 0.27), "forgetting": (0.09, 0.13)},
}

EXTRA_SEED_STAGES = (
    "stage1_main",
    "stage1_shared",
    "stage2a",
    "stage2b_iid",
    "stage2b_a03",
    "stage2b_a06",
)
SENSITIVITY_CONFIRM = "stage1_sensitivity_confirm"
STAGES = ("smoke", "stage1_sensitivity", SENSITIVITY_CONFIRM, *EXTRA_SEED_STAGES)


BASELINE_STAGES = ("stage4a_dev", "stage4a_fedavg", "stage4a_cl")
FEDAVG_EXTRA_STAGE = "stage4a_fedavg"
MIXED_STAGES = ("stage3_smoke", "stage3_iid")
EXTRA_SEED_RUN_STAGES = (*EXTRA_SEED_STAGES, "stage3_iid", FEDAVG_EXTRA_STAGE)
SPEED_STAGE = "speedtest"
ALL_STAGES = STAGES + MIXED_STAGES + BASELINE_STAGES + (SPEED_STAGE,)


def _baselines():
    """The baseline module imports this one, so it is loaded on first use."""
    try:
        from . import faithful_baselines
    except ImportError:  # pragma: no cover - flat public checkout
        import faithful_baselines
    return faithful_baselines


def _speedtest():
    try:
        from . import faithful_speedtest
    except ImportError:  # pragma: no cover - flat public checkout
        import faithful_speedtest
    return faithful_speedtest


def _mixed():
    try:
        from . import faithful_stage3
    except ImportError:  # pragma: no cover - flat public checkout
        import faithful_stage3
    return faithful_stage3


class StageMismatchError(RuntimeError):
    """A stored result belongs to another configuration or code version."""


# =========================================================
# Jobs and stages
# =========================================================
@dataclass(frozen=True)
class ClientJob:
    dataset: str
    partition: str
    seed: int
    variant: str = "default"
    overrides: tuple[tuple[str, Any], ...] = ()

    @property
    def key(self) -> str:
        return f"{self.dataset}_{self.partition}_{self.variant}_seed{self.seed}"


@dataclass(frozen=True)
class ServerJob:
    client: ClientJob
    num_tasks: int = 4
    name: str = "default"
    overrides: tuple[tuple[str, Any], ...] = ()
    readings: tuple[str, ...] = fa.READINGS

    @property
    def key(self) -> str:
        return f"{self.client.key}_T{self.num_tasks}_{self.name}"


@dataclass(frozen=True)
class StagePlan:
    name: str
    clients: tuple[ClientJob, ...]
    servers: tuple[ServerJob, ...]
    notes: tuple[str, ...] = ()


SENSITIVITY_CLIENT = {
    "prior_std_1_64": (("prior_std", 1 / 64),),
    "prior_std_1": (("prior_std", 1.0),),
    "kl_weight_0.1": (("kl_weight", 0.1),),
    "init_sigma_0.01": (("init_sigma", 0.01),),
    "shuffle": (("sampling", "shuffle"),),
}
SENSITIVITY_SERVER = {
    "kd_old": (("kd_outputs", "old"),),
    "kd_teacher_student": (("kd_direction", "teacher_student"),),
    "fn2_one_replace": (("footnote2_steps", 1), ("footnote2_use", "replace")),
    "fn2_off": (("footnote2_steps", 0),),
    "beta_0": (("prior_beta", 0.0),),
}
STEP1A_SERVER = (
    ("kd_outputs", "old"),
    ("kd_direction", "teacher_student"),
    ("footnote2_steps", 0),
)


def _plan(name: str, items: list[tuple[ClientJob, list[ServerJob]]]) -> StagePlan:
    clients, servers = [], []
    for client, jobs in items:
        clients.append(client)
        servers.extend(jobs)
    return StagePlan(name, tuple(clients), tuple(servers))


def _simple(
    dataset: str, partition: str, seed: int, tasks: tuple[int, ...] = (4,), **kw
) -> tuple:
    client = ClientJob(dataset, partition, seed, **kw)
    return client, [ServerJob(client, t) for t in tasks]


def stage_plan(
    stage: str,
    root: str | Path | None = None,
    debug: bool = False,
    *,
    runtime: fa.RuntimeConfig | None = None,
):
    """The jobs of a stage. A baseline stage returns a BaselinePlan; stage4a_cl reads the strengths
    that stage4a_dev stored under `root` and refuses without them."""
    if stage in BASELINE_STAGES:
        return _baselines().baseline_plan(stage, root, debug=debug, runtime=runtime)
    if stage == SPEED_STAGE:
        return _speedtest().speed_plan()
    if stage in MIXED_STAGES:
        return _mixed().stage_plan(stage)
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}. Choose one of {ALL_STAGES}")
    if stage == "smoke":
        separate = ClientJob("bloodmnist", "a0.3", 42)
        shared = ClientJob(
            "bloodmnist", "a0.3", 42, "shared", (("proxy_start", "shared"),)
        )
        return _plan(
            stage,
            [
                (
                    separate,
                    [
                        ServerJob(separate),
                        ServerJob(
                            separate, 4, "step1a_regression", STEP1A_SERVER, ("C",)
                        ),
                    ],
                ),
                (shared, [ServerJob(shared)]),
            ],
        )
    if stage == "stage1_main":
        return _plan(
            stage,
            [_simple("bloodmnist", p, s) for p in PARTITIONS for s in CONFIRM_SEEDS],
        )
    if stage == "stage1_shared":
        shared = (("proxy_start", "shared"),)
        return _plan(
            stage,
            [
                _simple("bloodmnist", "a0.3", s, variant="shared", overrides=shared)
                for s in CONFIRM_SEEDS
            ],
        )
    if stage == "stage1_sensitivity":
        items = []
        for seed in DEV_SEEDS:
            default = ClientJob("bloodmnist", "a0.3", seed)
            jobs = [ServerJob(default)] + [
                ServerJob(default, 4, n, o) for n, o in SENSITIVITY_SERVER.items()
            ]
            items.append((default, jobs))
            for name, overrides in SENSITIVITY_CLIENT.items():
                items.append(
                    _simple(
                        "bloodmnist", "a0.3", seed, variant=name, overrides=overrides
                    )
                )
        return _plan(stage, items)
    if stage == SENSITIVITY_CONFIRM:
        if root is None:
            raise ValueError(f"{stage} needs a results root to read stage1_sensitivity")
        template = _reseed(stage_plan("stage1_sensitivity"), stage, CONFIRM_SEEDS)
        return _sensitivity_confirmation(template, root, debug)
    if stage == "stage2a":
        cells = [("dermamnist", p) for p in PARTITIONS] + [("organamnist", "iid")]
        return _plan(stage, [_simple(d, p, s) for d, p in cells for s in CONFIRM_SEEDS])
    partition = {"stage2b_iid": "iid", "stage2b_a03": "a0.3", "stage2b_a06": "a0.6"}[
        stage
    ]
    tasks = (
        {"octmnist": (2, 3), "pathmnist": (3, 4), "tissuemnist": (4,)}
        if partition == "iid"
        else {"octmnist": (2,), "pathmnist": (3,), "tissuemnist": (4,)}
    )
    return _plan(
        stage,
        [_simple(d, partition, s, tasks[d]) for d in tasks for s in CONFIRM_SEEDS],
    )


@dataclass(frozen=True)
class Selection:
    """Which jobs of a stage this session runs. Empty means all. Two sessions with disjoint
    selections can work on one stage folder."""

    datasets: tuple[str, ...] = ()
    partitions: tuple[str, ...] = ()
    seeds: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "datasets", tuple(self.datasets))
        object.__setattr__(self, "partitions", tuple(self.partitions))
        object.__setattr__(self, "seeds", tuple(self.seeds))

    @property
    def active(self) -> bool:
        return bool(self.datasets or self.partitions or self.seeds)


def plan_jobs(plan) -> tuple:
    """The jobs that carry a dataset, partition and seed: client jobs or baseline jobs."""
    return plan.jobs if plan.name in BASELINE_STAGES else plan.clients


def select_plan(plan, selection: Selection | None):
    """Keep the jobs that match the selection. An unknown value or a selection that matches
    nothing raises, and the message names the valid values."""
    if selection is None or not selection.active:
        return plan
    if plan.name == SPEED_STAGE:
        raise ValueError(
            "speedtest takes no ONLY_DATASETS, ONLY_PARTITIONS or ONLY_SEEDS"
        )
    jobs = plan_jobs(plan)
    for label, values, valid in (
        ("dataset", selection.datasets, sorted({j.dataset for j in jobs})),
        ("partition", selection.partitions, sorted({j.partition for j in jobs})),
        ("seed", selection.seeds, sorted({j.seed for j in jobs})),
    ):
        unknown = [v for v in values if v not in valid]
        if unknown:
            raise ValueError(
                f"Unknown {label} {unknown} for {plan.name}. Valid values: {valid}"
            )
    kept = tuple(
        j
        for j in jobs
        if (not selection.datasets or j.dataset in selection.datasets)
        and (not selection.partitions or j.partition in selection.partitions)
        and (not selection.seeds or j.seed in selection.seeds)
    )
    if not kept:
        raise ValueError(
            f"The selection matches no job of {plan.name}: datasets {list(selection.datasets)}, "
            f"partitions {list(selection.partitions)}, seeds {list(selection.seeds)}"
        )
    if plan.name in BASELINE_STAGES:
        return replace(plan, jobs=kept)
    keep = set(kept)
    return replace(
        plan, clients=kept, servers=tuple(j for j in plan.servers if j.client in keep)
    )


def _reseed(plan: StagePlan, name: str, seeds: tuple[int, ...]) -> StagePlan:
    servers = tuple(
        _with_seed(job, seed)
        for job in plan.servers
        if job.client.seed == plan.clients[0].seed
        for seed in seeds
    )
    return StagePlan(name, tuple(dict.fromkeys(job.client for job in servers)), servers)


def _with_servers(plan: StagePlan, servers: tuple[ServerJob, ...]) -> StagePlan:
    clients = {job.client for job in servers}
    return replace(
        plan, clients=tuple(c for c in plan.clients if c in clients), servers=servers
    )


def execution_plan(
    stage: str,
    root: str | Path,
    *,
    debug: bool = False,
    extra_seeds: bool = False,
    selection: Selection | None = None,
    runtime: fa.RuntimeConfig | None = None,
):
    """Decide from full stored grids first, then apply this session's job filters."""
    if extra_seeds and stage == FEDAVG_EXTRA_STAGE:
        return _baselines().fedavg_extra_plan(
            root, debug=debug, runtime=runtime, selection=selection
        )
    if extra_seeds and stage == "stage3_iid":
        return _mixed().extra_seed_plan(root, debug, selection)
    if extra_seeds or stage == SENSITIVITY_CONFIRM:
        if extra_seeds:
            if stage not in EXTRA_SEED_STAGES:
                raise ValueError(f"EXTRA_SEEDS applies to {EXTRA_SEED_RUN_STAGES}")
            template = _reseed(stage_plan(stage), stage, EXTRA_SEEDS)
            plan = _extra_seed_plan(template, root, debug)
        else:
            template = _reseed(stage_plan("stage1_sensitivity"), stage, CONFIRM_SEEDS)
            plan = _sensitivity_confirmation(template, root, debug)
        selected = set(select_plan(template, selection).clients)
        return _with_servers(
            plan, tuple(s for s in plan.servers if s.client in selected)
        )
    plan = select_plan(stage_plan(stage, root, debug, runtime=runtime), selection)
    return limit_for_debug(plan) if debug else plan


def clean_stage(
    root: str | Path,
    stage: str,
    selection: Selection | None = None,
    *,
    extra_seeds: bool = False,
) -> None:
    """Delete one stage folder. Refused with a selection: it would delete another session's work."""
    if selection is not None and selection.active:
        raise ValueError(
            "CLEAN_STAGE cannot be combined with ONLY_DATASETS, ONLY_PARTITIONS or ONLY_SEEDS: "
            "it deletes the whole stage folder, including the work of other sessions."
        )
    if extra_seeds:
        raise ValueError(
            "CLEAN_STAGE with EXTRA_SEEDS would delete the five-seed results needed for eligibility."
        )
    Store(root, stage).clean()


def plan_datasets(plan) -> list[str]:
    if plan.name == SPEED_STAGE:
        return list(plan.datasets)
    return sorted({j.dataset for j in plan_jobs(plan)})


def limit_for_debug(plan):
    """Debug runs use the first seed of every cell, so every kind of job still runs once."""
    if plan.name == SPEED_STAGE:
        return plan
    if plan.name in BASELINE_STAGES:
        return _baselines().limit_for_debug(plan)
    first = {}
    for job in plan.clients:
        first.setdefault((job.dataset, job.partition, job.variant), job.seed)
    keep = {
        job
        for job in plan.clients
        if first[(job.dataset, job.partition, job.variant)] == job.seed
    }
    return StagePlan(
        plan.name,
        tuple(j for j in plan.clients if j in keep),
        tuple(j for j in plan.servers if j.client in keep),
    )


# =========================================================
# Configuration of one job
# =========================================================
def runtime_config(
    *,
    debug: bool,
    device: str | None = None,
    data_root: str = "./data",
    tb_logdir: str | None = None,
    quiet: bool = True,
) -> fa.RuntimeConfig:
    if debug:
        return fa.RuntimeConfig(
            device="cpu", data_root=data_root, quiet=quiet, tb_logdir=tb_logdir
        )
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if torch.device(device).type != "cuda":
        raise RuntimeError(
            "The real stages need a GPU runtime. Use DEBUG for a CPU check."
        )
    return fa.RuntimeConfig(
        device=device,
        data_root=data_root,
        fast_gpu=True,
        compile_backbone=True,
        quiet=quiet,
        tb_logdir=tb_logdir,
    )


def job_config(
    client: ClientJob,
    server: ServerJob | None,
    runtime: fa.RuntimeConfig,
    *,
    debug: bool,
) -> fa.FaithfulConfig:
    mode, alpha = PARTITIONS[client.partition]
    client_cfg = fa.ClientConfig(
        dataset=client.dataset, partition_mode=mode, alpha=alpha, seed=client.seed
    )
    client_cfg = replace(client_cfg, **dict(client.overrides))
    server_cfg = fa.ServerConfig()
    if server is not None:
        server_cfg = replace(
            server_cfg, num_tasks=server.num_tasks, readings=server.readings
        )
    cfg = fa.FaithfulConfig(client_cfg, server_cfg, runtime)
    if debug:
        cfg = fa.debug_config(cfg)
        cfg = replace(cfg, runtime=runtime)
    if server is not None:
        cfg = replace(cfg, server=replace(cfg.server, **dict(server.overrides)))
    return cfg


# =========================================================
# Storage, status and estimates
# =========================================================
class Store:
    def __init__(self, root: str | Path, stage: str):
        self.root, self.stage = Path(root), stage
        self.base = self.root / stage

    def client_dir(self, client: ClientJob) -> Path:
        return self.base / "clients" / client.key

    def result_path(self, server: ServerJob) -> Path:
        return self.base / "results" / f"{server.key}.json"

    def tb_dir(self, key: str) -> Path:
        return self.base / "tensorboard" / key

    def clean(self) -> None:
        shutil.rmtree(self.base, ignore_errors=True)


def clients_finished(store: Store, client: ClientJob, num_clients: int = 5) -> int:
    folder = store.client_dir(client)
    return sum((folder / f"client_{k}.pt").is_file() for k in range(num_clients))


def backbone_state_bytes(embed_dim: int = 256) -> int:
    model = fa.make_backbone(fa.ClientConfig(pretrained=False, embed_dim=embed_dim))
    return sum(v.numel() * v.element_size() for v in model.state_dict().values())


def artifact_bytes(dataset: str, embed_dim: int = 256) -> dict[str, int]:
    """Size of one client artifact: backbone state, one (mu, L) per class, counts."""
    classes = DATASETS[dataset][1]
    state = backbone_state_bytes(embed_dim)
    one_client = state + 4 * classes * (embed_dim + embed_dim**2) + 8 * classes
    return {
        "client": one_client,
        "initial": state + 4 * classes * (embed_dim + embed_dim**2 + embed_dim),
    }


def client_seconds(
    dataset: str, epochs: int = 50, speed: float = IMAGES_PER_SECOND
) -> float:
    """Time to train the 5 clients of one seed: train images x epochs / speed."""
    return DATASETS[dataset][0] * epochs / speed


def result_state(
    path: Path, cfg: fa.FaithfulConfig, *, fingerprints: tuple[str, str] | None = None
) -> tuple[str, dict[str, Any] | None]:
    """("missing" | "current" | "stale_server_code", stored result).

    A result made under another configuration or other client code raises, because its
    clients are not the ones this run would use. A result that differs only in the server
    code (or has no server code fingerprint, as older results) is "stale_server_code": the
    server job reruns from the saved clients and replaces it."""
    if not path.is_file():
        return "missing", None
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return "missing", None  # a partial file: run again
    client_fp, server_fp = fingerprints or (
        fa.client_code_fingerprint(),
        fa.server_code_fingerprint(),
    )
    expected = cfg.to_dict()
    same = (
        stored.get("config", {}).get("client") == expected["client"]
        and stored.get("config", {}).get("server") == expected["server"]
        and stored.get("code", {}).get("client_code_fingerprint") == client_fp
    )
    if not same:
        raise StageMismatchError(
            f"{path} was produced with another configuration or client code. "
            "Use a new Drive folder or set CLEAN_STAGE to delete this stage and rerun."
        )
    if stored.get("code", {}).get("server_code_fingerprint") != server_fp:
        return "stale_server_code", stored
    return "current", stored


def check_result(path: Path, cfg: fa.FaithfulConfig) -> dict[str, Any] | None:
    """The finished, current result for this configuration, else None (absent, partial or
    made by older server code). A different configuration or client code raises."""
    state, stored = result_state(path, cfg)
    return stored if state == "current" else None


def _current_rows(
    store: Store, jobs: tuple[ServerJob, ...], debug: bool
) -> tuple[list[dict[str, Any]], list[str]]:
    rows, unavailable = [], []
    fingerprints = fa.client_code_fingerprint(), fa.server_code_fingerprint()
    for job in jobs:
        cfg = job_config(job.client, job, fa.RuntimeConfig(), debug=debug)
        try:
            state, result = result_state(
                store.result_path(job), cfg, fingerprints=fingerprints
            )
        except StageMismatchError:
            state, result = "different config or client code", None
        if state == "current" and result is not None:
            if all(reading in result.get("readings", {}) for reading in job.readings):
                rows.append(result)
                continue
            state = "incomplete readings"
        unavailable.append(f"{job.key} ({state})")
    return rows, unavailable


def _with_seed(job: ServerJob, seed: int) -> ServerJob:
    return replace(job, client=replace(job.client, seed=seed))


def _table1_overall(job: ServerJob) -> float | None:
    paper = TABLE1.get((job.client.dataset, job.client.partition))
    return paper[1] if paper is not None and paper[0] == job.num_tasks else None


def _overall_comparison(
    rows: list[dict[str, Any]], reading: str, paper: float
) -> fa.Comparison:
    return fa.compare_to_paper(
        [r["readings"][reading]["overall_test_acc"] for r in rows], paper
    )


def _extra_seed_plan(template: StagePlan, root: str | Path, debug: bool) -> StagePlan:
    store = Store(root, template.name)
    eligible, notes = set(), []
    for job in template.servers:
        if job.client.seed != EXTRA_SEEDS[0]:
            continue
        paper = _table1_overall(job)
        cell = f"{job.client.dataset} {job.client.partition} {job.client.variant}, {job.num_tasks} tasks"
        if paper is None:
            notes.append(f"Ineligible: {cell}: no Table 1 Overall value")
            continue
        rows, unavailable = _current_rows(
            store, tuple(_with_seed(job, seed) for seed in CONFIRM_SEEDS), debug
        )
        if unavailable:
            notes.append(
                f"Ineligible: {cell}: needs five current results; "
                + ", ".join(unavailable)
            )
            continue
        readings = [
            r
            for r in DECISION_READINGS
            if _overall_comparison(rows, r, paper).label == fa.INCONCLUSIVE
        ]
        if readings:
            notes.append(
                f"Eligible: {cell}: inconclusive Overall in {', '.join(readings)}"
            )
            eligible.update(_with_seed(job, seed) for seed in EXTRA_SEEDS)
        else:
            notes.append(f"Ineligible: {cell}: Overall decided in A, B_local and C")
    plan = _with_servers(
        template, tuple(job for job in template.servers if job in eligible)
    )
    return replace(plan, notes=tuple(notes))


def _alternative(job: ServerJob) -> str:
    return job.name if job.client.variant == "default" else job.client.variant


def _sensitivity_confirmation(
    template: StagePlan, root: str | Path, debug: bool
) -> StagePlan:
    grid = stage_plan("stage1_sensitivity")
    rows, unavailable = _current_rows(Store(root, grid.name), grid.servers, debug)
    if unavailable:
        raise RuntimeError(
            "Confirmation requires the full current stage1_sensitivity validation grid. "
            "Unavailable: " + ", ".join(unavailable)
        )
    scores: dict[str, list[dict[str, Any]]] = {}
    for job, row in zip(grid.servers, rows, strict=True):
        scores.setdefault(_alternative(job), []).append(row)
    default = scores.pop("default")
    winners, notes = set(), []
    for name, runs in sorted(scores.items()):
        gains = {
            r: mean(
                alt["readings"][r]["overall_val_acc"]
                - base["readings"][r]["overall_val_acc"]
                for alt, base in zip(runs, default, strict=True)
            )
            for r in DECISION_READINGS
        }
        if any(gain > 2.0 for gain in gains.values()):
            winners.add(name)
        status = "Selected" if name in winners else "Not selected"
        notes.append(
            f"{status}: {name}: "
            + ", ".join(f"{r} {gain:+.2f}" for r, gain in gains.items())
        )
    if not winners:
        notes.append(
            "No sensitivity alternative gained more than 2.0 validation Overall points."
        )
    plan = _with_servers(
        template, tuple(job for job in template.servers if _alternative(job) in winners)
    )
    return replace(
        plan,
        notes=(f"Validation Overall gains on seeds {list(DEV_SEEDS)} (points)", *notes),
    )


def _client_store(plan: StagePlan, store: Store, client: ClientJob) -> Store:
    if plan.name == SENSITIVITY_CONFIRM and client.variant == "default":
        return Store(store.root, "stage1_main")
    return store


@dataclass
class Remaining:
    client_jobs: list[ClientJob]
    server_jobs: list[ServerJob]
    seconds: float
    drive_bytes: int
    total_drive_bytes: int
    notes: list[str]

    def describe(self) -> str:
        lines = [
            f"Remaining: {len(self.client_jobs)} client jobs, {len(self.server_jobs)} server jobs"
        ]
        lines.extend(self.notes)
        lines.append(
            f"Estimated time {self.seconds / 3600:.1f} h "
            "(L4 training; server time uses the 90 s BloodMNIST IID measurement as a proxy)"
        )
        lines.append(
            f"Drive space still to write {self.drive_bytes / 2**30:.2f} GiB "
            f"of {self.total_drive_bytes / 2**30:.2f} GiB for the stage"
        )
        return "\n".join(lines)


def plan_text(
    stage: str,
    plan,
    store: Store,
    runtime: fa.RuntimeConfig,
    debug: bool,
    selection: Selection | None = None,
) -> str:
    """What the plan cell prints for any stage. The counts are those of the selection."""
    if selection is not None and selection.active:
        plan = select_plan(plan, selection)
    if stage == SPEED_STAGE:
        return _speedtest().plan_text(plan, runtime, debug)
    if stage in BASELINE_STAGES:
        return _baselines().plan_text(
            plan, _baselines().BaselineStore(store.root, stage), runtime, debug
        )
    if stage in MIXED_STAGES:
        return _mixed().plan_text(plan, store, debug)
    return (
        f"{stage}: {len(plan.clients)} client jobs, {len(plan.servers)} server jobs\n"
        + remaining_work(plan, store, runtime, debug=debug).describe()
    )


def remaining_work(
    plan: StagePlan,
    store: Store,
    runtime: fa.RuntimeConfig,
    *,
    debug: bool,
    speed: float = IMAGES_PER_SECOND,
    server_seconds: float = SERVER_SECONDS_ESTIMATE,
) -> Remaining:
    """Reads only the result files and artifact file names, so a finished stage costs nothing."""
    todo_servers, todo_clients, notes = [], [], list(plan.notes)
    seconds, drive, total = 0.0, 0, 0
    by_client: dict[ClientJob, list[ServerJob]] = {}
    for server in plan.servers:
        by_client.setdefault(server.client, []).append(server)
    for client in plan.clients:
        pending = [
            s
            for s in by_client.get(client, [])
            if check_result(
                store.result_path(s), job_config(client, s, runtime, debug=debug)
            )
            is None
        ]
        source = _client_store(plan, store, client)
        if source is not store:
            todo_servers.extend(pending)
            seconds += server_seconds * len(pending)
            if pending and clients_finished(source, client) < 5:
                notes.append(f"Missing finished stage1_main clients for {client.key}")
            continue
        size = artifact_bytes(client.dataset)
        total += 5 * size["client"] + size["initial"]
        if not pending:
            continue
        todo_clients.append(client)
        todo_servers.extend(pending)
        done = clients_finished(store, client)
        if done < 5:
            epochs = 2 if debug else 50
            seconds += (5 - done) / 5 * client_seconds(client.dataset, epochs, speed)
            drive += (5 - done) * size["client"] + (size["initial"] if done == 0 else 0)
        seconds += server_seconds * len(pending)
    for dataset in sorted(
        {c.dataset for c in plan.clients if _client_store(plan, store, c) is store}
    ):
        size = artifact_bytes(dataset)
        notes.append(
            f"One client artifact for {dataset}: {size['client'] / 2**20:.0f} MiB "
            f"(5 per seed plus one initial state of {size['initial'] / 2**20:.0f} MiB)"
        )
    return Remaining(todo_clients, todo_servers, seconds, drive, total, notes)


# =========================================================
# Progress bars
# =========================================================
class Progress:
    """Two tqdm.auto bars, so they also draw in a notebook where stderr is not a terminal.

    The stage bar counts jobs and shows elapsed and remaining time. The job bar shows the
    client and epoch while training, and the reading step while on the server, with the
    latest loss. Updates come from callbacks that only pass values the code already has."""

    def __init__(self, total_jobs: int, enabled: bool = True):
        self.enabled = enabled
        self.stage_bar = tqdm(
            total=total_jobs,
            desc="Stage jobs",
            unit="job",
            disable=not enabled,
            leave=True,
            dynamic_ncols=True,
        )
        self.job_bar = None

    def begin(self, label: str, total: int) -> None:
        self.end()
        self.job_bar = tqdm(
            total=max(1, total),
            desc=label,
            unit="step",
            disable=not self.enabled,
            leave=False,
            dynamic_ncols=True,
        )

    def end(self) -> None:
        if self.job_bar is not None:
            self.job_bar.close()
            self.job_bar = None

    def job_done(self) -> None:
        self.end()
        self.stage_bar.update(1)

    def write(self, line: str) -> None:
        if self.enabled:
            tqdm.write(line)
        else:
            print(line)

    def close(self) -> None:
        self.end()
        self.stage_bar.close()

    def __call__(self, event: str, **fields: Any) -> None:
        bar = self.job_bar
        if bar is None:
            return
        if event == "client_epoch":
            bar.set_postfix(
                client=f"{fields['client'] + 1}/5", loss=f"{fields['loss']:.4f}"
            )
            bar.update(1)
        elif event == "client_reused":
            bar.set_postfix(client=f"{fields['client'] + 1}/5", loss="reused")
            bar.update(fields["epochs"])
        elif event == "epoch":
            bar.set_postfix(
                task=f"{fields['task']}/{fields['tasks']}",
                epoch=fields["epoch"],
                loss=f"{fields['loss']:.4f}",
            )
        elif event == "step":
            bar.set_postfix(step=fields["label"], refresh=False)
            bar.update(1)
        elif event == "baseline":
            bar.set_postfix(**fields["postfix"])
            bar.update(fields["advance"])


# =========================================================
# Running a stage
# =========================================================
@dataclass
class StageRun:
    results: dict[str, dict[str, Any]]
    ran: list[str]
    skipped: list[str]
    seconds: float


def run_stage(
    stage: str,
    root: str | Path,
    *,
    debug: bool = False,
    runtime: fa.RuntimeConfig | None = None,
    clean: bool = False,
    log=print,
    progress: bool = True,
    selection: Selection | None = None,
    extra_seeds: bool = False,
) -> StageRun:
    """Run what is missing. Finished clients and finished results are skipped. Results made
    by older server code are rerun from the saved clients. GPU speed settings are on for the
    whole run. `progress` draws the stage and job bars; one line is logged per finished job.
    `selection` limits the run to some datasets, partitions or seeds of the stage."""
    if clean and (extra_seeds or (selection is not None and selection.active)):
        clean_stage(root, stage, selection, extra_seeds=extra_seeds)  # raises
    if extra_seeds and stage not in EXTRA_SEED_RUN_STAGES:
        raise ValueError(f"EXTRA_SEEDS applies to {EXTRA_SEED_RUN_STAGES}")
    if stage in BASELINE_STAGES:
        return _baselines().run_baseline_stage(
            stage,
            root,
            debug=debug,
            runtime=runtime,
            clean=clean,
            log=log,
            progress=progress,
            selection=selection,
            extra_seeds=extra_seeds,
        )
    if stage == SPEED_STAGE:
        return _speedtest().run_speedtest(
            root,
            debug=debug,
            runtime=runtime,
            clean=clean,
            log=log,
            progress=progress,
            selection=selection,
        )
    plan = execution_plan(
        stage, root, debug=debug, extra_seeds=extra_seeds, selection=selection
    )
    runtime = runtime or runtime_config(debug=debug)
    if stage in MIXED_STAGES:
        if clean:
            clean_stage(root, stage, selection, extra_seeds=extra_seeds)
        return _mixed().run_stage(plan, root, runtime, debug=debug, log=log, progress=progress)
    with fa._cuda_fast_mode(fa.FaithfulConfig(runtime=runtime)):
        return _run_stage(stage, plan, root, debug, runtime, clean, log, progress)


def _run_stage(
    stage: str,
    plan: StagePlan,
    root: str | Path,
    debug: bool,
    runtime: fa.RuntimeConfig,
    clean: bool,
    log,
    progress: bool,
) -> StageRun:
    store = Store(root, stage)
    if clean:
        store.clean()
    todo = remaining_work(plan, store, runtime, debug=debug)
    log(
        f"{stage} | debug={debug} | {len(plan.clients)} client jobs, {len(plan.servers)} server jobs"
    )
    log(todo.describe())
    bars = Progress(len(todo.client_jobs) + len(todo.server_jobs), enabled=progress)
    say = bars.write if (progress and log is print) else log
    try:
        started = time.perf_counter()
        results: dict[str, dict[str, Any]] = {}
        ran, skipped = [], []
        data_cache: dict[tuple, fa.DataBundle] = {}
        by_client: dict[ClientJob, list[ServerJob]] = {}
        for server in plan.servers:
            by_client.setdefault(server.client, []).append(server)
        for client in plan.clients:
            servers = by_client.get(client, [])
            configs = {
                s.key: job_config(client, s, runtime, debug=debug) for s in servers
            }
            for s in servers:
                state, stored = result_state(store.result_path(s), configs[s.key])
                if state == "current":
                    results[s.key] = stored
                    skipped.append(s.key)
                elif state == "stale_server_code":
                    say(
                        f"{s.key}: server code changed since this result was made, "
                        "rerunning it from the saved clients"
                    )
            pending = [s for s in servers if s.key not in results]
            if not pending:
                continue
            base = job_config(client, None, runtime, debug=debug)
            data_key = (
                base.client.dataset,
                base.client.seed if base.client.dataset == "synthetic" else 0,
            )
            if data_key not in data_cache:
                data_cache.clear()
                data_cache[data_key] = fa.load_data(base.client, runtime)
            data = data_cache[data_key]

            def tb_runtime(name: str) -> fa.RuntimeConfig:
                return (
                    replace(runtime, tb_logdir=str(store.tb_dir(name)))
                    if runtime.tb_logdir
                    else runtime
                )

            source = _client_store(plan, store, client)
            client_dir = source.client_dir(client)
            if source is store:
                client_cfg = replace(base, runtime=tb_runtime(client.key))
                bars.begin(f"{client.key} clients", 5 * client_cfg.client.epochs)
                with vcl.tensorboard_writer(client_cfg.to_vcl()) as writer:
                    report = fa.run_client_stage(
                        client_cfg, client_dir, data=data, writer=writer, progress=bars
                    )
                bars.job_done()
                say(
                    f"{client.key}: clients trained {report.trained} reused {report.reused}"
                )
            else:
                report = fa.load_client_stage(base, client_dir, data)
                say(f"{client.key}: reused finished {source.stage} clients")
            for server in pending:
                cfg = configs[server.key]
                cfg = replace(cfg, runtime=tb_runtime(server.key))
                tick = time.perf_counter()
                bars.begin(f"{server.key} server", fa.server_progress_steps(cfg.server))
                with vcl.tensorboard_writer(cfg.to_vcl()) as writer:
                    result = fa.run_server_stage(
                        cfg,
                        client_dir,
                        data=data,
                        writer=writer,
                        report=report,
                        progress=bars,
                    )
                result.update(
                    {
                        "stage": stage,
                        "job": server.key,
                        "client_variant": client.variant,
                        "partition": client.partition,
                        "server_name": server.name,
                        "num_tasks": server.num_tasks,
                        "debug": debug,
                        "environment": fa.environment_info(),
                    }
                )
                store.result_path(server).parent.mkdir(parents=True, exist_ok=True)
                fa._atomic_write_json(result, store.result_path(server))
                results[server.key] = result
                ran.append(server.key)
                bars.job_done()
                say(f"{server.key}: {time.perf_counter() - tick:.0f} s")
    finally:
        bars.close()
    return StageRun(results, ran, skipped, time.perf_counter() - started)


def load_results(root: str | Path, stage: str) -> list[dict[str, Any]]:
    folder = Path(root) / stage / "results"
    results = []
    for path in sorted(folder.glob("*.json")):
        try:
            results.append(json.loads(path.read_text(encoding="utf-8")))
        except ValueError:
            continue  # a partial file has no reportable results
    return results


# =========================================================
# Smoke verdict
# =========================================================
def smoke_verdict(results: list[dict[str, Any]]) -> tuple[bool, str]:
    """PASS when reading C with the Step 1a settings lands within 3.0 points of 87.57."""
    rows = [r for r in results if r.get("server_name") == "step1a_regression"]
    if not rows:
        return False, "FAIL: no Step 1a regression result"
    overall = rows[0]["readings"]["C"]["overall_test_acc"]
    mean_ref, half = SMOKE_REFERENCE
    ok = abs(overall - mean_ref) <= half
    return (
        ok,
        f"{'PASS' if ok else 'FAIL'}: reading C Overall {overall:.2f} vs {mean_ref} +/- {half}",
    )


# =========================================================
# Speed check
# =========================================================
def measure_speed(
    cfg: fa.FaithfulConfig, data: fa.DataBundle, *, steps: int = 200, warmup: int = 10
) -> dict[str, float]:
    """Time client training steps and split them: data, backbone forward, proxy loss, backward,
    clip and optimizer. Uses the same loader, AMP and compile settings, and the same GPU
    speed switch, as the client stage."""
    with fa._cuda_fast_mode(cfg):
        return _measure_speed(cfg, data, steps, warmup)


def _measure_speed(
    cfg: fa.FaithfulConfig, data: fa.DataBundle, steps: int, warmup: int
) -> dict[str, float]:
    client, runtime = cfg.client, cfg.runtime
    device = runtime.device
    cuda = torch.device(device).type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    state = {"backbone_state": fa.initial_backbone_state(client)}
    state["proxy_state"] = fa.initial_proxy_state(client, data.num_classes)
    backbone = fa.new_backbone(client, runtime)
    weights, proxy = fa.client_start(client, 0, data.num_classes, state)
    backbone.load_state_dict(weights)
    proxy.to(device)
    forward = backbone
    if runtime.compile_backbone and cuda and callable(getattr(torch, "compile", None)):
        forward = torch.compile(backbone, mode="default", dynamic=True)
    parts, _ = fa.partition_clients(client, data.train.y.cpu().numpy(), len(data.val))
    loader = fa.make_batches(
        data.train, parts[0], client.batch_size, device, balanced=True
    )
    present = torch.as_tensor(
        np.flatnonzero(
            np.bincount(
                data.train.y.cpu().numpy()[parts[0]], minlength=data.num_classes
            )
        ),
        device=device,
    )
    dtype = vcl._amp_dtype(device, runtime.use_amp, runtime.fast_gpu)
    scaler = vcl._grad_scaler(dtype)
    params = list(backbone.parameters()) + list(proxy.parameters())
    opt = vcl._adamw(
        params,
        device=device,
        fast_gpu=runtime.fast_gpu,
        lr=client.lr,
        weight_decay=1e-4,
    )
    backbone.train()
    proxy.train()
    totals = dict.fromkeys(
        ("data", "backbone_forward", "proxy_loss", "backward", "optimizer"), 0.0
    )
    images = 0
    batches = iter(vcl.cycle_loader(loader))
    for step in range(warmup + steps):
        t0 = time.perf_counter()
        x, y = next(batches)
        x, y = x.to(device), y.to(device).reshape(-1).long()
        sync()
        t1 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with vcl._autocast(dtype):
            z = forward(x)
        sync()
        t2 = time.perf_counter()
        with vcl._autocast(dtype):
            loss = proxy(z, y, present, len(parts[0]))
        sync()
        t3 = time.perf_counter()
        (loss if scaler is None else scaler.scale(loss)).backward()
        sync()
        t4 = time.perf_counter()
        if scaler is not None:
            scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        if scaler is None:
            opt.step()
        else:
            if torch.isfinite(grad_norm):
                scaler.step(opt)
            scaler.update()
        sync()
        t5 = time.perf_counter()
        if step >= warmup:
            for name, value in zip(
                totals, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4), strict=True
            ):
                totals[name] += value
            images += y.numel()
    seconds = sum(totals.values())
    out = {
        "images_per_second": images / seconds,
        "steps": float(steps),
        "seconds": seconds,
    }
    out.update({f"share_{k}": v / seconds for k, v in totals.items()})
    return out


def speed_markdown(speed: dict[str, float]) -> str:
    rows = ["| Part | Share of step time |", "|---|---|"]
    rows += [
        f"| {k[6:].replace('_', ' ')} | {100 * v:.1f}% |"
        for k, v in speed.items()
        if k.startswith("share_")
    ]
    return (
        f"{speed['images_per_second']:.0f} images/s over {speed['steps']:.0f} steps\n\n"
        + "\n".join(rows)
    )


# =========================================================
# Report
# =========================================================
def _ms(values: list[float]) -> str:
    return (
        f"{mean(values):.2f} +/- {stdev(values):.2f}"
        if len(values) > 1
        else f"{values[0]:.2f}"
    )


def _metric(record: dict[str, Any], name: str) -> float:
    return {
        "overall": record["overall_test_acc"],
        "overall_val": record["overall_val_acc"],
        "acc_unmasked": record["class_il"]["avg_acc"],
        "acc_masked": record["task_il"]["avg_acc"],
        "forg_unmasked": record["class_il"]["avg_forgetting"],
        "forg_masked": record["task_il"]["avg_forgetting"],
    }[name]


def _fmt(c: fa.Comparison) -> str:
    return f"{c.paper:.2f} | {c.difference:+.2f} | {c.lower:.2f} to {c.upper:.2f} | {c.label}"


def group_results(results: list[dict[str, Any]]) -> dict[tuple, list[dict[str, Any]]]:
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in results:
        key = (
            r["job"].split("_")[0],
            r["partition"],
            r["client_variant"],
            r["num_tasks"],
            r["server_name"],
        )
        groups.setdefault(key, []).append(r)
    return groups


def main_tables(results: list[dict[str, Any]]) -> str:
    """One table per dataset, partition, variant and task count. Mean +/- SD over seeds."""
    out = []
    for (dataset, partition, variant, tasks, server), rows in sorted(
        group_results(results).items()
    ):
        seeds = sorted(r["seed"] for r in rows)
        out.append(
            f"### {dataset} | {partition} | clients {variant} | {tasks} tasks | server {server} | "
            f"seeds {seeds}\n"
        )
        t1 = TABLE1.get((dataset, partition))
        use1 = t1 is not None and t1[0] == tasks
        head = (
            "| Reading | Overall | Avg. Acc. unmasked | Avg. Acc. masked | Forgetting unmasked "
            "| Forgetting masked |"
        )
        if use1:
            head += " Paper Overall | d | 95% interval | Label | Paper Avg. Acc. | d | 95% interval | Label |"
        out += [head, "|" + "---|" * (head.count("|") - 1)]
        for reading in fa.READINGS:
            records = [r["readings"][reading] for r in rows if reading in r["readings"]]
            if not records:
                continue
            cells = [
                _ms([_metric(r, m) for r in records])
                for m in (
                    "overall",
                    "acc_unmasked",
                    "acc_masked",
                    "forg_unmasked",
                    "forg_masked",
                )
            ]
            line = f"| {reading} | " + " | ".join(cells) + " |"
            if use1 and len(records) > 1:
                over = fa.compare_to_paper(
                    [_metric(r, "overall") for r in records], t1[1]
                )
                avg = fa.compare_to_paper(
                    [_metric(r, "acc_masked") for r in records], t1[3]
                )
                line += f" {_fmt(over)} | {_fmt(avg)} |"
            elif use1:
                line += " - |" * 8
            out.append(line)
        out.append("")
        if partition == "iid" and tasks == 4 and dataset in TABLE6:
            out.append(table6_block(dataset, rows))
    return "\n".join(out)


def _extra_seed_report(store: Store, results: list[dict[str, Any]], debug: bool) -> str:
    template = _reseed(stage_plan(store.stage), store.stage, EXTRA_SEEDS)
    groups = group_results(results)
    blocks = []
    for job in template.servers:
        if job.client.seed != EXTRA_SEEDS[0]:
            continue
        client = job.client
        paper = _table1_overall(job)
        if paper is None:
            continue
        extras = tuple(_with_seed(job, s) for s in EXTRA_SEEDS)
        started = any(store.result_path(s).is_file() for s in extras)
        has_clients = any(store.client_dir(s.client).is_dir() for s in extras)
        if not (started or has_clients):
            continue
        base, base_unavailable = _current_rows(
            store, tuple(_with_seed(job, s) for s in CONFIRM_SEEDS), debug
        )
        if not started and (
            base_unavailable
            or not any(
                _overall_comparison(base, r, paper).label == fa.INCONCLUSIVE
                for r in DECISION_READINGS
            )
        ):
            continue
        added, extra_unavailable = _current_rows(store, extras, debug)
        groups.pop(
            (client.dataset, client.partition, client.variant, job.num_tasks, job.name),
            None,
        )
        blocks.append(
            f"### Extra seeds for {client.dataset} | {client.partition} | {client.variant} | {job.num_tasks} tasks\n"
        )
        if not base_unavailable:
            blocks.extend(["**Five-seed results (47–51)**\n", main_tables(base)])
        if base_unavailable or extra_unavailable:
            blocks.append(
                f"Incomplete extra-seed comparison ({len(base)}/5 original and {len(added)}/5 extra "
                "results current). Waiting for "
                + ", ".join(base_unavailable + extra_unavailable)
                + ".\n"
            )
            continue
        combined = base + added
        blocks.extend(
            [
                "**Ten-seed results (47–56)**\n",
                main_tables(combined),
                "**Final Overall labels**\n",
                "| Reading | Final label | Seeds used |",
                "|---|---|---|",
            ]
        )
        for reading in job.readings:
            first = _overall_comparison(base, reading, paper).label
            if first == fa.INCONCLUSIVE:
                blocks.append(
                    f"| {reading} | {_overall_comparison(combined, reading, paper).label} | 47–56 |"
                )
            else:
                blocks.append(f"| {reading} | {first} | 47–51 |")
        blocks.append("")
    if not blocks:
        return main_tables(results)
    return "\n".join(
        [main_tables([r for rows in groups.values() for r in rows]), *blocks]
    )


def _sensitivity_confirmation_report(store: Store, debug: bool) -> str:
    plan = _reseed(stage_plan("stage1_sensitivity"), store.stage, CONFIRM_SEEDS)
    by_alt: dict[str, list[ServerJob]] = {}
    for job in plan.servers:
        by_alt.setdefault(_alternative(job), []).append(job)
    defaults, _ = _current_rows(
        Store(store.root, "stage1_main"), tuple(by_alt.pop("default")), debug
    )
    default = {row["seed"]: row for row in defaults}
    lines = [
        "Test Overall on matching seeds (mean +/- SD).\n",
        "| Alternative | Seeds | Reading | Stage 1 default | Alternative | Gain (points) |",
        "|---|---|---|---|---|---|",
    ]
    notes = []
    for name, jobs in sorted(by_alt.items()):
        if not any(store.result_path(job).is_file() for job in jobs):
            continue
        rows, _ = _current_rows(store, tuple(jobs), debug)
        paired = [row for row in rows if row["seed"] in default]
        seeds = [row["seed"] for row in paired]
        for reading in fa.READINGS:
            if paired:
                base = [
                    _metric(default[seed]["readings"][reading], "overall")
                    for seed in seeds
                ]
                alt = [_metric(row["readings"][reading], "overall") for row in paired]
                lines.append(
                    f"| {name} | {seeds} | {reading} | {_ms(base)} | {_ms(alt)} | {mean(alt) - mean(base):+.2f} |"
                )
        if len(paired) < len(CONFIRM_SEEDS):
            missing = sorted(set(CONFIRM_SEEDS) - set(seeds))
            notes.append(
                f"{name}: awaiting current alternative and default results on matching seeds {missing}."
            )
    return "\n".join([*lines, "", *notes])


def table6_block(dataset: str, rows: list[dict[str, Any]]) -> str:
    paper = TABLE6[dataset]
    header = (
        f"Table 6 ({dataset}, IID, 4 tasks): paper accuracy {paper['acc'][0]} +/- {paper['acc'][1]}, "
        f"forgetting {paper['forgetting'][0]} +/- {paper['forgetting'][1]}. Welch interval of the "
        "difference, the paper's +/- read as SD over 5 seeds.\n"
    )
    lines = [
        header,
        "| Reading | Definition | Ours | Paper | d | 95% interval of d | Label |",
        "|---|---|---|---|---|---|---|",
    ]
    for reading in fa.READINGS:
        records = [r["readings"][reading] for r in rows if reading in r["readings"]]
        if len(records) < 2:
            continue
        for label, metric in (
            ("Overall", "overall"),
            ("Avg. Acc. unmasked", "acc_unmasked"),
            ("Avg. Acc. masked", "acc_masked"),
        ):
            values = [_metric(r, metric) for r in records]
            c = fa.compare_to_paper(values, paper["acc"][0], paper_sd=paper["acc"][1])
            lines.append(
                f"| {reading} | {label} | {_ms(values)} | {c.paper:.2f} | {c.difference:+.2f} | "
                f"{c.lower:.2f} to {c.upper:.2f} | {c.label} |"
            )
        for label, metric in (
            ("Forgetting unmasked", "forg_unmasked"),
            ("Forgetting masked", "forg_masked"),
        ):
            values = [_metric(r, metric) for r in records]
            near = "near zero" if fa.forgetting_near_zero(values) else "not near zero"
            lines.append(
                f"| {reading} | {label} | {_ms(values)} | {paper['forgetting'][0]} | "
                f"{mean(values) - paper['forgetting'][0]:+.2f} | - | {near} (<= 1.0) |"
            )
    return "\n".join(lines) + "\n"


def sensitivity_table(results: list[dict[str, Any]]) -> str:
    """Validation Overall per alternative against the default, flagged above +2.0 points."""
    by_alt: dict[str, dict[int, dict[str, Any]]] = {}
    for r in results:
        name = (
            r["server_name"]
            if r["client_variant"] == "default"
            else r["client_variant"]
        )
        by_alt.setdefault(name, {})[r["seed"]] = r
    default = by_alt.get("default")
    if not default:
        return "No default run yet."
    lines = [
        "Validation Overall (seeds " + ", ".join(map(str, sorted(default))) + "). "
        "ABOVE marks an alternative more than 2.0 points over the default.\n",
        "| Alternative | "
        + " | ".join(f"{x} val Overall | {x} delta" for x in fa.READINGS)
        + " | Flag |",
        "|---|" + "---|---|" * len(fa.READINGS) + "---|",
    ]
    for name, runs in sorted(by_alt.items()):
        cells, flags = [], []
        for reading in fa.READINGS:
            seeds = sorted(set(runs) & set(default))
            if not seeds:
                cells += ["-", "-"]
                continue
            alt = mean(runs[s]["readings"][reading]["overall_val_acc"] for s in seeds)
            base = mean(
                default[s]["readings"][reading]["overall_val_acc"] for s in seeds
            )
            cells += [f"{alt:.2f}", f"{alt - base:+.2f}"]
            if name != "default" and reading in DECISION_READINGS and alt - base > 2.0:
                flags.append(reading)
        lines.append(
            f"| {name} | "
            + " | ".join(cells)
            + f" | {'ABOVE: ' + ', '.join(flags) if flags else ''} |"
        )
    return "\n".join(lines)


def cosine_table(root: str | Path) -> str:
    """Mean pairwise cosine between client class means, separate start beside shared start."""
    found: dict[tuple, dict[str, list[float]]] = {}
    for path in sorted(Path(root).glob("*/results/*.json")):
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if (
            r["client_variant"] not in ("default", "shared")
            or r["server_name"] != "default"
        ):
            continue
        value = r.get("mean_pairwise_mu_cosine")
        if value is not None:
            start = r["config"]["client"]["proxy_start"]
            found.setdefault((r["dataset"], r["partition"], r["seed"]), {}).setdefault(
                start, []
            ).append(value)
    lines = [
        "| Dataset | Partition | Seed | Separate start | Shared start |",
        "|---|---|---|---|---|",
    ]
    for (dataset, partition, seed), starts in sorted(found.items()):
        cells = [
            f"{mean(starts[s]):+.4f}" if s in starts else "-" for s in fa.PROXY_STARTS
        ]
        lines.append(f"| {dataset} | {partition} | {seed} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def report_markdown(stage: str, root: str | Path, *, debug: bool = False) -> str:
    if stage in MIXED_STAGES:
        return _mixed().report_markdown(stage, root, debug)
    if stage in BASELINE_STAGES:
        return _baselines().report_markdown(stage, root)
    if stage == SPEED_STAGE:
        return _speedtest().report_markdown(root)
    results = load_results(root, stage)
    if not results:
        return f"No results for {stage} yet."
    parts = [f"## Report for {stage}\n"]
    if stage == "smoke":
        parts += [smoke_verdict(results)[1], ""]
    if stage == "stage1_sensitivity":
        parts += [sensitivity_table(results), ""]
    elif stage == SENSITIVITY_CONFIRM:
        parts += [_sensitivity_confirmation_report(Store(root, stage), debug)]
    elif stage in EXTRA_SEED_STAGES:
        parts += [_extra_seed_report(Store(root, stage), results, debug)]
    else:
        parts += [main_tables(results)]
    parts += [
        "### Mean pairwise cosine between client class means\n",
        cosine_table(root),
    ]
    return "\n".join(parts)


# =========================================================
# Colab environment
# =========================================================
DEPENDENCY_PROBE = """
import importlib
import json
import sys
from importlib.metadata import version

import torch
import torchvision

gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
snapshot = {
    "torch": version("torch"), "torchvision": version("torchvision"),
    "torch_runtime": str(torch.__version__), "torchvision_runtime": str(torchvision.__version__),
    "cuda": torch.version.cuda, "gpu": gpu,
    "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1) if gpu else None,
}
if len(sys.argv) > 1:
    expected = json.loads(sys.argv[1])
    if snapshot != expected:
        raise RuntimeError(f"Torch, torchvision or CUDA changed after install: {expected} -> {snapshot}")
    device = "cuda" if gpu else "cpu"
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device)
    if torchvision.ops.nms(boxes, torch.ones(1, device=device), 0.5).tolist() != [0]:
        raise RuntimeError(f"torchvision.ops.nms operator check failed on {device}")
    sys.path.insert(0, sys.argv[2])
    for module in ("medmnist", "pyro", "sklearn", "tqdm", "matplotlib", "numpy", "faithful_stages"):
        importlib.import_module(module)
    importlib.import_module("torch.utils.tensorboard")
    print("Verified unchanged Torch, torchvision and CUDA and the pinned imports", flush=True)
else:
    print(json.dumps(snapshot), flush=True)
"""


def prepare_environment(checkout: Path) -> dict[str, Any]:
    """Install the pinned requirements without touching Colab's torch and torchvision, then
    verify in fresh subprocesses that nothing changed."""
    import tempfile

    probe = [sys.executable, "-I", "-B", "-c", DEPENDENCY_PROBE]
    before = json.loads(subprocess.check_output(probe, text=True))
    requirements = checkout / "requirements-colab.txt"
    args = ["-r", str(requirements)]
    if (
        subprocess.run(
            [sys.executable, "-I", "-B", "-c", "import torch.utils.tensorboard"],
            capture_output=True,
            check=False,
        ).returncode
        != 0
    ):
        args.append("tensorboard")
    with tempfile.TemporaryDirectory(prefix="vcl-fpft-faithful-pip-") as folder:
        constraints = Path(folder) / "constraints.txt"
        constraints.write_text(
            "".join(f"{n}=={before[n]}\n" for n in ("torch", "torchvision")),
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", *args],
            check=True,
            env={**os.environ, "PIP_CONSTRAINT": str(constraints)},
        )
    subprocess.run(
        [*probe, json.dumps(before), str(checkout)], cwd=checkout, check=True
    )
    return before


def _md5(path: Path) -> str:
    import hashlib

    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _medmnist_md5(dataset: str) -> str:
    from medmnist import INFO

    return INFO[dataset]["MD5"]


def _medmnist_download(dataset: str, folder: Path) -> None:
    from medmnist import INFO
    from torchvision.datasets.utils import download_url

    download_url(
        url=INFO[dataset]["url"],
        root=str(folder),
        filename=f"{dataset}.npz",
        md5=INFO[dataset]["MD5"],
    )


def prepare_data_files(
    datasets: list[str],
    local_root: str | Path,
    shared_root: str | Path | None,
    log=print,
    *,
    md5_of=_medmnist_md5,
    download=_medmnist_download,
) -> None:
    """Give this session its own copy of every dataset file under `local_root`.

    The shared folder (on Drive) is read, never trusted: a file is copied from it only if its MD5 matches.
    Otherwise the file is downloaded locally and then published to the shared folder under a temporary
    name and a rename, so a session never sees a half-written file. A failed publish is a warning."""
    local, shared = Path(local_root), None if shared_root is None else Path(shared_root)
    local.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        name, want = f"{dataset}.npz", md5_of(dataset)
        target = local / name
        if target.is_file() and _md5(target) == want:
            continue
        copied = False
        if shared is not None and (shared / name).is_file():
            try:
                if _md5(shared / name) == want:
                    tmp = local / f"{name}.{os.getpid()}.tmp"
                    shutil.copyfile(shared / name, tmp)
                    os.replace(tmp, target)
                    copied = True
                    log(f"{name}: copied from the shared folder")
                else:
                    log(
                        f"{name}: the shared copy does not match its MD5 and is not used"
                    )
            except OSError as error:
                log(f"Warning: could not read {name} from the shared folder: {error}")
        if copied:
            continue
        target.unlink(missing_ok=True)
        download(dataset, local)
        if _md5(target) != want:
            raise RuntimeError(f"{target} does not match the MD5 of {dataset}")
        log(f"{name}: downloaded")
        if shared is not None:
            tmp = shared / f"{name}.{os.getpid()}.tmp"
            try:
                shared.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target, tmp)
                os.replace(tmp, shared / name)
            except OSError as error:
                tmp.unlink(missing_ok=True)
                log(f"Warning: could not save {name} to the shared folder: {error}")


def mount_drive(content: Path = Path("/content")) -> Path:
    """Return the stage root on Drive, or a /content folder with a warning when Drive is absent."""
    my_drive = content / "drive" / "MyDrive"
    if not my_drive.is_dir() and content.is_dir():
        try:
            from google.colab import drive

            drive.mount(str(my_drive.parent))
        except Exception as error:  # noqa: BLE001 - a failed mount is reported, not fatal
            print(f"Warning: Drive mount failed: {error}", flush=True)
    if my_drive.is_dir():
        return my_drive / DRIVE_FOLDER
    print(
        "Warning: Drive is unavailable. Results will be lost when the VM shuts down.",
        flush=True,
    )
    return content / "vcl_fpft_faithful"


def gpu_summary() -> str:
    if not torch.cuda.is_available():
        return "no GPU"
    props = torch.cuda.get_device_properties(0)
    return f"{props.name}, {props.total_memory / 2**30:.1f} GiB, compute {props.major}.{props.minor}"
