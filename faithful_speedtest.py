"""GPU speed test (notebook stage `speedtest`): which form of the training step is fastest here.

Four forms of the backbone are timed on BloodMNIST, for the method's client step (variational
Proxy-NCA loss) and for the baselines' cross-entropy step: no compile, torch.compile(dynamic=True)
as the client stage uses it now, torch.compile with its default dynamic setting, and
mode "max-autotune". Batch size, 224 x 224 inputs and precision are the method's. The test changes
no default of any stage.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    from . import VCL_FPFT as vcl
    from . import faithful as fa
    from . import faithful_stages as stg
except ImportError:  # pragma: no cover - flat public checkout
    import faithful as fa
    import faithful_stages as stg
    import VCL_FPFT as vcl

STAGE = "speedtest"
FORMS = ("eager", "compile_dynamic", "compile_default", "compile_max_autotune")
KINDS = ("method", "baseline_ce")
COMPILE_ARGS = {
    "compile_dynamic": {"mode": "default", "dynamic": True},
    "compile_default": {"mode": "default"},
    "compile_max_autotune": {"mode": "max-autotune"},
}
MIN_STEPS = 200
WARMUP_STEPS = 10
BUDGET_SECONDS = 420.0  # forms not yet started are skipped after this much time (target: 10 minutes on an L4)
SMI_FIELDS = "name,utilization.gpu,power.draw,power.limit,clocks.sm,temperature.gpu"
SMI_KEYS = (
    "name",
    "utilization_pct",
    "power_w",
    "power_limit_w",
    "clock_mhz",
    "temperature_c",
)
STAGE2B_PARTITION_IMAGES = sum(
    stg.DATASETS[d][0] for d in ("octmnist", "pathmnist", "tissuemnist")
)
STAGE2B_CLIENT_JOBS = (
    15  # three datasets, five seeds; one compile each is the upper bound
)
STAGE4A_FEDAVG_IMAGES = (
    sum(stg.DATASETS[d][0] for d in ("bloodmnist", "dermamnist")) * 3 * 5 * 50
)


@dataclass(frozen=True)
class SpeedPlan:
    name: str = STAGE
    datasets: tuple[str, ...] = ("bloodmnist",)
    clients: tuple = ()
    servers: tuple = ()
    jobs: tuple = ()


def speed_plan() -> SpeedPlan:
    return SpeedPlan()


def plan_text(plan: SpeedPlan, runtime: fa.RuntimeConfig, debug: bool) -> str:
    return (
        f"speedtest: {len(FORMS)} forms x {len(KINDS)} steps on {gpu_name(runtime)}. "
        f"At least {MIN_STEPS} timed steps each. Changes no default. "
        "Writes one JSON file per GPU name. About 10 minutes on an L4; max-autotune can take several of them."
    )


def gpu_name(runtime: fa.RuntimeConfig) -> str:
    if torch.device(runtime.device).type == "cuda":
        return torch.cuda.get_device_name(torch.device(runtime.device))
    return "cpu"


def file_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "unknown"


# ---- nvidia-smi sampling ----------------------------------------------
def parse_smi(text: str) -> dict[str, Any] | None:
    """One line of `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`; N/A becomes None."""
    parts = (
        [p.strip() for p in text.strip().splitlines()[0].split(",")]
        if text.strip()
        else []
    )
    if len(parts) != len(SMI_KEYS):
        return None
    out: dict[str, Any] = {"name": parts[0]}
    for key, value in zip(SMI_KEYS[1:], parts[1:], strict=True):
        try:
            out[key] = float(value)
        except ValueError:
            out[key] = None
    return out


def query_smi() -> dict[str, Any] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        done = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={SMI_FIELDS}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_smi(done.stdout)


class SmiSampler:
    """Samples nvidia-smi about once per second while the timed steps run. Never raises."""

    def __init__(self, query=query_smi, interval: float = 1.0):
        self.query, self.interval, self.samples = query, interval, []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                sample = self.query()
            except Exception:  # noqa: BLE001 - monitoring must not break the test
                sample = None
            if sample:
                self.samples.append(sample)
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=15)

    def summary(self) -> dict[str, Any] | None:
        if not self.samples:
            return None
        out: dict[str, Any] = {
            "name": self.samples[0]["name"],
            "samples": len(self.samples),
        }
        for key in SMI_KEYS[1:]:
            values = [s[key] for s in self.samples if s.get(key) is not None]
            out[key] = (
                {"mean": float(np.mean(values)), "max": float(np.max(values))}
                if values
                else None
            )
        out["power_limit_w"] = self.samples[-1].get("power_limit_w")
        return out


# ---- the timed steps ---------------------------------------------------
def wrap_backbone(form: str, backbone):
    if form == "eager":
        return backbone
    compile_model = getattr(torch, "compile", None)
    if compile_model is None:
        raise AttributeError("torch.compile is not available")
    return compile_model(backbone, **COMPILE_ARGS[form])


def make_step(
    kind: str, cfg: fa.FaithfulConfig, data: fa.DataBundle, backbone, forward, loader
):
    """A function that runs one training step and returns the number of images in it."""
    client, runtime = cfg.client, cfg.runtime
    device = runtime.device
    dtype = vcl._amp_dtype(device, runtime.use_amp, runtime.fast_gpu)
    scaler = vcl._grad_scaler(dtype)
    if kind == "method":
        head = fa.make_proxy(client, data.num_classes).to(device)
        present = torch.as_tensor(
            np.flatnonzero(
                np.bincount(data.train.y.cpu().numpy(), minlength=data.num_classes)
            ),
            device=device,
        )
    else:
        head = vcl.LinearHead(client.embed_dim, data.num_classes).to(device)
    params = list(backbone.parameters()) + list(head.parameters())
    opt = vcl._adamw(
        params,
        device=device,
        fast_gpu=runtime.fast_gpu,
        lr=client.lr,
        weight_decay=1e-4,
    )
    batches = iter(vcl.cycle_loader(loader))
    backbone.train()
    head.train()

    def step() -> int:
        x, y = next(batches)
        x, y = x.to(device), y.to(device).reshape(-1).long()
        opt.zero_grad(set_to_none=True)
        with vcl._autocast(dtype):
            z = forward(x)
            loss = (
                head(z, y, present, len(loader.indices))
                if kind == "method"
                else F.cross_entropy(head(z).float(), y)
            )
        (loss if scaler is None else scaler.scale(loss)).backward()
        if kind == "method":
            if scaler is not None:
                scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            if scaler is None:
                opt.step()
            else:
                if torch.isfinite(norm):
                    scaler.step(opt)
                scaler.update()
        elif scaler is None:
            opt.step()
        else:
            scaler.step(opt)
            scaler.update()
        return int(y.numel())

    return step


def time_kind(
    kind: str,
    form: str,
    cfg: fa.FaithfulConfig,
    data: fa.DataBundle,
    backbone,
    forward,
    *,
    steps: int,
    warmup: int,
    smi=query_smi,
) -> dict[str, Any]:
    """Warm up, then time `steps` steps. The loader holds three full batches and one smaller one, so
    every fourth step has the smaller last batch of an epoch, which can make a compiled step recompile."""
    runtime, client = cfg.runtime, cfg.client
    cuda = torch.device(runtime.device).type == "cuda"
    size = 3 * client.batch_size + max(1, client.batch_size // 3)
    indices = np.arange(min(size, len(data.train)))
    loader = fa.make_batches(
        data.train,
        indices,
        client.batch_size,
        runtime.device,
        balanced=kind == "method",
        shuffle=kind != "method",
    )
    step = make_step(kind, cfg, data, backbone, forward, loader)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    tick = time.perf_counter()
    for _ in range(warmup):
        step()
    if cuda:
        torch.cuda.synchronize()
    warm = time.perf_counter() - tick
    images = 0
    with SmiSampler(smi) as sampler:
        tick = time.perf_counter()
        for _ in range(steps):
            images += step()
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
    ips = images / elapsed
    out = {
        "ok": True,
        "warmup_seconds": warm,
        "images_per_second": ips,
        "timed_steps": steps,
        "timed_seconds": elapsed,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
        "gpu_monitor": sampler.summary(),
    }
    if kind == "method":
        out["est_stage2b_partition_hours"] = (
            STAGE2B_PARTITION_IMAGES * 5 * 50 / ips
            + STAGE2B_CLIENT_JOBS * (warm if form != "eager" else 0.0)
        ) / 3600
    else:
        out["est_stage4a_fedavg_hours"] = STAGE4A_FEDAVG_IMAGES / ips / 3600
    return out


def graph_count() -> int | None:
    try:
        from torch._dynamo.utils import counters

        return int(counters["stats"]["unique_graphs"])
    except Exception:  # noqa: BLE001 - an internal counter that may not exist
        return None


def measure_forms(
    cfg: fa.FaithfulConfig,
    data: fa.DataBundle,
    *,
    forms=FORMS,
    steps: int = MIN_STEPS,
    warmup: int = WARMUP_STEPS,
    wrap=wrap_backbone,
    smi=query_smi,
    budget: float = BUDGET_SECONDS,
    log=print,
    progress=None,
) -> dict[str, dict[str, Any]]:
    """{form: {kind: result}}. A form that fails keeps its error text and the test goes on."""
    runtime = cfg.runtime
    cuda = torch.device(runtime.device).type == "cuda"
    start = time.perf_counter()
    out: dict[str, dict[str, Any]] = {}
    for form in forms:
        if form in COMPILE_ARGS and not cuda and wrap is wrap_backbone:
            out[form] = {
                k: {"ok": False, "skipped": "needs a CUDA device"} for k in KINDS
            }
        elif form in COMPILE_ARGS and time.perf_counter() - start > budget:
            out[form] = {
                k: {"ok": False, "skipped": f"time budget of {budget:.0f} s used up"}
                for k in KINDS
            }
        else:
            out[form] = {}
            try:
                backbone = fa.new_backbone(cfg.client, runtime)
                backbone.load_state_dict(fa.initial_backbone_state(cfg.client))
                forward = wrap(form, backbone)
                before = graph_count()
                for kind in KINDS:  # the compiled backbone is shared by both kinds
                    try:
                        out[form][kind] = time_kind(
                            kind,
                            form,
                            cfg,
                            data,
                            backbone,
                            forward,
                            steps=steps,
                            warmup=warmup,
                            smi=smi,
                        )
                    except Exception as error:  # noqa: BLE001 - reported, the test goes on
                        out[form][kind] = {
                            "ok": False,
                            "error": f"{type(error).__name__}: {error}",
                        }
                after = graph_count()
                if before is not None and after is not None:
                    out[form]["graphs_compiled"] = after - before
            except Exception as error:  # noqa: BLE001
                for kind in KINDS:
                    out[form].setdefault(
                        kind, {"ok": False, "error": f"{type(error).__name__}: {error}"}
                    )
            finally:
                _reset_compiler()
        for kind in KINDS:
            r = out[form][kind]
            log(
                f"{form} / {kind}: "
                + (
                    f"{r['images_per_second']:.0f} images/s, warm-up {r['warmup_seconds']:.1f} s"
                    if r.get("ok")
                    else r.get("error") or r.get("skipped")
                )
            )
        fa.notify(progress, "step", label=form)
    return out


def _reset_compiler() -> None:
    with contextlib.suppress(Exception):  # nothing to reset on a build without dynamo
        torch._dynamo.reset()


# ---- stage entry points -------------------------------------------------
def run_speedtest(
    root: str | Path,
    *,
    debug: bool = False,
    runtime: fa.RuntimeConfig | None = None,
    clean: bool = False,
    log=print,
    progress: bool = True,
    selection=None,
    forms=FORMS,
    wrap=wrap_backbone,
    smi=query_smi,
) -> stg.StageRun:
    if selection is not None and selection.active:
        raise ValueError(
            "speedtest takes no ONLY_DATASETS, ONLY_PARTITIONS or ONLY_SEEDS"
        )
    runtime = runtime or stg.runtime_config(debug=debug)
    if clean:
        stg.Store(root, STAGE).clean()
    cfg = stg.job_config(
        stg.ClientJob("bloodmnist", "a0.3", 42), None, runtime, debug=debug
    )
    steps, warmup = (6, 5) if debug else (MIN_STEPS, WARMUP_STEPS)
    started = time.perf_counter()
    bars = stg.Progress(len(forms), enabled=progress)
    say = bars.write if (progress and log is print) else log
    try:
        with fa._cuda_fast_mode(cfg):
            data = fa.load_data(cfg.client, runtime)
            results = measure_forms(
                cfg,
                data,
                forms=forms,
                steps=steps,
                warmup=warmup,
                wrap=wrap,
                smi=smi,
                log=say,
                progress=lambda event, **f: bars.stage_bar.update(1),
            )
    finally:
        bars.close()
    name = gpu_name(runtime)
    record = {
        "schema": "vcl-fpft-faithful-speedtest/1",
        "gpu": name,
        "debug": debug,
        "timed_steps": steps,
        "warmup_steps": warmup,
        "batch_size": cfg.client.batch_size,
        "image_size": cfg.client.image_size,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "forms": results,
        "environment": fa.environment_info(),
        "code": fa.code_version(),
        "seconds": time.perf_counter() - started,
    }
    path = Path(root) / STAGE / f"{file_name(name)}{'_debug' if debug else ''}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    fa._atomic_write_json(record, path)
    say(f"Saved {path}")
    return stg.StageRun({name: record}, [name], [], record["seconds"])


def load_results(root: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((Path(root) / STAGE).glob("*.json"))
    ]


def report_markdown(root: str | Path) -> str:
    records = load_results(root)
    if not records:
        return "No results for speedtest yet."
    parts = [
        "## Report for speedtest\n",
        "No stage default was changed by this test.\n",
    ]
    for r in records:
        env = r["environment"]
        parts.append(
            f"### {r['gpu']} | torch {env['torch']} | CUDA {env['cuda']} | {r['timed_steps']} timed steps "
            f"| batch {r['batch_size']} | {r['image_size']} px\n"
        )
        parts += [
            "| Form | Step | Compile and warm-up (s) | Images/s | Peak GPU (GiB) | Estimated hours | Note |",
            "|---|---|---|---|---|---|---|",
        ]
        for form in (f for f in FORMS if f in r["forms"]):
            kinds = r["forms"][form]
            for kind in KINDS:
                x = kinds[kind]
                if not x.get("ok"):
                    parts.append(
                        f"| {form} | {kind} | - | - | - | - | {x.get('error') or x.get('skipped')} |"
                    )
                    continue
                hours = x.get(
                    "est_stage2b_partition_hours", x.get("est_stage4a_fedavg_hours")
                )
                label = (
                    "one Stage 2b partition" if kind == "method" else "Stage 4a FedAvg"
                )
                peak = "-" if x["peak_gpu_gib"] is None else f"{x['peak_gpu_gib']:.2f}"
                parts.append(
                    f"| {form} | {kind} | {x['warmup_seconds']:.1f} | {x['images_per_second']:.0f} | "
                    f"{peak} | {hours:.1f} ({label}) | graphs {kinds.get('graphs_compiled', '-')} |"
                )
        monitors = [
            x["gpu_monitor"]
            for kinds in r["forms"].values()
            for k in KINDS
            if (x := kinds[k]).get("ok") and x.get("gpu_monitor")
        ]
        if monitors:
            last = monitors[-1]
            parts.append(
                "\nnvidia-smi during the timed steps (last form): "
                + ", ".join(
                    f"{k} {v['mean']:.0f} (max {v['max']:.0f})"
                    for k, v in last.items()
                    if isinstance(v, dict)
                )
                + f", power limit {last['power_limit_w']} W"
            )
        else:
            parts.append("\nNo nvidia-smi samples.")
        parts.append(
            "\nThese estimates cover training. The method estimate adds compile and warm-up time "
            f"once per client job ({STAGE2B_CLIENT_JOBS} for a Stage 2b partition). "
            "CUDA baseline training uses the compile_dynamic form; evaluation and per-image importance run eager."
        )
    return "\n".join(parts)
