"""CLI entrypoint and multi-seed runner for VCL-FPFT reproduction."""

import argparse
import csv
import json
import time
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch

# Keep the Phase 1 cross-checkout entry-point import format.
# ruff: noqa: RUF100
# isort: off
from VCL_FPFT import VCLConfig, main as run_single_vcl
# isort: on

tensorboard_writer = import_module(VCLConfig.__module__).tensorboard_writer

DEFAULT_SEEDS = [42, 43, 44, 45, 46]


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run VCL-FPFT (original or Phase 1 fixed preset) across one or more seeds."
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="fixed",
        choices=["original", "fixed"],
        help="Preset configuration: 'original' (7e715e3) or 'fixed' (Phase 1 fixes).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
        help="Random seeds to run (default: 42 43 44 45 46).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for per-seed JSON/CSV logs and aggregated summary.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip seeds whose seed_<seed>.json already exists in --output-dir.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug smoke-check mode (tiny subset, 1-2 epochs).",
    )

    for option in ("fast-gpu", "compile-backbone", "quiet", "progress-events"):
        parser.add_argument(f"--{option}", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--val-every", type=_nonnegative_int, default=None)
    parser.add_argument("--tb-logdir", default=None, help="Optional TensorBoard event directory.")

    # Phase 1 fix overrides (None means inherit from preset)
    parser.add_argument(
        "--fix-bn",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep BatchNorm2d in eval() during local training.",
    )
    parser.add_argument(
        "--fix-dirichlet",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use disjoint class-wise Dirichlet partitioning with min_size retry.",
    )
    parser.add_argument(
        "--kd-seen-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compute replay KD loss only on seen_classes logits.",
    )
    parser.add_argument(
        "--per-class-synth",
        type=int,
        default=None,
        help="Synthetic samples per class (default: 2000 in fixed, 20000 in original).",
    )

    # Dataset / federation / training overrides
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--num-clients", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument(
        "--partition-mode",
        type=str,
        default=None,
        choices=["iid_uniform", "iid_stratified", "dirichlet"],
    )
    parser.add_argument(
        "--fit-mode",
        type=str,
        default="moments_full",
        choices=["vi_diag", "moments_full", "vpnca_full", "local_vpnca"],
    )
    parser.add_argument("--fed-mode", choices=["fedavg", "frozen_shared", "no_fedavg_drift"], default="fedavg")
    parser.add_argument("--cl-protocol", choices=["standard", "strict_no_leak"], default="standard")
    parser.add_argument("--local-loss", choices=["ce", "vpnca"], default="ce")
    parser.add_argument("--vpnca-mc-samples", type=int, default=5)
    parser.add_argument("--vpnca-prior-std", type=float, default=None,
                        help="Gaussian prior standard deviation (default: 1/sqrt(embed_dim)).")
    parser.add_argument("--vpnca-init-sigma", type=float, default=0.05)
    parser.add_argument("--vpnca-kl-weight", type=float, default=1.0)
    parser.add_argument("--vpnca-scale", type=float, default=1.0)
    parser.add_argument("--vpnca-post-steps", type=int, default=200)
    parser.add_argument("--vpnca-post-lr", type=float, default=0.01)
    parser.add_argument("--epochs-emb", type=int, default=None)
    parser.add_argument("--head-epochs", type=int, default=None)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable CUDA float16 AMP during local training and embedding/eval passes.",
    )
    parser.add_argument("--replay-per-old-class", type=int, default=None)
    return parser


def build_config_from_args(args: argparse.Namespace, seed: int | None = None) -> VCLConfig:
    overrides: dict[str, Any] = {
        "fix_bn": args.fix_bn,
        "fix_dirichlet": args.fix_dirichlet,
        "kd_seen_only": args.kd_seen_only,
        "per_class_synth": args.per_class_synth,
        "dataset": args.dataset,
        "data_root": args.data_root,
        "num_clients": args.num_clients,
        "alpha": args.alpha,
        "partition_mode": args.partition_mode,
        "fit_mode": args.fit_mode,
        "fed_mode": args.fed_mode,
        "cl_protocol": args.cl_protocol,
        "local_loss": args.local_loss,
        "vpnca_mc_samples": args.vpnca_mc_samples,
        "vpnca_prior_std": args.vpnca_prior_std,
        "vpnca_init_sigma": args.vpnca_init_sigma,
        "vpnca_kl_weight": args.vpnca_kl_weight,
        "vpnca_scale": args.vpnca_scale,
        "vpnca_post_steps": args.vpnca_post_steps,
        "vpnca_post_lr": args.vpnca_post_lr,
        "epochs_emb": args.epochs_emb,
        "head_epochs": args.head_epochs,
        "num_tasks": args.num_tasks,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "use_amp": bool(args.amp),
        "replay_per_old_class": args.replay_per_old_class,
        "debug": bool(args.debug),
        "fast_gpu": args.fast_gpu,
        "compile_backbone": args.compile_backbone,
        "quiet": args.quiet,
        "progress_events": args.progress_events,
        "val_every": args.val_every,
        "tb_logdir": args.tb_logdir,
    }
    if seed is not None:
        overrides["seed"] = int(seed)
    return VCLConfig.from_preset(args.preset, **overrides)


def write_seed_csv(path: Path, result: dict[str, Any]) -> None:
    cil = result.get("class_il") or {}
    til = result.get("task_il") or {}
    row = {
        "seed": result["seed"],
        "preset": result["preset"],
        "one_shot_test_acc": result.get("one_shot_test_acc"),
        "overall_test_acc": result.get("overall_test_acc"),
        "class_il_avg_acc": cil.get("avg_acc"),
        "class_il_avg_forgetting": cil.get("avg_forgetting"),
        "task_il_avg_acc": til.get("avg_acc"),
        "task_il_avg_forgetting": til.get("avg_forgetting"),
        "duration_sec": result.get("duration_sec"),
    }
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def _extract_metric(result: dict[str, Any], key: str) -> float | None:
    if key in ("one_shot_test_acc", "overall_test_acc", "duration_sec"):
        val = result.get(key)
        return float(val) if val is not None else None
    if key == "class_il_avg_acc":
        val = (result.get("class_il") or {}).get("avg_acc")
        return float(val) if val is not None else None
    if key == "class_il_avg_forgetting":
        val = (result.get("class_il") or {}).get("avg_forgetting")
        return float(val) if val is not None else None
    if key == "task_il_avg_acc":
        val = (result.get("task_il") or {}).get("avg_acc")
        return float(val) if val is not None else None
    if key == "task_il_avg_forgetting":
        val = (result.get("task_il") or {}).get("avg_forgetting")
        return float(val) if val is not None else None
    raise KeyError(key)


SUMMARY_METRICS = [
    "one_shot_test_acc",
    "overall_test_acc",
    "class_il_avg_acc",
    "class_il_avg_forgetting",
    "task_il_avg_acc",
    "task_il_avg_forgetting",
    "duration_sec",
]


def aggregate_seed_results(seed_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean +/- std (sample std, ddof=1 when n > 1) across seed results."""
    metrics_summary: dict[str, dict[str, Any]] = {}
    for metric in SUMMARY_METRICS:
        vals = [v for r in seed_results if (v := _extract_metric(r, metric)) is not None]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        metrics_summary[metric] = {
            "mean": float(np.mean(arr)),
            "std": std,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "n_seeds": len(arr),
        }
    return {
        "seeds": [int(r["seed"]) for r in seed_results],
        "preset": seed_results[0]["preset"] if seed_results else None,
        "dataset": _common_config_value(seed_results, "dataset"),
        "debug": _common_config_value(seed_results, "debug"),
        "metrics": metrics_summary,
    }


def _common_config_value(seed_results: Sequence[dict[str, Any]], key: str) -> Any:
    """Report the effective setting only if all saved seeds agree."""
    values = {(result.get("config") or {}).get(key) for result in seed_results}
    return values.pop() if len(values) == 1 else None


def write_json_atomic(path: Path, result: dict[str, Any]) -> None:
    payload = json.dumps(result, indent=2)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_summary_files(output_dir: Path, summary: dict[str, Any]) -> None:
    summary_json = output_dir / "summary.json"
    write_json_atomic(summary_json, summary)

    summary_csv = output_dir / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["metric", "mean", "std", "min", "max", "n_seeds"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for metric, stats in summary["metrics"].items():
            writer.writerow({"metric": metric, **stats})


def run_seeds(
    args: argparse.Namespace,
    runner_fn: Callable[[VCLConfig], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_results: list[dict[str, Any]] = []
    for seed in args.seeds:
        seed_json = out_dir / f"seed_{seed}.json"
        seed_csv = out_dir / f"seed_{seed}.csv"

        cfg = build_config_from_args(args, seed=seed)
        if args.resume and seed_json.exists():
            cfg.info(f"[Resume] Loading existing results for seed={seed} from {seed_json}")
            result = json.loads(seed_json.read_text(encoding="utf-8"))
            saved = result.get("config", {})
            for key, expected, old_default in (
                ("fast_gpu", cfg.fast_gpu, False), ("val_every", cfg.resolved_val_every, 1),
                ("compile_backbone", cfg.compile_backbone, False),
                ("fed_mode", cfg.fed_mode, "fedavg"),
                ("cl_protocol", cfg.cl_protocol, "standard"),
            ):
                actual = saved.get(key, old_default)
                if type(actual) is not type(expected) or actual != expected:
                    raise ValueError(f"{seed_json}: resume config mismatch for {key}")
            event = "seed_skipped"
        else:
            cfg.progress("seed_start", seed=seed)
            with tensorboard_writer(cfg) as writer:
                track_cuda_peak = writer is not None and torch.device(cfg.device).type == "cuda"
                if track_cuda_peak:
                    torch.cuda.reset_peak_memory_stats(cfg.device)
                t0 = time.perf_counter()
                result = run_single_vcl(cfg, writer=writer) if runner_fn is None else runner_fn(cfg)
                result["duration_sec"] = round(time.perf_counter() - t0, 3)
                if writer is not None:
                    writer.add_scalar("system/seed_duration_sec", result["duration_sec"], 0)
                if track_cuda_peak:
                    writer.add_scalar("system/peak_vram_mb", torch.cuda.max_memory_allocated(cfg.device) / 1024**2, 0)
            write_json_atomic(seed_json, result)
            write_seed_csv(seed_csv, result)
            event = "seed_done"
        fields = {key: _extract_metric(result, key) for key in (
            "duration_sec", "one_shot_test_acc", "overall_test_acc",
            "class_il_avg_acc", "class_il_avg_forgetting", "task_il_avg_acc",
        )}
        cfg.progress(event, seed=seed, **fields)

        seed_results.append(result)

    summary = aggregate_seed_results(seed_results)
    write_summary_files(out_dir, summary)

    if not args.quiet:
        print("\n=== Aggregated Multi-Seed Summary ===")
        for metric, stats in summary["metrics"].items():
            print(f"  {metric}: {stats['mean']:.4f} +/- {stats['std']:.4f} (n={stats['n_seeds']})")
    return summary


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_seeds(args)


if __name__ == "__main__":
    main()
