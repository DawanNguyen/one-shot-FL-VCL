"""CLI entrypoint and multi-seed runner for VCL-FPFT reproduction."""

import argparse
import csv
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from VCL_FPFT import VCLConfig, main as run_single_vcl


DEFAULT_SEEDS = [42, 43, 44, 45, 46]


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
        choices=["vi_diag", "moments_full", "vpnca_full"],
    )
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


def build_config_from_args(args: argparse.Namespace, seed: Optional[int] = None) -> VCLConfig:
    overrides: Dict[str, Any] = {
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
    }
    if seed is not None:
        overrides["seed"] = int(seed)
    return VCLConfig.from_preset(args.preset, **overrides)


def write_seed_csv(path: Path, result: Dict[str, Any]) -> None:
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


def _extract_metric(result: Dict[str, Any], key: str) -> Optional[float]:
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


def aggregate_seed_results(seed_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean +/- std (sample std, ddof=1 when n > 1) across seed results."""
    metrics_summary: Dict[str, Dict[str, Any]] = {}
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
            "n_seeds": int(len(arr)),
        }
    return {
        "seeds": [int(r["seed"]) for r in seed_results],
        "preset": seed_results[0]["preset"] if seed_results else None,
        "dataset": _common_config_value(seed_results, "dataset"),
        "debug": _common_config_value(seed_results, "debug"),
        "metrics": metrics_summary,
    }


def _common_config_value(seed_results: Sequence[Dict[str, Any]], key: str) -> Any:
    """Report the effective setting only if all saved seeds agree."""
    values = {(result.get("config") or {}).get(key) for result in seed_results}
    return values.pop() if len(values) == 1 else None


def write_json_atomic(path: Path, result: Dict[str, Any]) -> None:
    payload = json.dumps(result, indent=2)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_summary_files(output_dir: Path, summary: Dict[str, Any]) -> None:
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
    runner_fn: Callable[[VCLConfig], Dict[str, Any]] = run_single_vcl,
) -> Dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_results: List[Dict[str, Any]] = []
    for seed in args.seeds:
        seed_json = out_dir / f"seed_{seed}.json"
        seed_csv = out_dir / f"seed_{seed}.csv"

        if args.resume and seed_json.exists():
            print(f"[Resume] Loading existing results for seed={seed} from {seed_json}")
            result = json.loads(seed_json.read_text(encoding="utf-8"))
        else:
            cfg = build_config_from_args(args, seed=seed)
            t0 = time.perf_counter()
            result = runner_fn(cfg)
            result["duration_sec"] = round(time.perf_counter() - t0, 3)
            write_json_atomic(seed_json, result)
            write_seed_csv(seed_csv, result)

        seed_results.append(result)

    summary = aggregate_seed_results(seed_results)
    write_summary_files(out_dir, summary)

    print("\n=== Aggregated Multi-Seed Summary ===")
    for metric, stats in summary["metrics"].items():
        print(f"  {metric}: {stats['mean']:.4f} +/- {stats['std']:.4f} (n={stats['n_seeds']})")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_seeds(args)


if __name__ == "__main__":
    main()
