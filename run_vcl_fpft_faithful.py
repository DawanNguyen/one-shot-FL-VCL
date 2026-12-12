"""CLI for the faithful VCL-FPFT reproduction: client stage, server stage, or both."""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch

# Keep the cross-checkout entry-point import format.
# ruff: noqa: RUF100
# isort: off
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from vcl_fpft import faithful  # noqa: E402
except ImportError:  # the flat public checkout keeps the modules next to this script
    import faithful  # noqa: E402
# isort: on

DEFAULT_SEEDS = [47, 48, 49, 50, 51]


def build_parser() -> argparse.ArgumentParser:
    client, server = faithful.ClientConfig(), faithful.ServerConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("client", "server", "both"), default="both")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/faithful"))
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--debug", action="store_true",
                        help="Tiny synthetic images on CPU, 2 epochs. No download.")
    parser.add_argument("--overwrite-clients", action="store_true",
                        help="Delete existing client artifacts of this seed and retrain.")
    run = parser.add_argument_group("runtime")
    run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run.add_argument("--data-root", default="./data")
    run.add_argument("--amp", action="store_true")
    run.add_argument("--fast-gpu", action="store_true",
                     help="Resident batches, bf16/fp16 autocast and fused AdamW on CUDA.")
    run.add_argument("--compile", action="store_true", help="torch.compile the client backbone.")
    run.add_argument("--quiet", action="store_true")
    run.add_argument("--tb-logdir", default=None, help="Write TensorBoard logs here.")
    cl = parser.add_argument_group("client stage (changes the client artifacts)")
    cl.add_argument("--dataset", default=client.dataset)
    cl.add_argument("--partition-mode", choices=("iid_uniform", "iid_stratified", "dirichlet"),
                    default=client.partition_mode)
    cl.add_argument("--alpha", type=float, default=client.alpha)
    cl.add_argument("--num-clients", type=int, default=client.num_clients)
    cl.add_argument("--epochs", type=int, default=client.epochs)
    cl.add_argument("--batch-size", type=int, default=client.batch_size)
    cl.add_argument("--proxy-start", choices=faithful.PROXY_STARTS, default=client.proxy_start)
    cl.add_argument("--prior-std", type=float, default=client.prior_std)
    cl.add_argument("--kl-weight", type=float, default=client.kl_weight)
    cl.add_argument("--init-sigma", type=float, default=client.init_sigma)
    cl.add_argument("--sampling", choices=faithful.SAMPLING, default=client.sampling)
    sv = parser.add_argument_group("server stage (never invalidates client artifacts)")
    sv.add_argument("--readings", nargs="+", choices=faithful.READINGS, default=list(server.readings))
    sv.add_argument("--num-tasks", type=int, default=server.num_tasks)
    sv.add_argument("--kd-outputs", choices=faithful.KD_OUTPUTS, default=server.kd_outputs)
    sv.add_argument("--kd-direction", choices=faithful.KD_DIRECTIONS, default=server.kd_direction)
    sv.add_argument("--footnote2-steps", type=int, default=server.footnote2_steps,
                    help="0 turns the footnote 2 step off.")
    sv.add_argument("--footnote2-use", choices=faithful.FOOTNOTE2_USES, default=server.footnote2_use)
    sv.add_argument("--prior-beta", type=float, default=server.prior_beta)
    sv.add_argument("--head-type", choices=("linear", "cosine"), default=server.head_type)
    return parser


def config_from_args(args: argparse.Namespace, seed: int) -> faithful.FaithfulConfig:
    runtime = faithful.RuntimeConfig(
        device=args.device, data_root=args.data_root, use_amp=args.amp, fast_gpu=args.fast_gpu,
        compile_backbone=args.compile, quiet=args.quiet, tb_logdir=args.tb_logdir,
    )
    client = faithful.ClientConfig(
        dataset=args.dataset, partition_mode=args.partition_mode, alpha=args.alpha,
        num_clients=args.num_clients, seed=seed, epochs=args.epochs, batch_size=args.batch_size,
        proxy_start=args.proxy_start, prior_std=args.prior_std, kl_weight=args.kl_weight,
        init_sigma=args.init_sigma, sampling=args.sampling,
    )
    server = faithful.ServerConfig(
        num_tasks=args.num_tasks, readings=tuple(args.readings), kd_outputs=args.kd_outputs,
        kd_direction=args.kd_direction, footnote2_steps=args.footnote2_steps,
        footnote2_use=args.footnote2_use, prior_beta=args.prior_beta, head_type=args.head_type,
    )
    cfg = faithful.FaithfulConfig(client, server, runtime)
    if args.debug:
        cfg = faithful.debug_config(cfg)
        cfg = replace(cfg, runtime=replace(cfg.runtime, device="cpu", fast_gpu=False, compile_backbone=False))
    return cfg


def summary_line(name: str, record: dict) -> str:
    return (
        f"  {name:<11} one-shot {record['one_shot_test_acc']:6.2f}  overall {record['overall_test_acc']:6.2f}"
        f"  val {record['overall_val_acc']:6.2f}  AvgAcc {record['class_il']['avg_acc']:6.2f}"
        f"  forgetting {record['class_il']['avg_forgetting']:6.2f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for seed in args.seeds:
        cfg = config_from_args(args, seed)
        result = faithful.run(cfg, args.output_dir, stage=args.stage, overwrite_clients=args.overwrite_clients)
        if result is None:
            print(f"seed {seed}: client stage done")
            continue
        print(f"seed {seed}: {result['result_path']}")
        for name, record in result["readings"].items():
            print(summary_line(name, record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
