"""
MetaChest Few-Shot Classification – Unified Entry Point
========================================================
Usage:
    python main.py --mode baseline          # Run all baseline experiments (E0)
    python main.py --mode contributions     # Run all contribution experiments (E1–E6)
    python main.py --mode all               # Run every experiment sequentially
    python main.py --mode single --exp E3   # Run a single named experiment
    python main.py --list                   # List all available experiments

Author: Generated for MetaChest GFSC research
"""

import argparse
import sys
import time
from pathlib import Path
from configs.experiment_registry import EXPERIMENT_REGISTRY, BASELINE_EXPS, CONTRIBUTION_EXPS
from utils.logger import Logger
from utils.results_table import ResultsTable
from runners.experiment_runner import ExperimentRunner


def parse_args():
    parser = argparse.ArgumentParser(
        description="MetaChest Few-Shot Chest X-Ray Classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--mode", type=str, default="baseline",
        choices=["baseline", "contributions", "all", "single"],
        help="Which set of experiments to run"
    )
    parser.add_argument(
        "--exp", type=str, default=None,
        help="Experiment ID for --mode single (e.g., E0, E1, E3)"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all registered experiments and exit"
    )
    parser.add_argument(
        "--data-root", type=str, default="data/chexpert",
        help="Path to CheXpert dataset root"
    )
    parser.add_argument(
        "--output-dir", type=str, default="results",
        help="Directory to save results and checkpoints"
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cuda", "cpu", "mps"],
        help="Compute device"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Global random seed for reproducibility"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate config and data pipeline without full training"
    )
    return parser.parse_args()


def list_experiments():
    """Print all available experiments in a formatted table."""
    print("\n" + "=" * 70)
    print(f"{'ID':<6} {'Name':<35} {'Type':<15} {'Changes'}")
    print("=" * 70)
    for exp_id, cfg in EXPERIMENT_REGISTRY.items():
        exp_type = "BASELINE" if exp_id in BASELINE_EXPS else "CONTRIBUTION"
        changes = cfg.get("changes", "—")
        print(f"{exp_id:<6} {cfg['name']:<35} {exp_type:<15} {changes}")
    print("=" * 70 + "\n")


def select_experiments(mode: str, exp_id: str | None) -> list[str]:
    """Return list of experiment IDs to run based on CLI mode."""
    if mode == "baseline":
        return BASELINE_EXPS
    elif mode == "contributions":
        return CONTRIBUTION_EXPS
    elif mode == "all":
        return BASELINE_EXPS + CONTRIBUTION_EXPS
    elif mode == "single":
        if exp_id is None:
            print("ERROR: --exp required with --mode single")
            sys.exit(1)
        if exp_id not in EXPERIMENT_REGISTRY:
            print(f"ERROR: Unknown experiment '{exp_id}'. Use --list to see options.")
            sys.exit(1)
        return [exp_id]
    return []


def main():
    args = parse_args()

    if args.list:
        list_experiments()
        sys.exit(0)

    # ------------------------------------------------------------------ setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = Logger(output_dir / "run.log")
    results_table = ResultsTable(output_dir / "results.csv")

    logger.info("=" * 60)
    logger.info("MetaChest Few-Shot Classification – Experiment Suite")
    logger.info(f"Mode        : {args.mode}")
    logger.info(f"Data root   : {args.data_root}")
    logger.info(f"Output dir  : {output_dir}")
    logger.info(f"Device      : {args.device}")
    logger.info(f"Seed        : {args.seed}")
    logger.info(f"Dry run     : {args.dry_run}")
    logger.info("=" * 60)

    # -------------------------------------------------------- experiment list
    exp_ids = select_experiments(args.mode, args.exp)
    logger.info(f"Scheduled experiments: {exp_ids}")

    runner = ExperimentRunner(
        data_root=args.data_root,
        output_dir=output_dir,
        device=args.device,
        seed=args.seed,
        dry_run=args.dry_run,
        logger=logger,
        results_table=results_table,
    )

    total_start = time.time()
    for exp_id in exp_ids:
        cfg = EXPERIMENT_REGISTRY[exp_id]
        logger.info(f"\n{'─'*60}")
        logger.info(f"Starting {exp_id}: {cfg['name']}")
        logger.info(f"{'─'*60}")
        runner.run(exp_id, cfg)

    elapsed = (time.time() - total_start) / 60
    logger.info(f"\n{'='*60}")
    logger.info(f"All experiments complete in {elapsed:.1f} min")
    results_table.print_summary()
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
