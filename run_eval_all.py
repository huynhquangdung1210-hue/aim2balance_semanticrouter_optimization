
#!/usr/bin/env python3
"""
run_eval_all.py

Bulk evaluation runner. Evaluates one or more models across one or all
config files, using pre-computed caches from cache_embeddings.py.

Usage examples:
    # One model, all configs in ./configs/
    python run_eval_all.py --model qwen --configs all --configs-dir ./configs

    # One model, specific config
    python run_eval_all.py --model bge_local --configs config_v1.yaml --configs-dir ./configs

    # Multiple models, all configs
    python run_eval_all.py --model qwen bge bge_local --configs all --configs-dir ./configs

    # With threshold override and sample limit
    python run_eval_all.py --model qwen --configs all --configs-dir ./configs --threshold 0.3 --max-samples 500
"""

import argparse
import logging
import sys
import traceback
from pathlib import Path

from eval_router import RouterEvaluator, VALID_MODEL_KEYS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_models(model_args: list[str]) -> list[str]:
    """Expand 'all' to every valid model key, else validate each given key."""
    if model_args == ['all']:
        return list(VALID_MODEL_KEYS)
    unknown = [m for m in model_args if m not in VALID_MODEL_KEYS]
    if unknown:
        logger.error(f"Unknown model key(s): {unknown}. Valid: {VALID_MODEL_KEYS}")
        sys.exit(1)
    return model_args


def resolve_configs(configs_arg: str, configs_dir: str) -> list[Path]:
    """
    'all'         → every *.yaml / *.yml in configs_dir, sorted
    <filename>    → that specific file inside configs_dir
    """
    dir_path = Path(configs_dir)
    if not dir_path.is_dir():
        logger.error(f"Configs directory not found: {dir_path}")
        sys.exit(1)

    if configs_arg == 'all':
        files = sorted(dir_path.glob('*.yaml')) + sorted(dir_path.glob('*.yml'))
        if not files:
            logger.error(f"No YAML files found in: {dir_path}")
            sys.exit(1)
        logger.info(f"Found {len(files)} config file(s) in {dir_path}:")
        for f in files:
            logger.info(f"  • {f.name}")
        return files

    target = dir_path / configs_arg
    if not target.exists():
        logger.error(f"Config file not found: {target}")
        sys.exit(1)
    return [target]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all(
    models: list[str],
    config_files: list[Path],
    benchmark_dir: str,
    cache_dir: str,
    results_dir: str,
    threshold: float | None,
    max_samples: int | None,
):
    total = len(models) * len(config_files)
    done = 0
    failed: list[str] = []

    logger.info("\n" + "━" * 70)
    logger.info(f"EVALUATION RUN — {len(models)} model(s) × {len(config_files)} config(s) = {total} job(s)")
    logger.info("━" * 70)

    for config_path in config_files:
        for model_key in models:
            done += 1
            job_label = f"[{done}/{total}] model={model_key}  config={config_path.name}"
            logger.info("\n" + "=" * 70)
            logger.info(job_label)
            logger.info("=" * 70)

            try:
                evaluator = RouterEvaluator(
                    config_path=str(config_path),
                    model_key=model_key,
                    benchmark_dir=benchmark_dir,
                    cache_root=cache_dir,
                    results_root=results_dir,
                    threshold=threshold,
                )
                evaluator.evaluate(max_samples=max_samples)
                evaluator.save_results()

            except FileNotFoundError as e:
                # Missing cache — informative error, keep going
                logger.error(f"✗ SKIPPED — cache not found: {e}")
                failed.append(f"{model_key} / {config_path.name}  (missing cache)")
            except Exception as e:
                logger.error(f"✗ FAILED — {job_label}: {e}")
                traceback.print_exc()
                failed.append(f"{model_key} / {config_path.name}  ({type(e).__name__}: {e})")

    # ── Final report ──────────────────────────────────────────────────────
    succeeded = total - len(failed)
    logger.info("\n" + "=" * 70)
    logger.info(f"COMPLETE — {succeeded}/{total} jobs succeeded")
    if failed:
        logger.warning(f"  {len(failed)} job(s) failed or were skipped:")
        for f in failed:
            logger.warning(f"    • {f}")
    logger.info("=" * 70)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Bulk evaluation runner for LiteLLM AutoRouter.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        '--model', nargs='+', required=True,
        metavar='MODEL',
        help=(
            f"Model key(s) to evaluate, or 'all' for every model. "
            f"Available: {', '.join(VALID_MODEL_KEYS)}"
        )
    )
    parser.add_argument(
        '--configs', default='all',
        metavar='FILENAME_OR_all',
        help=(
            "Config file to evaluate against, or 'all' to scan every "
            "*.yaml/*.yml in --configs-dir. (default: all)"
        )
    )
    parser.add_argument(
        '--configs-dir', default='configs',
        metavar='DIR',
        help='Directory containing config YAML files (default: configs/)'
    )
    parser.add_argument(
        '--benchmark-dir', default='benchmarks',
        metavar='DIR',
        help='Directory containing per-route benchmark JSONL files (default: benchmarks/)'
    )
    parser.add_argument(
        '--cache-dir', default='cache',
        metavar='DIR',
        help='Root cache directory from cache_embeddings.py (default: cache/)'
    )
    parser.add_argument(
        '--results-dir', default='results',
        metavar='DIR',
        help='Root results directory; outputs go to <results-dir>/<model>/<config>/ (default: results/)'
    )
    parser.add_argument(
        '--threshold', type=float, default=None,
        metavar='FLOAT',
        help='Override all route similarity thresholds (0.0–1.0)'
    )
    parser.add_argument(
        '--max-samples', type=int, default=None,
        metavar='N',
        help='Limit samples per evaluation job (useful for quick smoke tests)'
    )

    args = parser.parse_args()

    models = resolve_models(args.model)
    config_files = resolve_configs(args.configs, args.configs_dir)

    logger.info(f"Models    : {models}")
    logger.info(f"Configs   : {[f.name for f in config_files]}")
    logger.info(f"Benchmarks: {args.benchmark_dir}")
    logger.info(f"Cache     : {args.cache_dir}")
    logger.info(f"Results   : {args.results_dir}/<model>/<config>/")
    if args.threshold is not None:
        logger.info(f"Threshold : {args.threshold} (override)")
    if args.max_samples is not None:
        logger.info(f"Max samples per job: {args.max_samples}")

    run_all(
        models=models,
        config_files=config_files,
        benchmark_dir=args.benchmark_dir,
        cache_dir=args.cache_dir,
        results_dir=args.results_dir,
        threshold=args.threshold,
        max_samples=args.max_samples,
    )


if __name__ == '__main__':
    main()
