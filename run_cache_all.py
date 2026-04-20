#!/usr/bin/env python3
"""
run_cache_all.py

Terminal script to generate all utterance + benchmark cache embeddings
for a list of models, a benchmarks directory, and a configs directory.

Usage examples:
    # All models, all configs in ./configs/, benchmarks in ./benchmarks/
    python run_cache_all.py --models all --benchmarks ./benchmarks --configs all --configs-dir ./configs

    # Specific models and a single config file
    python run_cache_all.py --models qwen bge --benchmarks ./benchmarks --configs my_config.yaml --configs-dir ./configs

    # Only utterances, skip benchmarks
    python run_cache_all.py --models all --configs all --configs-dir ./configs --skip-benchmarks

    # Only benchmarks, skip utterances
    python run_cache_all.py --models all --benchmarks ./benchmarks --skip-utterances

    # Force re-run even if cache files already exist
    python run_cache_all.py --models all --benchmarks ./benchmarks --configs all --configs-dir ./configs --force
"""

import asyncio
import argparse
import logging
import sys
import traceback
from pathlib import Path

from cache_embed import (
    MODELS,
    BENCHMARK_ROUTES,
    generate_utterance_cache,
    generate_benchmark_cache,
    logger,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def resolve_models(model_args: list[str]) -> list[str]:
    """Expand 'all' to every key in MODELS, else validate each given key."""
    if model_args == ['all']:
        return list(MODELS.keys())
    unknown = [m for m in model_args if m not in MODELS]
    if unknown:
        logger.error(f"Unknown model key(s): {unknown}. Valid: {list(MODELS.keys())}")
        sys.exit(1)
    return model_args


def resolve_configs(configs_arg: str, configs_dir: str) -> list[Path]:
    """
    If configs_arg == 'all', scan configs_dir for all *.yaml / *.yml files.
    Otherwise treat configs_arg as a filename to look for inside configs_dir.
    """
    dir_path = Path(configs_dir)
    if not dir_path.is_dir():
        logger.error(f"Configs directory not found: {dir_path}")
        sys.exit(1)

    if configs_arg == 'all':
        files = sorted(dir_path.glob('*.yaml')) + sorted(dir_path.glob('*.yml'))
        if not files:
            logger.error(f"No YAML files found in configs directory: {dir_path}")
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


def validate_benchmarks_dir(benchmarks_dir: str) -> Path:
    dir_path = Path(benchmarks_dir)
    if not dir_path.is_dir():
        logger.error(f"Benchmarks directory not found: {dir_path}")
        sys.exit(1)
    missing = [r for r in BENCHMARK_ROUTES if not (dir_path / f"{r}.jsonl").exists()]
    if missing:
        logger.error(f"Missing benchmark JSONL files in {dir_path}: {missing}")
        sys.exit(1)
    return dir_path


# ---------------------------------------------------------------------------
# NPZ-level cache checks
# ---------------------------------------------------------------------------


def utterance_npz_exists(cache_dir: str, model_key: str, config_path: Path) -> bool:
    """
    Check whether the .npz file that generate_utterance_cache() would write
    already exists and is non-empty.

    Expected path:
        <cache_dir>/<model_key>/.utterance_cache_<config_stem>.npz
    """
    npz_path = Path(cache_dir) / model_key / f".utterance_cache_{config_path.stem}.npz"
    print(f"Checking for existing utterance cache: {npz_path}")
    exists = npz_path.exists() and npz_path.stat().st_size > 0
    if exists:
        logger.info(
            f"  ⏭  [utterance] SKIP model={model_key!r} config={config_path.name} "
            f"— cache file already exists: {npz_path}"
        )
    return exists


def benchmark_npz_exists(cache_dir: str, model_key: str) -> bool:
    """
    Check whether the benchmark .npz file for this model already exists
    and is non-empty.

    Expected path:
        <cache_dir>/<model_key>/benchmarks_cache.npz
    """
    npz_path = Path(cache_dir) / model_key / ".benchmarks_cache.npz"
    exists = npz_path.exists() and npz_path.stat().st_size > 0
    if exists:
        logger.info(
            f"  ⏭  [benchmark] SKIP model={model_key!r} "
            f"— cache file already exists: {npz_path}"
        )
    return exists


# ---------------------------------------------------------------------------
# Async orchestrator
# ---------------------------------------------------------------------------


async def run_all(
    models: list[str],
    config_files: list[Path] | None,
    benchmarks_dir: Path | None,
    cache_dir: str,
    skip_utterances: bool,
    skip_benchmarks: bool,
    force: bool,
):
    total_tasks = 0
    failed_tasks = 0
    skipped_tasks = 0

    # ── Utterance caches ──────────────────────────────────────────────────
    if not skip_utterances and config_files:
        logger.info("\n" + "━" * 70)
        logger.info(
            f"UTTERANCE EMBEDDINGS — {len(models)} model(s) × {len(config_files)} config(s)"
        )
        logger.info("━" * 70)

        for config_path in config_files:
            for model_key in models:
                total_tasks += 1

                if not force and utterance_npz_exists(cache_dir, model_key, config_path):
                    skipped_tasks += 1
                    continue

                logger.info(f"\n[utterance] model={model_key}  config={config_path.name}")
                try:
                    await generate_utterance_cache(model_key, str(config_path), cache_dir)
                except Exception as e:
                    failed_tasks += 1
                    logger.error(
                        f"✗ FAILED [utterance] model={model_key} "
                        f"config={config_path.name}: {e}"
                    )
                    traceback.print_exc()

    # ── Benchmark caches ──────────────────────────────────────────────────
    if not skip_benchmarks and benchmarks_dir:
        logger.info("\n" + "━" * 70)
        logger.info(f"BENCHMARK EMBEDDINGS — {len(models)} model(s)")
        logger.info("━" * 70)

        for model_key in models:
            total_tasks += 1

            if not force and benchmark_npz_exists(cache_dir, model_key):
                skipped_tasks += 1
                continue

            logger.info(f"\n[benchmark] model={model_key}  dir={benchmarks_dir}")
            try:
                await generate_benchmark_cache(model_key, str(benchmarks_dir), cache_dir)
            except Exception as e:
                failed_tasks += 1
                logger.error(f"✗ FAILED [benchmark] model={model_key}: {e}")
                traceback.print_exc()

    # ── Final report ──────────────────────────────────────────────────────
    ran_tasks = total_tasks - skipped_tasks
    logger.info("\n" + "=" * 70)
    logger.info(
        f"COMPLETE — {ran_tasks - failed_tasks}/{ran_tasks} tasks succeeded"
        + (f"  ({skipped_tasks} skipped — .npz already cached)" if skipped_tasks else "")
    )
    if failed_tasks:
        logger.warning(f"  {failed_tasks} task(s) failed — check logs above")
    logger.info("=" * 70)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate all utterance + benchmark cache embeddings.\n"
            "Wraps cache_embeddings.py for bulk runs across models and configs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        '--models', nargs='+', default=['all'],
        metavar='MODEL',
        help=(
            f"Model key(s) to run, or 'all' to run every model. "
            f"Available: {', '.join(MODELS.keys())} (default: all)"
        )
    )
    parser.add_argument(
        '--configs', default='all',
        metavar='FILENAME_OR_all',
        help=(
            "Config file to use for utterance embeddings. "
            "Pass 'all' to scan every *.yaml/*.yml in --configs-dir, "
            "or pass a specific filename (e.g. config_v2.yaml). "
            "(default: all)"
        )
    )
    parser.add_argument(
        '--configs-dir', default='configs',
        metavar='DIR',
        help="Directory that contains config YAML files (default: configs/)"
    )
    parser.add_argument(
        '--benchmarks', default=None,
        metavar='DIR',
        help=(
            "Directory containing the 5 benchmark JSONL files: "
            + ', '.join(f'{r}.jsonl' for r in BENCHMARK_ROUTES)
        )
    )
    parser.add_argument(
        '--cache-dir', default='cache',
        metavar='DIR',
        help="Root cache directory; model subdirs created automatically (default: cache/)"
    )
    parser.add_argument(
        '--skip-utterances', action='store_true',
        help="Skip utterance embedding generation"
    )
    parser.add_argument(
        '--skip-benchmarks', action='store_true',
        help="Skip benchmark embedding generation"
    )
    parser.add_argument(
        '--force', action='store_true',
        help=(
            "Force re-generation of embeddings even if the .npz files "
            "already exist (overrides the default skip behaviour)"
        )
    )

    args = parser.parse_args()

    # ── Validate / resolve inputs ─────────────────────────────────────────
    models = resolve_models(args.models)
    logger.info(f"Models selected: {models}")

    config_files = None
    if not args.skip_utterances:
        config_files = resolve_configs(args.configs, args.configs_dir)

    benchmarks_dir = None
    if not args.skip_benchmarks:
        if args.benchmarks is None:
            logger.error("--benchmarks DIR is required unless --skip-benchmarks is set")
            sys.exit(1)
        benchmarks_dir = validate_benchmarks_dir(args.benchmarks)

    asyncio.run(run_all(
        models=models,
        config_files=config_files,
        benchmarks_dir=benchmarks_dir,
        cache_dir=args.cache_dir,
        skip_utterances=args.skip_utterances,
        skip_benchmarks=args.skip_benchmarks,
        force=args.force,
    ))


if __name__ == '__main__':
    main()
