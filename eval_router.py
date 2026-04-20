#!/usr/bin/env python3
"""
LiteLLM AutoRouter Evaluation Pipeline
Evaluates router performance on benchmark datasets by simulating routing decisions.
Uses pre-computed caches from cache_embeddings.py exclusively.

Cache layout (from cache_embeddings.py):
    cache/<model_key>/.utterance_cache_<config_stem>.npz
        → route_names, route_0, route_1, ...
    cache/<model_key>/.benchmark_cache.npz
        → route_names, route_0, route_1, ...  (per-route benchmark embeddings)

Output layout:
    results/<model_key>/<config_stem>/
        eval_full.jsonl
        metrics.json
        misclass_<route>.jsonl
        confusion.csv
"""

import csv
import json
import logging
import random
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import yaml
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Must match MODELS keys in cache_embeddings.py
VALID_MODEL_KEYS = [
    'bge', 'qwen', 'bge_icl', 'mistral',
    'mpnet', 'roberta', 'bge_local'
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RouteConfig:
    name: str
    use_case: str
    utterances: List[str]
    description: str
    score_threshold: float


@dataclass
class EvalResult:
    prompt: str
    true_route: str
    pred_route: str
    scores: Dict[str, float]
    true_route_score: float
    benchmark: str
    is_correct: bool
    metadata: Dict = None

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Cache loader
# ---------------------------------------------------------------------------

class EmbeddingCache:
    """
    Loads and exposes utterance + benchmark caches produced by cache_embeddings.py.

    Utterance cache:  cache/<model_key>/.utterance_cache_<config_stem>.npz
    Benchmark cache:  cache/<model_key>/.benchmark_cache.npz
    """

    def __init__(self, model_key: str, config_stem: str, cache_root: str = 'cache'):
        self.model_key = model_key
        self.config_stem = config_stem
        self.cache_dir = Path(cache_root) / model_key

        self.utterance_embeddings: Dict[str, np.ndarray] = {}   # route → (N, D)
        self.benchmark_embeddings: Dict[str, np.ndarray] = {}   # route → (M, D)

        self._load_utterance_cache()
        self._load_benchmark_cache()

    # ── utterance cache ────────────────────────────────────────────────────

    def _load_utterance_cache(self):
        path = self.cache_dir / f'.utterance_cache_{self.config_stem}.npz'
        if not path.exists():
            raise FileNotFoundError(
                f"Utterance cache not found: {path}\n"
                f"Run: python run_cache_all.py --models {self.model_key} "
                f"--configs {self.config_stem}.yaml --configs-dir <dir> --skip-benchmarks"
            )
        logger.info(f"Loading utterance cache: {path}")
        data = np.load(path, allow_pickle=True)
        route_names = data['route_names'].tolist()
        for i, name in enumerate(route_names):
            self.utterance_embeddings[name] = data[f'route_{i}'].astype(np.float32)
        logger.info(f"  ✓ Utterance cache: {len(route_names)} routes")

    # ── benchmark cache ────────────────────────────────────────────────────

    def _load_benchmark_cache(self):
        path = self.cache_dir / '.benchmark_cache.npz'
        if not path.exists():
            raise FileNotFoundError(
                f"Benchmark cache not found: {path}\n"
                f"Run: python run_cache_all.py --models {self.model_key} "
                f"--benchmarks <dir> --skip-utterances"
            )
        logger.info(f"Loading benchmark cache: {path}")
        data = np.load(path, allow_pickle=True)
        route_names = data['route_names'].tolist()
        for i, name in enumerate(route_names):
            self.benchmark_embeddings[name] = data[f'route_{i}'].astype(np.float32)
        total = sum(v.shape[0] for v in self.benchmark_embeddings.values())
        logger.info(f"  ✓ Benchmark cache: {len(route_names)} routes, {total} total embeddings")


# ---------------------------------------------------------------------------
# Router simulator (cache-only)
# ---------------------------------------------------------------------------

class AutoRouterSimulator:
    """
    Replicates LiteLLM AutoRouter decision logic using only pre-computed caches.
    No model is loaded at runtime.
    """

    DEFAULT_ROUTE = "General Chat"

    def __init__(
        self,
        config_path: str,
        model_key: str,
        cache_root: str = 'cache',
        threshold_override: Optional[float] = None,
    ):
        self.config_path = Path(config_path)
        self.model_key = model_key
        self.threshold_override = threshold_override
        self.config_stem = self.config_path.stem

        # Load YAML config
        with open(self.config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.routes: Dict[str, RouteConfig] = self._parse_router_config()

        # Load caches
        self.cache = EmbeddingCache(model_key, self.config_stem, cache_root)

        # Validate routes in utterance cache match config routes
        config_routes = set(self.routes.keys())
        cached_routes = set(self.cache.utterance_embeddings.keys())
        if config_routes != cached_routes:
            logger.warning(
                f"Route mismatch — config has {config_routes}, "
                f"utterance cache has {cached_routes}"
            )

    def _parse_router_config(self) -> Dict[str, RouteConfig]:
        """Parse routes from config YAML."""
        router_model = next(
            (m for m in self.config['model_list']
             if m.get('model_name') == 'A2B-SmartRouter'),
            None
        )
        if not router_model:
            raise ValueError("A2B-SmartRouter not found in config.yaml")

        router_config_str = router_model['litellm_params']['auto_router_config']
        router_config = json.loads(router_config_str)

        routes = {}
        for rd in router_config['routes']:
            routes[rd['use_case']] = RouteConfig(
                name=rd['name'],
                use_case=rd['use_case'],
                utterances=rd['utterances'],
                description=rd['description'],
                score_threshold=rd['score_threshold'],
            )

        logger.info(f"Parsed {len(routes)} routes from config")
        return routes

    def route(self, prompt_embed: np.ndarray) -> Tuple[str, Dict[str, float]]:
        """
        Route a pre-computed prompt embedding.

        Args:
            prompt_embed: shape (1, D) or (D,) — L2-normalized float32

        Returns:
            (selected_route_name, {route: max_cosine_score})
        """
        if prompt_embed.ndim == 1:
            prompt_embed = prompt_embed.reshape(1, -1)

        scores: Dict[str, float] = {}
        for use_case, utt_embeddings in self.cache.utterance_embeddings.items():
            sims = cosine_similarity(prompt_embed, utt_embeddings)[0]
            scores[use_case] = float(np.max(sims))

        def threshold(use_case: str) -> float:
            if self.threshold_override is not None:
                return self.threshold_override
            return self.routes[use_case].score_threshold

        matching = [uc for uc, sc in scores.items() if sc >= threshold(uc)]

        selected = (
            max(matching, key=lambda uc: scores[uc])
            if matching
            else self.DEFAULT_ROUTE
        )
        return selected, scores


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class RouterEvaluator:
    """
    Evaluates router accuracy using cached benchmark embeddings.
    Results are saved under results/<model_key>/<config_stem>/.
    """

    def __init__(
        self,
        config_path: str,
        model_key: str,
        benchmark_dir: str = 'benchmarks',
        cache_root: str = 'cache',
        results_root: str = 'results',
        threshold: Optional[float] = None,
    ):
        self.model_key = model_key
        self.config_stem = Path(config_path).stem
        self.benchmark_dir = Path(benchmark_dir)
        self.threshold = threshold

        # Output dir: results/<model_key>/<config_stem>/
        self.output_dir = Path(results_root) / model_key / self.config_stem
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Results will be saved to: {self.output_dir}")

        self.router = AutoRouterSimulator(
            config_path=config_path,
            model_key=model_key,
            cache_root=cache_root,
            threshold_override=threshold,
        )

        self.results: List[EvalResult] = []

    # ── benchmark loading ──────────────────────────────────────────────────

    def _load_benchmark_samples(self) -> List[Dict]:
        """
        Load benchmark samples from the 5 per-route JSONL files.
        Reads 'input' or 'text' field as the prompt; derives true_route from filename stem.
        Skips lines with empty prompts.
        """
        # Map benchmark route stem → config route use_case name
        # The benchmark cache uses filename stems as route names; we match them to
        # config route names case-insensitively by checking if the stem appears in use_case.
        stem_to_route = self._build_stem_to_route_map()

        samples = []
        skipped = 0

        for stem, route_name in stem_to_route.items():
            file_path = self.benchmark_dir / f'{stem}.jsonl'
            if not file_path.exists():
                logger.warning(f"Benchmark file not found, skipping: {file_path}")
                continue

            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    prompt = obj.get('input') or obj.get('text') or obj.get('prompt', '')
                    if not prompt.strip():
                        skipped += 1
                        continue
                    samples.append({
                        'prompt': prompt,
                        'true_route': route_name,
                        'benchmark': stem,
                        'metadata': {k: v for k, v in obj.items()
                                     if k not in ('input', 'text', 'prompt')},
                    })

        logger.info(f"Loaded {len(samples)} samples across {len(stem_to_route)} routes "
                    f"(skipped {skipped} empty)")
        return samples

    def _build_stem_to_route_map(self) -> Dict[str, str]:
        """
        Map benchmark file stems to config route use_case names.
        Matches by checking if any word in the stem appears in the use_case (case-insensitive).
        Falls back to exact stem if no match found.
        Also validates against benchmark cache route names.
        """
        cache_route_names = list(self.router.cache.benchmark_embeddings.keys())
        config_route_names = list(self.router.routes.keys())

        # Prefer to use the exact route names stored in the benchmark cache
        # (these were set to the file stems in cache_embeddings.py)
        stem_to_route: Dict[str, str] = {}
        for stem in cache_route_names:
            # Find matching config route (fuzzy: stem words appear in use_case)
            stem_words = stem.lower().replace('_', ' ').split()
            matched = next(
                (r for r in config_route_names
                 if any(w in r.lower() for w in stem_words)),
                None
            )
            stem_to_route[stem] = matched if matched else stem
            if not matched:
                logger.warning(
                    f"Could not map benchmark stem '{stem}' to any config route. "
                    f"Using stem as-is. Config routes: {config_route_names}"
                )

        return stem_to_route

    # ── evaluation ─────────────────────────────────────────────────────────

    def evaluate(self, max_samples: Optional[int] = None):
        """Run evaluation using cached benchmark embeddings."""
        samples = self._load_benchmark_samples()

        if max_samples:
            samples = random.sample(samples, min(max_samples, len(samples)))
            logger.info(f"Limiting to {len(samples)} samples")

        # Build a flat index into per-route benchmark embeddings.
        # We need to match each sample to its position within its route's embedding array.
        route_counters: Dict[str, int] = defaultdict(int)
        # Validate we have embeddings for all routes present in samples
        stems_present = set(s['benchmark'] for s in samples)
        missing = stems_present - set(self.router.cache.benchmark_embeddings.keys())
        if missing:
            raise RuntimeError(
                f"No benchmark embeddings cached for route(s): {missing}. "
                f"Re-run cache generation."
            )

        logger.info("Starting evaluation...")

        for sample in tqdm(samples, desc="Evaluating"):
            benchmark_stem = sample['benchmark']
            idx = route_counters[benchmark_stem]
            route_counters[benchmark_stem] += 1

            prompt_embed = self.router.cache.benchmark_embeddings[benchmark_stem][idx:idx+1]
            pred_route, scores = self.router.route(prompt_embed)

            true_route = sample['true_route']
            result = EvalResult(
                prompt=sample['prompt'],
                true_route=true_route,
                pred_route=pred_route,
                scores=scores,
                true_route_score=scores.get(true_route, 0.0),
                benchmark=benchmark_stem,
                is_correct=(pred_route == true_route),
                metadata=sample.get('metadata', {}),
            )
            self.results.append(result)

        logger.info(f"Evaluation complete: {len(self.results)} samples")

    # ── metrics ────────────────────────────────────────────────────────────

    def calculate_metrics(self) -> Dict:
        if not self.results:
            logger.warning("No results to calculate metrics from")
            return {}

        y_true = [r.true_route for r in self.results]
        y_pred = [r.pred_route for r in self.results]

        overall_acc = accuracy_score(y_true, y_pred)

        route_metrics = {}
        for route in set(y_true):
            route_results = [r for r in self.results if r.true_route == route]
            correct = sum(r.is_correct for r in route_results)
            route_metrics[route] = {
                'accuracy': correct / len(route_results),
                'total_samples': len(route_results),
                'correct': correct,
            }

        benchmark_metrics = {}
        for bm in set(r.benchmark for r in self.results):
            bm_results = [r for r in self.results if r.benchmark == bm]
            correct = sum(r.is_correct for r in bm_results)
            benchmark_metrics[bm] = {
                'accuracy': correct / len(bm_results),
                'total_samples': len(bm_results),
                'correct': correct,
            }

        labels = sorted(set(y_true))
        conf_matrix = confusion_matrix(y_true, y_pred, labels=labels)
        class_report = classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        )

        misclassified = [r for r in self.results if not r.is_correct]
        top_misclass = sorted(
            misclassified,
            key=lambda r: max(r.scores.values()) - r.scores.get(r.true_route, 0),
            reverse=True
        )[:100]

        return {
            'model_key': self.model_key,
            'config': self.config_stem,
            'threshold_override': self.threshold,
            'overall_accuracy': overall_acc,
            'total_samples': len(self.results),
            'correct_predictions': sum(r.is_correct for r in self.results),
            'route_metrics': route_metrics,
            'benchmark_metrics': benchmark_metrics,
            'confusion_matrix': conf_matrix.tolist(),
            'confusion_matrix_labels': labels,
            'classification_report': class_report,
            'top_misclassifications_count': len(top_misclass),
        }

    def analyze_misclassifications(self) -> Dict[str, List[Dict]]:
        misclass_by_route: Dict[str, List[Dict]] = defaultdict(list)

        for result in self.results:
            if result.is_correct:
                continue

            true_score = result.scores.get(result.true_route, 0.0)
            pred_score = result.scores.get(result.pred_route, 0.0)

            true_threshold = (
                self.threshold
                if self.threshold is not None
                else self.router.routes[result.true_route].score_threshold
            )

            if true_score < true_threshold:
                rationale = 'low_score'
            elif sum(1 for s in result.scores.values() if s >= 0.25) > 1:
                rationale = 'multi_high'
            else:
                rationale = 'wrong_intent'

            misclass_by_route[result.true_route].append({
                'prompt': result.prompt[:200],
                'true_route': result.true_route,
                'pred_route': result.pred_route,
                'true_score': true_score,
                'pred_score': pred_score,
                'all_scores': result.scores,
                'rationale': rationale,
                'benchmark': result.benchmark,
            })

        return dict(misclass_by_route)

    # ── saving ─────────────────────────────────────────────────────────────

    def save_results(self):
        """Save all outputs to results/<model_key>/<config_stem>/."""
        logger.info(f"Saving results to {self.output_dir}")

        # eval_full.jsonl
        results_file = self.output_dir / 'eval_full.jsonl'
        with open(results_file, 'w', encoding='utf-8') as f:
            for result in self.results:
                f.write(json.dumps(result.to_dict(), ensure_ascii=False) + '\n')
        logger.info(f"  Saved: {results_file.name} ({len(self.results)} lines)")

        # metrics.json
        metrics = self.calculate_metrics()
        metrics_file = self.output_dir / 'metrics.json'
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        logger.info(f"  Saved: {metrics_file.name}")

        # misclass_<route>.jsonl
        for route, items in self.analyze_misclassifications().items():
            route_safe = route.replace(' & ', '_').replace(' ', '_').lower()
            mc_file = self.output_dir / f'misclass_{route_safe}.jsonl'
            with open(mc_file, 'w', encoding='utf-8') as f:
                for item in items:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            logger.info(f"  Saved: {mc_file.name} ({len(items)} misclassifications)")

        # confusion.csv
        conf_matrix = np.array(metrics['confusion_matrix'])
        labels = metrics['confusion_matrix_labels']
        confusion_csv = self.output_dir / 'confusion.csv'
        with open(confusion_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([''] + labels)
            for i, label in enumerate(labels):
                writer.writerow([label] + conf_matrix[i].tolist())
        logger.info(f"  Saved: {confusion_csv.name}")

        self._print_summary(metrics)

    def _print_summary(self, metrics: Dict):
        print("\n" + "=" * 70)
        print(f"EVALUATION SUMMARY  —  model: {self.model_key}  |  config: {self.config_stem}")
        print("=" * 70)
        print(f"Overall Accuracy : {metrics['overall_accuracy']:.2%}")
        print(f"Total Samples    : {metrics['total_samples']}")
        print(f"Correct          : {metrics['correct_predictions']}")
        print(f"Incorrect        : {metrics['total_samples'] - metrics['correct_predictions']}")
        if self.threshold is not None:
            print(f"Threshold override: {self.threshold}")

        print("\n" + "-" * 70)
        print("PER-ROUTE ACCURACY")
        print("-" * 70)
        for route, rm in sorted(metrics['route_metrics'].items()):
            print(f"  {route:30} {rm['accuracy']:6.2%}  ({rm['correct']}/{rm['total_samples']})")

        print("\n" + "-" * 70)
        print("PER-BENCHMARK ACCURACY")
        print("-" * 70)
        for bm, bm_metrics in sorted(metrics['benchmark_metrics'].items()):
            print(f"  {bm:30} {bm_metrics['accuracy']:6.2%}  ({bm_metrics['total_samples']} samples)")

        print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Evaluate LiteLLM AutoRouter using pre-computed embedding caches.'
    )
    parser.add_argument(
        '--model', required=True,
        choices=VALID_MODEL_KEYS,
        help=f'Model key to evaluate. One of: {", ".join(VALID_MODEL_KEYS)}'
    )
    parser.add_argument(
        '--config', required=True,
        help='Path to the config YAML file (e.g. configs/config_v1.yaml)'
    )
    parser.add_argument(
        '--benchmark-dir', default='benchmarks',
        help='Directory containing per-route benchmark JSONL files (default: benchmarks/)'
    )
    parser.add_argument(
        '--cache-dir', default='cache',
        help='Root cache directory produced by cache_embeddings.py (default: cache/)'
    )
    parser.add_argument(
        '--results-dir', default='results',
        help='Root results directory; outputs go to <results-dir>/<model>/<config>/ (default: results/)'
    )
    parser.add_argument(
        '--threshold', type=float, default=None,
        help='Override all route similarity thresholds (0.0–1.0)'
    )
    parser.add_argument(
        '--max-samples', type=int, default=None,
        help='Limit number of samples to evaluate (useful for quick testing)'
    )

    args = parser.parse_args()

    if args.threshold is not None:
        logger.info(f"Threshold override: {args.threshold}")

    evaluator = RouterEvaluator(
        config_path=args.config,
        model_key=args.model,
        benchmark_dir=args.benchmark_dir,
        cache_root=args.cache_dir,
        results_root=args.results_dir,
        threshold=args.threshold,
    )

    evaluator.evaluate(max_samples=args.max_samples)
    evaluator.save_results()

    logger.info("Done.")


if __name__ == '__main__':
    main()
