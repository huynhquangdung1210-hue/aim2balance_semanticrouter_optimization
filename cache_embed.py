"""
Cache utterance embeddings and benchmark embeddings for API and local models.
Generates embeddings for route utterances in a config YAML and for benchmark
JSONL files in a directory, then saves them under cache/<model_key>/.

ASYNC VERSION: Uses asyncio for much faster processing.
"""

import asyncio
import os
import sys
import yaml
import numpy as np
import litellm
from pathlib import Path
from typing import List, Dict
import logging
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Expected benchmark route files (stems)
BENCHMARK_ROUTES = [
    'creative_writing',
    'agent_tools',
    'deep_eng',
    'general_chat',
    'logic_sci',
]

# Model configurations
MODELS = {
    'bge': {
        'name': 'hf-BAAI/bge-multilingual-gemma2',
        'api_path': 'hf-BAAI/bge-multilingual-gemma2',
        'instruction': 'Represent this sentence for semantic search:',
        'use_instruction': True,
        'is_local': False
    },
    'qwen': {
        'name': 'hf-Qwen/Qwen3-Embedding-8B',
        'api_path': 'hf-Qwen/Qwen3-Embedding-8B',
        'instruction': '',
        'use_instruction': False,
        'is_local': False
    },
    'bge_icl': {
        'name': 'bge-en-icl',
        'api_path': 'bge-en-icl',
        'instruction': 'Represent this sentence for semantic search:',
        'use_instruction': True,
        'is_local': False
    },
    'mistral': {
        'name': 'e5_mistral_7b_instruct',
        'api_path': 'e5_mistral_7b_instruct',
        'instruction': '',
        'use_instruction': False,
        'is_local': False
    },
    'mpnet': {
        'name': 'sentence-transformers/all-mpnet-base-v2',
        'hf_model': 'sentence-transformers/all-mpnet-base-v2',
        'instruction': '',
        'use_instruction': False,
        'is_local': True
    },
    'roberta': {
        'name': 'sentence-transformers/all-roberta-large-v1',
        'hf_model': 'sentence-transformers/all-roberta-large-v1',
        'instruction': '',
        'use_instruction': False,
        'is_local': True
    },
    'bge_local': {
        'name': 'BAAI/bge-base-en-v1.5',
        'hf_model': 'BAAI/bge-base-en-v1.5',
        'instruction': 'Represent this sentence for semantic search:',
        'use_instruction': True,
        'is_local': True
    }
}


# ---------------------------------------------------------------------------
# Config / benchmark loaders
# ---------------------------------------------------------------------------

def load_utterances_from_config(config_path: str) -> Dict[str, List[str]]:
    """Extract all utterances per route from a config YAML file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    router_model = None
    for model in config.get('model_list', []):
        if 'auto_router' in model.get('litellm_params', {}).get('model', '').lower():
            router_model = model
            break

    if not router_model:
        raise ValueError("No auto_router model found in config")

    router_config_str = router_model['litellm_params']['auto_router_config']
    router_config = eval(router_config_str)  # NOTE: use ast.literal_eval if config is untrusted

    utterances_by_route = {}
    for route in router_config['routes']:
        utterances_by_route[route['use_case']] = route['utterances']

    return utterances_by_route


def load_benchmarks_from_dir(benchmarks_dir: str) -> Dict[str, List[str]]:
    """
    Load benchmark texts from a directory containing exactly these JSONL files:
        creative_writing.jsonl, agent_tools.jsonl, deep_end.jsonl,
        general_chat.jsonl, logic_sci.jsonl
    Returns {route_stem: [texts]}.
    """
    import json

    dir_path = Path(benchmarks_dir)
    route_texts: Dict[str, List[str]] = {}

    for stem in BENCHMARK_ROUTES:
        file_path = dir_path / f"{stem}.jsonl"
        if not file_path.exists():
            raise FileNotFoundError(f"Expected benchmark file not found: {file_path}")

        texts = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if 'prompt' in obj:
                    texts.append(obj['prompt'])
                elif 'text' in obj:
                    texts.append(obj['text'])
                else:
                    raise ValueError(f"No 'prompt' or 'text' field found in {file_path}")
        route_texts[stem] = texts
        logger.info(f"  Loaded {len(texts)} texts from {file_path.name}")

    return route_texts


# ---------------------------------------------------------------------------
# Core encoding
# ---------------------------------------------------------------------------

async def encode_with_litellm_async(
    texts: List[str],
    model_config: Dict,
    api_key: str,
    batch_size: int = 16,
    concurrency: int = 3,
    api_base: str = None
) -> np.ndarray:
    """Encode texts using LiteLLM asynchronously with batching and rate limiting.
    Supports both API and local HuggingFace models. Always returns L2-normalized float32."""

    # Apply instruction prefix if needed
    if model_config.get('use_instruction', False):
        texts = [f"{model_config['instruction']} {text}" for text in texts]

    # ------------------------------------------------------------------
    # Local path — SentenceTransformer
    # ------------------------------------------------------------------
    if model_config.get('is_local', False):
        logger.info(f"Encoding {len(texts)} texts with local model {model_config['name']}...")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_config['hf_model'])
        # encode with internal normalization for numerical stability, then re-normalize in numpy
        raw = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=False,   # we normalize uniformly below
        )
        embeddings = np.array(raw, dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)
        return embeddings

    # ------------------------------------------------------------------
    # API path — async batched requests
    # ------------------------------------------------------------------
    logger.info(
        f"Encoding {len(texts)} texts with {model_config['name']} "
        f"(async, batch_size={batch_size}, concurrency={concurrency})..."
    )

    batches = [(i, texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)]

    semaphore = asyncio.Semaphore(concurrency)
    request_times: List[float] = []
    rate_limit_lock = asyncio.Lock()
    max_rpm = 50
    window_seconds = 60
    request_delay = 2.0

    import openai

    async def encode_batch(batch_idx: int, batch: List[str]) -> tuple[int, np.ndarray]:
        async with semaphore:
            async with rate_limit_lock:
                now = time.time()
                request_times[:] = [t for t in request_times if now - t < window_seconds]
                if len(request_times) >= max_rpm:
                    sleep_time = window_seconds - (now - request_times[0]) + 0.1
                    if sleep_time > 0:
                        await asyncio.sleep(sleep_time)
                        now = time.time()
                        request_times[:] = [t for t in request_times if now - t < window_seconds]
                request_times.append(now)

            await asyncio.sleep(request_delay)

            for attempt in range(3):
                try:
                    client = openai.OpenAI(
                        api_key=api_key,
                        base_url=api_base
                    )
                    response = await asyncio.to_thread(
                        client.embeddings.create,
                        input=batch,
                        model=model_config['api_path'],
                        encoding_format='float'
                    )
                    embeddings = np.array([item.embedding for item in response.data])
                    # L2 normalization
                    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                    embeddings = embeddings / (norms + 1e-8)
                    return batch_idx, embeddings.astype(np.float32)

                except Exception as e:
                    if attempt < 2:
                        wait_time = 5 * (2 ** attempt)
                        logger.warning(
                            f"Batch {batch_idx} failed (attempt {attempt + 1}/3), "
                            f"retrying in {wait_time}s: {e}"
                        )
                        await asyncio.sleep(wait_time)
                    else:
                        logger.error(f"Failed to encode batch {batch_idx}: {e}")
                        raise

    tasks = [encode_batch(idx, batch) for idx, (_, batch) in enumerate(batches)]
    results = await asyncio.gather(*tasks)
    results.sort(key=lambda x: x[0])

    all_embeddings = np.vstack([emb for _, emb in results])
    logger.info(f"  ✓ Encoded {len(all_embeddings)} texts")
    return all_embeddings.astype(np.float32)


# ---------------------------------------------------------------------------
# Cache generators
# ---------------------------------------------------------------------------

def _model_cache_dir(model_key: str, cache_root: str) -> Path:
    """Returns cache/<model_key>/ and ensures it exists."""
    path = Path(cache_root) / model_key
    path.mkdir(parents=True, exist_ok=True)
    return path


async def generate_utterance_cache(model_key: str, config_path: str, cache_root: str):
    """Generate and cache utterance embeddings for a model."""
    model_config = MODELS[model_key]
    api_key = os.getenv('LITELLM_API_KEY')
    api_base = os.getenv('LITELLM_API_BASE')

    if not model_config.get('is_local', False) and not api_key:
        logger.error("LITELLM_API_KEY not set!")
        sys.exit(1)

    logger.info("=" * 70)
    logger.info(f"GENERATING UTTERANCE EMBEDDINGS: {model_config['name']}")
    logger.info("=" * 70)

    logger.info(f"Loading utterances from {config_path}...")
    utterances_by_route = load_utterances_from_config(config_path)
    total = sum(len(v) for v in utterances_by_route.values())
    logger.info(f"Found {len(utterances_by_route)} routes with {total} total utterances")

    route_embeddings: Dict[str, np.ndarray] = {}
    for route_name, utterances in utterances_by_route.items():
        logger.info(f"\nProcessing route: {route_name} ({len(utterances)} utterances)")
        embeddings = await encode_with_litellm_async(
            utterances, model_config, api_key,
            batch_size=32, concurrency=10, api_base=api_base
        )
        route_embeddings[route_name] = embeddings
        logger.info(f"  ✓ Generated {len(embeddings)} embeddings")

    # cache/<model_key>/.utterance_cache_<config_stem>.npz
    config_stem = Path(config_path).stem
    output_dir = _model_cache_dir(model_key, cache_root)
    cache_path = output_dir / f'.utterance_cache_{config_stem}.npz'

    logger.info(f"\nSaving utterance cache to {cache_path}...")
    np.savez_compressed(
        cache_path,
        route_names=np.array(list(route_embeddings.keys()), dtype=object),
        **{f"route_{i}": emb for i, emb in enumerate(route_embeddings.values())}
    )
    logger.info(f"✓ Cached {total} utterance embeddings → {cache_path}")
    logger.info(f"  File size: {cache_path.stat().st_size / 1024:.2f} KB")


async def generate_benchmark_cache(model_key: str, benchmarks_dir: str, cache_root: str):
    """Generate and cache benchmark embeddings from a directory of per-route JSONL files."""
    model_config = MODELS[model_key]
    api_key = os.getenv('LITELLM_API_KEY')
    api_base = os.getenv('LITELLM_API_BASE')

    if not model_config.get('is_local', False) and not api_key:
        logger.error("LITELLM_API_KEY not set!")
        sys.exit(1)

    logger.info("=" * 70)
    logger.info(f"GENERATING BENCHMARK EMBEDDINGS: {model_config['name']}")
    logger.info("=" * 70)

    logger.info(f"Loading benchmarks from directory: {benchmarks_dir}")
    route_texts = load_benchmarks_from_dir(benchmarks_dir)
    total = sum(len(v) for v in route_texts.values())
    logger.info(f"Found {len(route_texts)} routes with {total} total benchmark texts")

    route_embeddings: Dict[str, np.ndarray] = {}
    for route_name, texts in route_texts.items():
        logger.info(f"\nProcessing benchmark route: {route_name} ({len(texts)} texts)")
        embeddings = await encode_with_litellm_async(
            texts, model_config, api_key,
            batch_size=32, concurrency=10, api_base=api_base
        )
        route_embeddings[route_name] = embeddings
        logger.info(f"  ✓ Generated {len(embeddings)} embeddings")

    # cache/<model_key>/.benchmark_cache.npz
    output_dir = _model_cache_dir(model_key, cache_root)
    cache_path = output_dir / '.benchmark_cache.npz'

    logger.info(f"\nSaving benchmark cache to {cache_path}...")
    np.savez_compressed(
        cache_path,
        route_names=np.array(list(route_embeddings.keys()), dtype=object),
        **{f"route_{i}": emb for i, emb in enumerate(route_embeddings.values())}
    )
    logger.info(f"✓ Cached {total} benchmark embeddings → {cache_path}")
    logger.info(f"  File size: {cache_path.stat().st_size / 1024:.2f} KB")


# ---------------------------------------------------------------------------
# Async orchestrators
# ---------------------------------------------------------------------------

async def main_async(args):
    for model_key in args.models:
        try:
            await generate_utterance_cache(model_key, args.config, args.cache_dir)
        except Exception as e:
            logger.error(f"Failed to process {model_key}: {e}")
            import traceback; traceback.print_exc()
    logger.info("\n" + "=" * 70)
    logger.info("COMPLETE")
    logger.info("=" * 70)


async def main_benchmarks_async(args):
    for model_key in args.models:
        try:
            await generate_benchmark_cache(model_key, args.benchmarks, args.cache_dir)
        except Exception as e:
            logger.error(f"Failed to process {model_key}: {e}")
            import traceback; traceback.print_exc()
    logger.info("\n" + "=" * 70)
    logger.info("COMPLETE")
    logger.info("=" * 70)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Cache utterance/benchmark embeddings for API and local models (ASYNC VERSION)'
    )
    parser.add_argument(
        '--models', nargs='+', default=['qwen'],
        choices=list(MODELS.keys()),
        help='Models to generate embeddings for'
    )
    parser.add_argument(
        '--config', default='config.yaml',
        help='Path to config YAML file containing route utterances (utterances mode)'
    )
    parser.add_argument(
        '--benchmarks', default=None,
        help='Path to directory containing per-route benchmark JSONL files (benchmarks mode)'
    )
    parser.add_argument(
        '--cache-type', default='utterances', choices=['utterances', 'benchmarks'],
        help='Type of cache to generate'
    )
    parser.add_argument(
        '--cache-dir', default='cache',
        help='Root cache directory; model subdirectories are created automatically (default: cache/)'
    )

    args = parser.parse_args()

    if args.cache_type == 'benchmarks' and not args.benchmarks:
        parser.error("--benchmarks (directory path) is required when --cache-type=benchmarks")

    if args.cache_type == 'utterances':
        asyncio.run(main_async(args))
    else:
        asyncio.run(main_benchmarks_async(args))


if __name__ == '__main__':
    main()
