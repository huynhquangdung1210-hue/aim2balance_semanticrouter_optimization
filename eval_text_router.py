#!/usr/bin/env python3
"""
Text Model Router Evaluation
Evaluates text model performance in routing requests to appropriate models.
Uses the user's LiteLLM backend with provided models.
"""

import asyncio
import json
import logging
import os
import random
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import litellm
import yaml
from dotenv import load_dotenv
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tqdm import tqdm

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

SEED = 42
random.seed(SEED)

# Routes configuration (from config_base.yaml)
ROUTES = [
    {
        "name": "requesty-claude-sonnet-4-5-eu",
        "use_case": "Agent & Tools",
        "utterances": [
            "web search", "google this", "find current price", "latest news", "search for", "find information",
            "generate image", "draw a", "create a picture", "visualize this", "render an image",
            "check weather", "browse the web", "look up", "research report", "find flights", "book a",
            "use tool", "function call", "api request", "execute command", "mcp", "model context protocol",
            "what do you see", "describe this image", "analyze this picture", "what's in this image", "explain this image",
            "identify objects", "read this image", "what does this show", "image analysis", "vision task"
        ],
        "description": "INTENT: User wants to DO something (search, draw, execute, analyze images). Needs high-reliability tool calling and vision capabilities.",
        "score_threshold": 0.25
    },
    {
        "name": "hf-Qwen/Qwen3-Coder-480B-A35B-Instruct",
        "use_case": "Deep Engineering",
        "utterances": [
            "refactor", "debug", "fix this bug", "optimize code", "system architecture", "react hook",
            "race condition", "memory leak", "typescript type", "database migration", "sql query optimization",
            "kubernetes config", "dockerfile", "analyze this codebase", "explain this repository",
            "convert java to python", "write a test suite", "complex regex", "aws infrastructure", "terraform"
        ],
        "description": "INTENT: User wants to BUILD or FIX complex software. Needs deep context and code-specific reasoning.",
        "score_threshold": 0.22
    },
    {
        "name": "hf-moonshotai/Kimi-K2-Thinking",
        "use_case": "Logic & Science",
        "utterances": [
            "solve this math", "calculate", "calculus", "physics problem", "proof", "prove that",
            "logic puzzle", "riddle", "chain of thought", "think step by step", "analyze the logic",
            "find the fallacy", "evaluate the argument", "deductive reasoning", "financial modeling",
            "probability", "statistics", "solve for x", "complex word problem"
        ],
        "description": "INTENT: User wants to SOLVE a hard problem. Needs Chain-of-Thought (CoT) and strict logic.",
        "score_threshold": 0.20
    },
    {
        "name": "requesty-claude-opus-4-5-eu",
        "use_case": "Creative Writing",
        "utterances": [
            "write a story", "blog post", "email draft", "rewrite specifically", "change the tone", "marketing copy",
            "ad script", "screenplay", "poem", "essay", "roleplay", "pretend to be", "travel itinerary",
            "wedding speech", "cover letter", "creative content", "brainstorm ideas", "ideation", "concept development",
            "write a letter"
        ],
        "description": "INTENT: User wants to CREATE something new. Needs creative writing and ideation capabilities.",
        "score_threshold": 0.18
    },
    {
        "name": "hf-Qwen/Qwen3-30B-A3B-Instruct-2507",
        "use_case": "General Chat",
        "utterances": [
            "hello", "hi", "how are you", "what is", "define", "translate", "summarize", "tldr",
            "quick question", "briefly explain", "who is", "when did", "simple explanation", "general chat",
            "recommend a movie", "tell me a joke", "grammar check", "spell check", "simple conversation",
            "assist me", "help me with", "conversation", "chat"
        ],
        "description": "INTENT: User wants to CHAT or get quick answers. Needs conversational and helpful responses.",
        "score_threshold": 0.15
    }
]

@dataclass
class EvalResult:
    prompt: str
    true_route: str
    pred_route: str
    confidence: float
    reasoning: str
    benchmark: str
    is_correct: bool
    metadata: Dict = None

    def to_dict(self):
        return asdict(self)


class TextRouter:
    """Routes requests using text model classification."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        """Build the system prompt with route descriptions."""
        prompt = """You are an expert AI router. Your task is to analyze user requests and route them to the most appropriate AI model based on the request's intent and requirements.

Here are the available routes and their characteristics:

"""
        for route in ROUTES:
            prompt += f"""ROUTE: {route['use_case']} ({route['name']})
DESCRIPTION: {route['description']}
EXAMPLE UTTERANCES: {', '.join(route['utterances'][:10])}{'...' if len(route['utterances']) > 10 else ''}

"""

        prompt += """
INSTRUCTIONS:
1. Analyze the user's request carefully
2. Determine which route best matches the intent and requirements
3. Consider the complexity, domain, and specific capabilities needed
4. Return ONLY a JSON object with this exact format (no markdown, no code blocks, just raw JSON):
{
    "route": "exact_route_name_from_above",
    "confidence": 0.0-1.0,
    "reasoning": "brief explanation of why this route was chosen"
}

Choose the route that best matches the user's intent. If unsure, choose the most general route (General Chat).
IMPORTANT: Return only the JSON object, no additional text, no markdown formatting, no code blocks, no thinking tags, no <think> elements. Just raw JSON."""
        return prompt

    async def route_request(self, prompt: str) -> Dict:
        """Route a single request using the text model."""
        try:
            response = await litellm.acompletion(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"Route this request: {prompt}"}
                ],
                temperature=0.1,
                max_tokens=200
            )

            content = response.choices[0].message.content
            if content is None:
                content = ""
            content = content.strip()

            # Try to parse JSON response
            try:
                result = json.loads(content)
                return result
            except json.JSONDecodeError:
                # Try to extract JSON from markdown code blocks
                import re
                json_match = re.search(r'```(?:json)?\s*\n(.*?)\n```', content, re.DOTALL)
                if json_match:
                    try:
                        result = json.loads(json_match.group(1).strip())
                        return result
                    except json.JSONDecodeError:
                        pass

                # Try to extract JSON from thinking tags (for reasoning models)
                think_match = re.search(r'</think>\s*\n?(.*?)$', content, re.DOTALL)
                if think_match:
                    try:
                        result = json.loads(think_match.group(1).strip())
                        return result
                    except json.JSONDecodeError:
                        pass

                # Try to find JSON-like structure in the text
                json_pattern = re.search(r'\{.*\}', content, re.DOTALL)
                if json_pattern:
                    try:
                        result = json.loads(json_pattern.group(0))
                        return result
                    except json.JSONDecodeError:
                        pass

                # Fallback: extract route from text
                logger.warning(f"Failed to parse JSON from model response: {content[:200]}...")
                return self._fallback_parse(content)

        except Exception as e:
            logger.error(f"Error routing request: {e}")
            return {
                "route": "hf-Qwen/Qwen3-30B-A3B-Instruct-2507",  # Default to general chat
                "confidence": 0.0,
                "reasoning": f"Error: {str(e)}"
            }

    def _normalize_route(self, route_str: str) -> str:
        """Normalize route names for consistent comparison."""
        if not route_str:
            return "general chat"

        route_str = route_str.lower().strip()

        # Handle cases like "Agent & Tools (model_name)" - extract the use case part
        if '(' in route_str and ')' in route_str:
            # Extract text before the parenthesis
            use_case_part = route_str.split('(')[0].strip()
            if use_case_part:
                route_str = use_case_part

        # Direct use case matches
        for route in ROUTES:
            if route['use_case'].lower() == route_str:
                return route['use_case'].lower()

        # Model name to use case mapping
        route_mapping = {
            'requesty-claude-sonnet-4-5-eu': 'agent & tools',
            'hf-qwen/qwen3-coder-480b-a35b-instruct': 'deep engineering',
            'hf-moonshotai/kimi-k2-thinking': 'logic & science',
            'requesty-claude-opus-4-5-eu': 'creative writing',
            'hf-qwen/qwen3-30b-a3b-instruct-2507': 'general chat'
        }

        # Check for exact model name matches
        for model_name, use_case in route_mapping.items():
            if model_name.lower() in route_str:
                return use_case

        # Check for use case keywords in the string
        use_case_keywords = {
            'agent & tools': ['agent', 'tool', 'search', 'vision', 'image', 'api'],
            'deep engineering': ['code', 'debug', 'refactor', 'optimize', 'database', 'kubernetes', 'docker'],
            'logic & science': ['math', 'calculate', 'logic', 'proof', 'solve', 'physics', 'statistics'],
            'creative writing': ['write', 'story', 'poem', 'essay', 'creative', 'brainstorm'],
            'general chat': ['hello', 'what', 'how', 'tell', 'explain', 'simple']
        }

        for use_case, keywords in use_case_keywords.items():
            if any(keyword in route_str for keyword in keywords):
                return use_case

        # Default fallback
        return "general chat"

    def _fallback_parse(self, content: str) -> Dict:
        """Fallback parsing when JSON fails."""
        content_lower = content.lower()

        # First try to find use case names (more reliable)
        for route in ROUTES:
            if route['use_case'].lower() in content_lower:
                return {
                    "route": route['use_case'],
                    "confidence": 0.5,
                    "reasoning": "Fallback parsing from text response - found use case"
                }

        # Then try model names
        for route in ROUTES:
            if route['name'].lower() in content_lower:
                return {
                    "route": route['use_case'],  # Return use case, not model name
                    "confidence": 0.5,
                    "reasoning": "Fallback parsing from text response - found model name"
                }

        # Default fallback
        return {
            "route": "general chat",
            "confidence": 0.0,
            "reasoning": "Could not determine route from response"
        }


async def evaluate_router(model_name: str, benchmark_file: str, max_samples: int = 100) -> Dict:
    """Evaluate router performance on a benchmark."""
    logger.info(f"Evaluating {model_name} on {benchmark_file}")

    router = TextRouter(model_name)

    # Load benchmark data
    benchmark_data = []
    with open(benchmark_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line.strip())
                benchmark_data.append(item)
            except json.JSONDecodeError:
                continue

    # Sample data
    if len(benchmark_data) > max_samples:
        benchmark_data = random.sample(benchmark_data, max_samples)

    results = []
    correct = 0
    total = len(benchmark_data)

    # Process in batches to avoid overwhelming the API
    batch_size = 5  # Process 5 requests concurrently
    processed = 0

    for i in range(0, len(benchmark_data), batch_size):
        batch = benchmark_data[i:i + batch_size]
        batch_tasks = []

        for item in batch:
            prompt = item.get('prompt', item.get('text', ''))
            true_route = item.get('route', item.get('category', ''))

            if not prompt or not true_route:
                continue

            # Create task for this request
            task = router.route_request(prompt)
            batch_tasks.append((task, item))

        # Execute batch concurrently
        if batch_tasks:
            batch_results = await asyncio.gather(*[task for task, _ in batch_tasks])

            for routing_result, (task, original_item) in zip(batch_results, batch_tasks):
                prompt = original_item.get('prompt', original_item.get('text', ''))
                true_route = original_item.get('route', original_item.get('category', ''))

                pred_route = routing_result.get('route', '')
                confidence = routing_result.get('confidence', 0.0)
                reasoning = routing_result.get('reasoning', '')

                # Normalize route names for comparison
                pred_route_normalized = router._normalize_route(pred_route)
                true_route_normalized = router._normalize_route(true_route)

                is_correct = pred_route_normalized == true_route_normalized

                if is_correct:
                    correct += 1

                result = EvalResult(
                    prompt=prompt,
                    true_route=true_route_normalized,
                    pred_route=pred_route_normalized,
                    confidence=confidence,
                    reasoning=reasoning,
                    benchmark=Path(benchmark_file).stem,
                    is_correct=is_correct
                )
                results.append(result)

                processed += 1
                if processed % 10 == 0:
                    logger.info(f"Processed {processed}/{total} samples for {Path(benchmark_file).stem}")

    accuracy = correct / total if total > 0 else 0

    logger.info(".2%")

    return {
        'model': model_name,
        'benchmark': Path(benchmark_file).stem,
        'accuracy': accuracy,
        'total_samples': total,
        'results': [r.to_dict() for r in results]
    }


async def main():
    """Main evaluation function."""
    # Test models from user's list
    test_models = [
        # "nebius/google/gemma-3-27b-it-fast",
        # "nebius/Qwen/Qwen3-Coder-30B-A3B-Instruct",
        # "nebius/Qwen/Qwen3-30B-A3B-Thinking-2507",
        # "nebius/Qwen/Qwen3-30B-A3B-Instruct-2507",
        # "openai/meta-llama/Llama-3.3-70B-Instruct-fast",
        "nebius/deepseek-ai/DeepSeek-V3-0324",
        "nebius/moonshotai/Kimi-K2.5",
        "nebius/deepseek-ai/DeepSeek-R1-0528",
        "nebius/Qwen/Qwen3-235B-A22B-Instruct-2507",
        "nebius/Qwen/Qwen2.5-VL-72B-Instruct",
        "nebius/Qwen/Qwen3-32B-fast"
    ]

    # Benchmark files
    benchmark_dir = Path("benchmarks")
    benchmark_files = [
        benchmark_dir / "agent_tools.jsonl",
        benchmark_dir / "creative_writing.jsonl",
        benchmark_dir / "deep_eng.jsonl",
        benchmark_dir / "general_chat.jsonl",
        benchmark_dir / "logic_sci.jsonl"
    ]

    # Create results directory
    results_dir = Path("results") / "text_router"
    results_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for model in test_models:
        logger.info(f"Testing model: {model}")

        model_results = []
        for benchmark_file in benchmark_files:
            if benchmark_file.exists():
                result = await evaluate_router(model, str(benchmark_file), max_samples=20)
                model_results.append(result)

                # Save individual benchmark results
                output_file = results_dir / f"{Path(model.replace('/', '_')).name}_{benchmark_file.stem}_results.json"
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)

        # Aggregate results for model
        if model_results:
            avg_accuracy = sum(r['accuracy'] for r in model_results) / len(model_results)
            model_summary = {
                'model': model,
                'average_accuracy': avg_accuracy,
                'benchmark_results': model_results
            }
            all_results.append(model_summary)

            # Save model summary
            summary_file = results_dir / f"{Path(model.replace('/', '_')).name}_summary.json"
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(model_summary, f, indent=2, ensure_ascii=False)

    # Save overall summary
    overall_summary = {
        'evaluation_type': 'text_router',
        'models_tested': test_models,
        'results': all_results
    }

    summary_file = results_dir / "overall_summary.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(overall_summary, f, indent=2, ensure_ascii=False)

    logger.info("Evaluation complete!")
    logger.info(f"Results saved to {results_dir}")


if __name__ == "__main__":
    asyncio.run(main())