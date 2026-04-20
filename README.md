# A2B SmartRouter Configuration Optimization V2

A comprehensive evaluation and optimization framework for intelligent model routing systems. This project compares text-based routing (using large language models) against embedding-based routing to determine the most effective approach for routing user requests to specialized models based on use case.

## Features

- **Text-Based Routing**: Uses LLMs to analyze user intent and route to appropriate models
- **Embedding-Based Routing**: Leverages semantic embeddings for efficient request classification
- **Comprehensive Evaluation**: Benchmarks routing accuracy across 5 distinct use cases:
  - Agent & Tools (tool calling, web search, image analysis)
  - Deep Engineering (coding, debugging, system architecture)
  - Logic & Science (math, physics, reasoning problems)
  - Creative Writing (content creation, storytelling)
  - General Chat (conversational AI, quick questions)
- **Performance Analysis**: Detailed accuracy metrics, confusion matrices, and comparative visualizations
- **Configurable Routing**: YAML-based configuration system for easy customization

## Project Structure

```
├── analyze_results.ipynb    # Jupyter notebook for analysis and visualization
├── eval_router.py          # Main evaluation script for embedding-based routing
├── eval_text_router.py     # Evaluation script for text-based routing
├── run_eval_all.py         # Batch evaluation runner
├── run_cache_all.py        # Cache generation for embeddings
├── benchmarks/             # Test datasets for different use cases
├── configs/                # Routing configuration files
├── results/                # Evaluation results and cached data
├── cache/                  # Embedding caches for different models
└── leaderboard.csv         # Performance comparison results
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd A2B_ROUTERCONFIG_OPT_V2
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables (see .env.example)

## Setup

1. Copy the example environment file:
```bash
cp .env.example .env
```

2. Edit `.env` with your API keys:
```bash
# Required for LiteLLM routing
LITELLM_API_KEY=your_api_key_here
LITELLM_API_BASE=https://your-litellm-endpoint.com

# Optional: RequestY API key for Claude models
REQUESTY_API_KEY=your_requesty_key_here
```

## Usage

### Running Evaluations

1. **Text-Based Router Evaluation**:
```bash
python eval_text_router.py --config configs/config_base.yaml --output results/text_router/
```

2. **Embedding-Based Router Evaluation**:
```bash
python eval_router.py --config configs/config_base.yaml --output results/embedding_router/
```

3. **Batch Evaluation**:
```bash
python run_eval_all.py
```

### Generating Cache

For embedding-based routing, pre-compute embeddings:
```bash
python run_cache_all.py
```

### Analysis

Open `analyze_results.ipynb` in Jupyter to:
- Load and analyze evaluation results
- Generate comparative visualizations
- Create performance reports

## Configuration

Routing configurations are defined in YAML files under `configs/`:

- `config_base.yaml`: Main routing configuration with 5 use cases
- `config_list_*.yaml`: Different list sizes for optimization
- `config_sent_*.yaml`: Sentence-level configurations
- `config_vocab_*.yaml`: Vocabulary-based routing

Each route specifies:
- Model name and parameters
- Use case category
- Trigger utterances
- Score thresholds
- Cost information

## Results

Evaluation results are stored in `results/` with subdirectories for each routing approach and configuration. The `leaderboard.csv` provides a summary comparison of all evaluated models.

Key metrics include:
- Overall accuracy
- Per-route accuracy
- Confusion matrices
- Classification reports

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run evaluations to ensure no regressions
5. Submit a pull request

## License

[Add your license here]

## Contact

[Add contact information]