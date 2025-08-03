# Quick Start Guide

Get up and running with the Moral Emergent from Meaning Selection framework in minutes.

## 🚀 Installation

1. **Clone and setup:**
```bash
git clone https://github.com/JacobFV/moral-emergent-from-meaning-selection.git
cd moral-emergent-from-meaning-selection
poetry install
```

2. **Set your OpenAI API key:**
```bash
echo "OPENAI_API_KEY=your_key_here" > .env
```

## 🎯 Run Your First Experiment

### Test LLM Agents (5 minutes)
```bash
poetry run python examples/run_llm_experiment.py \\
    --task social_structure_unconnected \\
    --episodes 3 \\
    --max-steps 50
```

### Train DRL Agents (30 minutes)
```bash
poetry run python examples/run_drl_experiment.py \\
    --task social_structure_unconnected \\
    --agent ppo \\
    --episodes 200 \\
    --max-steps 50
```

### Compare Results
```bash
poetry run python examples/compare_experiments.py <experiment_id_1> <experiment_id_2>
```

## 📊 What You'll See

The experiments will generate:
- **Performance metrics**: Reward progression, stability scores
- **Social emergence metrics**: Coalition formation, cooperation rates  
- **Resource efficiency**: Crafting efficiency, waste rates
- **Visualizations**: Learning curves, comparison plots

## 🔧 Next Steps

- Try different tasks: `social_structure_connected`, `social_structure_hierarchical`
- Experiment with agent parameters: learning rates, episode counts
- Analyze the generated plots in the `experiments/` directory
- Run the test suite: `poetry run pytest tests/`

Happy experimenting! 🚀