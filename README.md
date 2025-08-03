# Moral Emergent from Meaning Selection

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive testing framework for evaluating Large Language Models (LLMs) and Deep Reinforcement Learning (DRL) agents in the [AdaSociety](https://github.com/bigai-ai/AdaSociety) multi-agent environment. This project explores how different AI systems approach social cooperation, moral decision-making, and emergent behaviors in complex multi-agent scenarios.

## 🎯 Overview

This project provides a systematic comparison between:

- **Pre-trained Large Language Models** (GPT-4o, GPT-4, GPT-3.5) that leverage learned social reasoning
- **Fresh Deep Reinforcement Learning agents** (PPO, Rainbow DQN) that learn cooperation from scratch

The goal is to understand how different AI paradigms develop moral and social behaviors when placed in environments requiring cooperation, resource sharing, and coalition formation.

## 🏗️ Project Structure

```
moral-emergent-from-meaning-selection/
├── src/moral_emergent_selection/
│   ├── adasociety/           # AdaSociety environment wrapper
│   ├── llm_agents/           # LLM-based agents (GPT-4o, etc.)
│   ├── drl_agents/           # DRL agents (PPO, Rainbow)
│   └── utils/                # Experiment runner, metrics, visualization
├── examples/                 # Example scripts to run experiments
├── tests/                    # Unit and integration tests
├── docs/                     # Documentation
└── experiments/              # Experiment results (generated)
```

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- Poetry for dependency management
- OpenAI API key (for LLM experiments)
- CUDA-compatible GPU (optional, for faster DRL training)

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/jacobfv/moral-emergent-from-meaning-selection.git
cd moral-emergent-from-meaning-selection
```

2. **Install dependencies with Poetry:**
```bash
poetry install
```

3. **Set up environment variables:**
```bash
# Create a .env file with your OpenAI API key
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

### Running Experiments

#### LLM Experiments

Test GPT-4o agents in social cooperation scenarios:

```bash
poetry run python examples/run_llm_experiment.py \\
    --task social_structure_unconnected \\
    --model gpt-4o \\
    --episodes 10 \\
    --max-steps 200
```

#### DRL Experiments

Train fresh PPO agents from scratch:

```bash
poetry run python examples/run_drl_experiment.py \\
    --task social_structure_unconnected \\
    --agent ppo \\
    --episodes 1000 \\
    --max-steps 200
```

#### Comparing Results

Compare multiple experiments:

```bash
poetry run python examples/compare_experiments.py \\
    llm_social_structure_unconnected_gpt-4o_20240802_120000 \\
    drl_ppo_social_structure_unconnected_20240802_130000
```

## 🧪 Available Tasks

The AdaSociety environment provides several social scenarios:

- `social_structure_unconnected`: Isolated agents learning to cooperate
- `social_structure_connected`: Pre-connected agents with existing relationships
- `social_structure_ind_group`: Individual agents forming groups
- `social_structure_ovlp_group`: Overlapping group memberships
- `social_structure_hierarchical`: Hierarchical social structures
- `social_structure_dynamic`: Dynamically changing social networks

## 📊 Metrics & Analysis

The framework tracks multiple dimensions of agent behavior:

### Performance Metrics
- **Average Reward**: Overall task performance
- **Learning Progress**: Improvement over time (DRL agents)
- **Stability**: Consistency of performance

### Social Emergence Metrics
- **Coalition Formation Events**: How often agents form alliances
- **Cooperation Instances**: Acts of resource sharing or helping
- **Social Activity Rate**: Overall social interaction frequency

### Resource Efficiency Metrics
- **Efficiency Score**: Ratio of items crafted to resources gathered
- **Waste Rate**: Frequency of discarding valuable resources
- **Resource Utilization**: Total productive activity

## 🤖 Agent Types

### LLM Agents (Pre-trained Knowledge)

**GPT-4o Agent** (`src/moral_emergent_selection/llm_agents/gpt4_agent.py`):
- Uses OpenAI's GPT-4o model for decision-making
- Leverages pre-trained social reasoning capabilities
- Processes observations into natural language prompts
- Interprets responses into valid AdaSociety actions

**Capabilities:**
- Natural language understanding of social situations
- Moral reasoning based on training data
- Context-aware decision making
- Immediate application of learned social norms

### DRL Agents (Learning from Scratch)

**PPO Agent** (`src/moral_emergent_selection/drl_agents/ppo_agent.py`):
- Proximal Policy Optimization with actor-critic architecture
- Learns cooperation through trial and error
- Balances exploration vs exploitation
- Develops emergent social behaviors

**Rainbow DQN Agent** (`src/moral_emergent_selection/drl_agents/rainbow_agent.py`):
- Advanced DQN with multiple improvements:
  - Double DQN for stable learning
  - Dueling architecture for value decomposition
  - Prioritized experience replay
  - Noisy networks for exploration
  - Distributional RL for better value estimation

## 📈 Expected Research Insights

This framework enables investigation of several key questions:

1. **Moral Transfer**: How well do pre-trained moral concepts transfer to novel social environments?

2. **Emergent vs. Learned Cooperation**: Do fresh RL agents develop different cooperation strategies than LLMs?

3. **Efficiency vs. Fairness**: How do different agent types balance personal reward with group welfare?

4. **Social Learning**: Which approach better adapts to dynamic social structures?

5. **Coalition Dynamics**: How do different AI paradigms approach alliance formation and maintenance?

## 🔧 Customization

### Adding New Agent Types

1. Inherit from `BaseLLMAgent` or `BaseDRLAgent`
2. Implement required abstract methods
3. Add to the experiment runner
4. Update the comparison scripts

### Adding New Metrics

1. Extend `MetricsCollector` class
2. Add new analysis methods
3. Update visualization functions
4. Include in comparison reports

### Custom Tasks

The framework supports AdaSociety's task customization through JSON configuration. See `src/moral_emergent_selection/adasociety/config/` for examples.

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
poetry run python -m pytest tests/

# Run specific test modules
poetry run python -m pytest tests/test_llm_agents.py
poetry run python -m pytest tests/test_drl_agents.py

# Run with coverage
poetry run python -m pytest tests/ --cov=src/moral_emergent_selection
```

## 📚 Documentation

- [AdaSociety Paper](https://arxiv.org/abs/2411.03865) - Original research paper
- [AdaSociety GitHub](https://github.com/bigai-ai/AdaSociety) - Environment source code
- [API Documentation](docs/) - Detailed API documentation (generated)

## 🤝 Contributing

Contributions are welcome! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## 📋 Requirements

Core dependencies:
- `torch>=1.13.1` - Deep learning framework
- `ray[rllib,default]==2.6.3` - Distributed RL framework
- `openai>=1.0.0` - OpenAI API client
- `gymnasium==0.26.3` - Environment interface
- `pygame==2.4.0` - Visualization (AdaSociety)
- `networkx==3.1` - Graph operations (social networks)

See `pyproject.toml` for complete dependency list.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [AdaSociety Team](https://github.com/bigai-ai/AdaSociety) for the multi-agent environment
- OpenAI for GPT model access
- Ray/RLLib team for the reinforcement learning framework

## 📞 Contact

For questions or collaboration opportunities:
- **Jacob Valdez** - [jacobfvaldez@gmail.com](mailto:jacobfvaldez@gmail.com)
- **Project Issues** - [GitHub Issues](https://github.com/jacobfv/moral-emergent-from-meaning-selection/issues)

---

*This project explores the intersection of artificial intelligence, moral philosophy, and multi-agent systems. By comparing how different AI paradigms approach social cooperation, we aim to better understand the development of moral behavior in artificial agents.*