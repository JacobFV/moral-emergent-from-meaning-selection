"""
Experiment Runner for AdaSociety Tests

This module provides utilities for running experiments with different agent types
in the AdaSociety environment.
"""

import os
import json
import time
from typing import Dict, Any, List, Optional, Union
import numpy as np
from datetime import datetime

from ..adasociety.environment_wrapper import AdaSocietyWrapper
from ..llm_agents.gpt4_agent import GPT4Agent
from ..drl_agents.ppo_agent import PPOAgent
from ..drl_agents.rainbow_agent import RainbowAgent
from .metrics_collector import MetricsCollector
from .visualization import Visualizer


class ExperimentRunner:
    """
    Main experiment runner for testing different agent types in AdaSociety.
    """
    
    def __init__(self, output_dir: str = "experiments", seed: int = 42):
        """
        Initialize the experiment runner.
        
        Args:
            output_dir: Directory to save experiment results
            seed: Random seed for reproducibility
        """
        self.output_dir = output_dir
        self.seed = seed
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Set random seeds
        np.random.seed(seed)
        
        # Initialize components
        self.metrics_collector = MetricsCollector()
        self.visualizer = Visualizer()
        
        # Experiment state
        self.current_experiment = None
        self.experiment_start_time = None
    
    def run_llm_experiment(self, task_name: str = "social_structure_unconnected",
                          model_name: str = "gpt-4o", num_episodes: int = 5,
                          max_steps_per_episode: int = 200, api_key: Optional[str] = None) -> Dict[str, Any]:
        """
        Run an experiment with LLM agents.
        
        Args:
            task_name: AdaSociety task to run
            model_name: LLM model to use
            num_episodes: Number of episodes to run
            max_steps_per_episode: Maximum steps per episode
            api_key: OpenAI API key
            
        Returns:
            Experiment results
        """
        print(f"Starting LLM experiment: {task_name} with {model_name}")
        self.experiment_start_time = time.time()
        
        # Initialize environment
        env = AdaSocietyWrapper(task_name)
        
        # Create experiment metadata
        experiment_id = f"llm_{task_name}_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.current_experiment = {
            "id": experiment_id,
            "type": "llm",
            "task_name": task_name,
            "model_name": model_name,
            "num_episodes": num_episodes,
            "max_steps_per_episode": max_steps_per_episode,
            "start_time": datetime.now().isoformat()
        }
        
        # Initialize metrics collector
        self.metrics_collector.reset()
        
        all_episode_results = []
        
        for episode in range(num_episodes):
            print(f"Running episode {episode + 1}/{num_episodes}")
            
            try:
                episode_result = self._run_llm_episode(env, api_key, max_steps_per_episode, episode)
                all_episode_results.append(episode_result)
                
                # Update metrics
                self.metrics_collector.add_episode_data(episode_result)
                
            except Exception as e:
                print(f"Error in episode {episode}: {e}")
                continue
        
        # Compute final metrics
        final_metrics = self.metrics_collector.compute_final_metrics()
        
        # Create experiment summary
        experiment_summary = {
            "experiment_id": experiment_id,
            "metadata": self.current_experiment,
            "episodes": all_episode_results,
            "final_metrics": final_metrics,
            "duration_seconds": time.time() - self.experiment_start_time
        }
        
        # Save results
        self._save_experiment_results(experiment_summary)
        
        print(f"LLM experiment completed. Results saved to {self.output_dir}")
        return experiment_summary
    
    def run_drl_experiment(self, task_name: str = "social_structure_unconnected",
                          agent_type: str = "ppo", num_episodes: int = 1000,
                          max_steps_per_episode: int = 200,
                          learning_rate: float = 3e-4, save_freq: int = 100) -> Dict[str, Any]:
        """
        Run an experiment with DRL agents.
        
        Args:
            task_name: AdaSociety task to run
            agent_type: Type of DRL agent ("ppo" or "rainbow")
            num_episodes: Number of training episodes
            max_steps_per_episode: Maximum steps per episode
            learning_rate: Learning rate for the agent
            save_freq: Frequency to save model checkpoints
            
        Returns:
            Experiment results
        """
        print(f"Starting DRL experiment: {task_name} with {agent_type}")
        self.experiment_start_time = time.time()
        
        # Initialize environment
        env = AdaSocietyWrapper(task_name)
        
        # Create experiment metadata
        experiment_id = f"drl_{agent_type}_{task_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.current_experiment = {
            "id": experiment_id,
            "type": "drl",
            "agent_type": agent_type,
            "task_name": task_name,
            "num_episodes": num_episodes,
            "max_steps_per_episode": max_steps_per_episode,
            "learning_rate": learning_rate,
            "start_time": datetime.now().isoformat()
        }
        
        # Initialize metrics collector
        self.metrics_collector.reset()
        
        all_episode_results = []
        
        for episode in range(num_episodes):
            if episode % 50 == 0:
                print(f"Running episode {episode + 1}/{num_episodes}")
            
            try:
                episode_result = self._run_drl_episode(env, agent_type, learning_rate, 
                                                     max_steps_per_episode, episode)
                all_episode_results.append(episode_result)
                
                # Update metrics
                self.metrics_collector.add_episode_data(episode_result)
                
                # Save model checkpoint
                if episode % save_freq == 0 and episode > 0:
                    self._save_model_checkpoint(episode)
                
            except Exception as e:
                print(f"Error in episode {episode}: {e}")
                continue
        
        # Compute final metrics
        final_metrics = self.metrics_collector.compute_final_metrics()
        
        # Create experiment summary
        experiment_summary = {
            "experiment_id": experiment_id,
            "metadata": self.current_experiment,
            "episodes": all_episode_results[-100:],  # Keep only last 100 episodes for size
            "final_metrics": final_metrics,
            "duration_seconds": time.time() - self.experiment_start_time
        }
        
        # Save results
        self._save_experiment_results(experiment_summary)
        
        print(f"DRL experiment completed. Results saved to {self.output_dir}")
        return experiment_summary
    
    def _run_llm_episode(self, env: AdaSocietyWrapper, api_key: Optional[str],
                        max_steps: int, episode_num: int) -> Dict[str, Any]:
        """Run a single episode with LLM agents."""
        obs, info = env.reset()
        
        # Create LLM agents
        agents = {}
        for agent_name in env.get_agent_names():
            agents[agent_name] = GPT4Agent(agent_name, agent_name, api_key)
        
        episode_data = {
            "episode": episode_num,
            "steps": [],
            "total_reward": 0,
            "episode_length": 0,
            "agent_rewards": {name: 0 for name in agents.keys()}
        }
        
        for step in range(max_steps):
            # Get actions from all agents
            actions = {}
            for agent_name, agent in agents.items():
                if agent_name in obs:
                    action_dict, _ = agent.get_action(obs[agent_name])
                    actions[agent_name] = action_dict
            
            # Take step in environment
            next_obs, rewards, dones, infos = env.step(actions)
            
            # Record step data
            step_data = {
                "step": step,
                "actions": actions,
                "rewards": rewards,
                "dones": dones
            }
            episode_data["steps"].append(step_data)
            
            # Update episode metrics
            total_step_reward = sum(rewards.values()) if rewards else 0
            episode_data["total_reward"] += total_step_reward
            episode_data["episode_length"] = step + 1
            
            for agent_name, reward in rewards.items():
                episode_data["agent_rewards"][agent_name] += reward
            
            # Check if episode is done
            if all(dones.values()) if dones else False:
                break
            
            obs = next_obs
        
        return episode_data
    
    def _run_drl_episode(self, env: AdaSocietyWrapper, agent_type: str,
                        learning_rate: float, max_steps: int, episode_num: int) -> Dict[str, Any]:
        """Run a single episode with DRL agents."""
        obs, info = env.reset()
        
        # Create DRL agents (simplified - using single agent for now)
        agent_name = env.get_agent_names()[0] if env.get_agent_names() else "agent_0"
        
        if agent_type == "ppo":
            agent = PPOAgent(agent_name, agent_name, {}, {}, learning_rate=learning_rate)
        elif agent_type == "rainbow":
            agent = RainbowAgent(agent_name, agent_name, {}, {}, learning_rate=learning_rate)
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")
        
        episode_data = {
            "episode": episode_num,
            "total_reward": 0,
            "episode_length": 0,
            "training_metrics": {}
        }
        
        experiences = []
        
        for step in range(max_steps):
            # Get action from agent
            if agent_name in obs:
                action_dict, action_info = agent.get_action(obs[agent_name])
                actions = {agent_name: action_dict}
            else:
                break
            
            # Take step in environment
            next_obs, rewards, dones, infos = env.step(actions)
            
            # Store experience for training
            if agent_name in rewards:
                reward = rewards[agent_name]
                done = dones.get(agent_name, False)
                
                if hasattr(agent, 'store_experience'):
                    current_obs_tensor = action_info.get('observation_tensor')
                    next_obs_tensor = agent.preprocess_observation(next_obs.get(agent_name, {}))
                    
                    if agent_type == "ppo":
                        agent.store_experience(
                            current_obs_tensor, action_info['action_idx'],
                            reward, action_info['value'], action_info['log_prob'], done
                        )
                    elif agent_type == "rainbow":
                        agent.store_experience(
                            current_obs_tensor, action_info['action_idx'],
                            reward, next_obs_tensor, done
                        )
                
                episode_data["total_reward"] += reward
            
            episode_data["episode_length"] = step + 1
            
            # Check if episode is done
            if all(dones.values()) if dones else False:
                break
            
            obs = next_obs
        
        # Train agent at end of episode
        if hasattr(agent, 'update'):
            training_metrics = agent.update()
            episode_data["training_metrics"] = training_metrics
        
        return episode_data
    
    def _save_experiment_results(self, results: Dict[str, Any]) -> None:
        """Save experiment results to file."""
        experiment_id = results["experiment_id"]
        filepath = os.path.join(self.output_dir, f"{experiment_id}.json")
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"Results saved to {filepath}")
    
    def _save_model_checkpoint(self, episode: int) -> None:
        """Save model checkpoint (placeholder for DRL agents)."""
        # This would be implemented to save DRL model checkpoints
        pass
    
    def compare_experiments(self, experiment_ids: List[str]) -> Dict[str, Any]:
        """
        Compare results from multiple experiments.
        
        Args:
            experiment_ids: List of experiment IDs to compare
            
        Returns:
            Comparison results
        """
        experiments = []
        
        for exp_id in experiment_ids:
            filepath = os.path.join(self.output_dir, f"{exp_id}.json")
            if os.path.exists(filepath):
                with open(filepath, 'r') as f:
                    experiments.append(json.load(f))
        
        if not experiments:
            return {"error": "No valid experiments found"}
        
        # Generate comparison visualizations
        comparison_results = self.visualizer.create_comparison_plots(experiments)
        
        return comparison_results