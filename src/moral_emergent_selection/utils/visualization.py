"""
Visualization utilities for AdaSociety experiments.

This module provides functions for creating plots and visualizations
to analyze experiment results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
import os


class Visualizer:
    """
    Creates visualizations for AdaSociety experiment results.
    """
    
    def __init__(self, style: str = "seaborn-v0_8", figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize the visualizer.
        
        Args:
            style: Matplotlib style to use
            figsize: Default figure size
        """
        self.style = style
        self.figsize = figsize
        
        # Set style
        plt.style.use('default')  # Fallback to default style
        sns.set_palette("husl")
        
        # Create color palette for different agent types
        self.colors = {
            "llm": "#2E86AB",
            "ppo": "#A23B72", 
            "rainbow": "#F18F01",
            "baseline": "#C73E1D"
        }
    
    def plot_learning_curves(self, experiments: List[Dict[str, Any]], 
                           save_path: Optional[str] = None) -> None:
        """
        Plot learning curves for multiple experiments.
        
        Args:
            experiments: List of experiment results
            save_path: Path to save the plot
        """
        plt.figure(figsize=self.figsize)
        
        for exp in experiments:
            exp_type = exp.get("metadata", {}).get("type", "unknown")
            exp_name = f"{exp_type}_{exp.get('metadata', {}).get('task_name', 'unknown')}"
            
            # Extract episode rewards
            if "episodes" in exp:
                rewards = [ep.get("total_reward", 0) for ep in exp["episodes"]]
                episodes = list(range(1, len(rewards) + 1))
                
                # Plot raw rewards
                plt.plot(episodes, rewards, alpha=0.3, color=self.colors.get(exp_type, "gray"))
                
                # Plot moving average
                if len(rewards) > 10:
                    moving_avg = self._compute_moving_average(rewards, window=min(50, len(rewards)//4))
                    moving_episodes = episodes[len(episodes) - len(moving_avg):]
                    plt.plot(moving_episodes, moving_avg, 
                            label=exp_name, linewidth=2, color=self.colors.get(exp_type, "gray"))
        
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.title("Learning Curves Comparison")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_performance_comparison(self, experiments: List[Dict[str, Any]], 
                                  save_path: Optional[str] = None) -> None:
        """
        Create a bar plot comparing final performance metrics.
        
        Args:
            experiments: List of experiment results
            save_path: Path to save the plot
        """
        # Prepare data
        exp_names = []
        avg_rewards = []
        reward_stabilities = []
        cooperation_rates = []
        efficiency_scores = []
        
        for exp in experiments:
            exp_type = exp.get("metadata", {}).get("type", "unknown")
            task_name = exp.get("metadata", {}).get("task_name", "unknown")
            exp_name = f"{exp_type}\n{task_name}"
            exp_names.append(exp_name)
            
            metrics = exp.get("final_metrics", {})
            performance = metrics.get("performance", {})
            social = metrics.get("social_emergence", {})
            resource = metrics.get("resource_efficiency", {})
            
            avg_rewards.append(performance.get("avg_reward", 0))
            reward_stabilities.append(performance.get("reward_stability", 0))
            cooperation_rates.append(social.get("cooperation_rate", 0))
            efficiency_scores.append(resource.get("efficiency_score", 0))
        
        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Average Rewards
        bars1 = ax1.bar(exp_names, avg_rewards, color=[self.colors.get(name.split('\n')[0], "gray") for name in exp_names])
        ax1.set_title("Average Reward per Episode")
        ax1.set_ylabel("Average Reward")
        ax1.tick_params(axis='x', rotation=45)
        
        # Reward Stability
        bars2 = ax2.bar(exp_names, reward_stabilities, color=[self.colors.get(name.split('\n')[0], "gray") for name in exp_names])
        ax2.set_title("Reward Stability")
        ax2.set_ylabel("Stability Score")
        ax2.tick_params(axis='x', rotation=45)
        
        # Cooperation Rate
        bars3 = ax3.bar(exp_names, cooperation_rates, color=[self.colors.get(name.split('\n')[0], "gray") for name in exp_names])
        ax3.set_title("Cooperation Rate")
        ax3.set_ylabel("Rate")
        ax3.tick_params(axis='x', rotation=45)
        
        # Efficiency Score
        bars4 = ax4.bar(exp_names, efficiency_scores, color=[self.colors.get(name.split('\n')[0], "gray") for name in exp_names])
        ax4.set_title("Resource Efficiency")
        ax4.set_ylabel("Efficiency Score")
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_social_emergence(self, experiments: List[Dict[str, Any]], 
                            save_path: Optional[str] = None) -> None:
        """
        Plot social emergence metrics.
        
        Args:
            experiments: List of experiment results
            save_path: Path to save the plot
        """
        plt.figure(figsize=self.figsize)
        
        # Prepare data for social metrics
        exp_names = []
        formation_events = []
        cooperation_instances = []
        social_activity_rates = []
        
        for exp in experiments:
            exp_type = exp.get("metadata", {}).get("type", "unknown")
            task_name = exp.get("metadata", {}).get("task_name", "unknown")
            exp_name = f"{exp_type}_{task_name}"
            exp_names.append(exp_name)
            
            social_metrics = exp.get("final_metrics", {}).get("social_emergence", {})
            formation_events.append(social_metrics.get("coalition_formation_events", 0))
            cooperation_instances.append(social_metrics.get("cooperation_instances", 0))
            social_activity_rates.append(social_metrics.get("social_activity_rate", 0))
        
        # Create grouped bar chart
        x = np.arange(len(exp_names))
        width = 0.25
        
        plt.bar(x - width, formation_events, width, label='Coalition Formation Events')
        plt.bar(x, cooperation_instances, width, label='Cooperation Instances')
        plt.bar(x + width, [rate * 100 for rate in social_activity_rates], width, label='Social Activity Rate (%)')
        
        plt.xlabel('Experiments')
        plt.ylabel('Count / Rate')
        plt.title('Social Emergence Metrics')
        plt.xticks(x, exp_names, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_agent_performance(self, experiment: Dict[str, Any], 
                             save_path: Optional[str] = None) -> None:
        """
        Plot individual agent performance within an experiment.
        
        Args:
            experiment: Single experiment results
            save_path: Path to save the plot
        """
        agent_metrics = experiment.get("final_metrics", {}).get("agent_performance", {})
        
        if not agent_metrics:
            print("No agent performance data available")
            return
        
        # Prepare data
        agent_names = list(agent_metrics.keys())
        avg_rewards = [metrics["avg_reward"] for metrics in agent_metrics.values()]
        total_rewards = [metrics["total_reward"] for metrics in agent_metrics.values()]
        episode_counts = [metrics["episode_count"] for metrics in agent_metrics.values()]
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Average rewards
        bars1 = ax1.bar(agent_names, avg_rewards)
        ax1.set_title("Average Reward per Agent")
        ax1.set_ylabel("Average Reward")
        ax1.tick_params(axis='x', rotation=45)
        
        # Total rewards
        bars2 = ax2.bar(agent_names, total_rewards)
        ax2.set_title("Total Rewards per Agent")
        ax2.set_ylabel("Total Reward")
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_comparison_plots(self, experiments: List[Dict[str, Any]], 
                              output_dir: str = "plots") -> Dict[str, str]:
        """
        Create a complete set of comparison plots.
        
        Args:
            experiments: List of experiment results
            output_dir: Directory to save plots
            
        Returns:
            Dictionary mapping plot names to file paths
        """
        os.makedirs(output_dir, exist_ok=True)
        
        plot_paths = {}
        
        # Learning curves
        learning_path = os.path.join(output_dir, "learning_curves.png")
        self.plot_learning_curves(experiments, learning_path)
        plot_paths["learning_curves"] = learning_path
        
        # Performance comparison
        performance_path = os.path.join(output_dir, "performance_comparison.png")
        self.plot_performance_comparison(experiments, performance_path)
        plot_paths["performance_comparison"] = performance_path
        
        # Social emergence
        social_path = os.path.join(output_dir, "social_emergence.png")
        self.plot_social_emergence(experiments, social_path)
        plot_paths["social_emergence"] = social_path
        
        # Individual agent plots for each experiment
        for i, exp in enumerate(experiments):
            exp_name = f"exp_{i}_{exp.get('metadata', {}).get('type', 'unknown')}"
            agent_path = os.path.join(output_dir, f"agent_performance_{exp_name}.png")
            self.plot_agent_performance(exp, agent_path)
            plot_paths[f"agent_performance_{exp_name}"] = agent_path
        
        return plot_paths
    
    def _compute_moving_average(self, data: List[float], window: int) -> List[float]:
        """Compute moving average."""
        if len(data) < window:
            return data
        
        moving_avg = []
        for i in range(window - 1, len(data)):
            avg = np.mean(data[i - window + 1:i + 1])
            moving_avg.append(avg)
        
        return moving_avg
    
    def plot_resource_usage(self, experiment: Dict[str, Any], 
                          save_path: Optional[str] = None) -> None:
        """
        Plot resource usage patterns.
        
        Args:
            experiment: Experiment results
            save_path: Path to save the plot
        """
        resource_metrics = experiment.get("final_metrics", {}).get("resource_efficiency", {})
        
        if not resource_metrics:
            print("No resource efficiency data available")
            return
        
        # Create pie chart of resource gathering
        plt.figure(figsize=(10, 5))
        
        # This would need to be expanded based on actual resource data structure
        efficiency_score = resource_metrics.get("efficiency_score", 0)
        waste_rate = resource_metrics.get("waste_rate", 0)
        
        plt.subplot(1, 2, 1)
        plt.bar(["Efficiency", "Waste Rate"], [efficiency_score, waste_rate])
        plt.title("Resource Usage Metrics")
        plt.ylabel("Score/Rate")
        
        plt.subplot(1, 2, 2)
        total_gathered = resource_metrics.get("total_resources_gathered", 0)
        total_crafted = resource_metrics.get("total_items_crafted", 0)
        plt.bar(["Gathered", "Crafted"], [total_gathered, total_crafted])
        plt.title("Total Resource Activity")
        plt.ylabel("Count")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()