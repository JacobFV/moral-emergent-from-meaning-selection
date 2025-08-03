"""
Metrics Collector for AdaSociety Experiments

This module collects and computes various metrics for evaluating
agent performance in AdaSociety.
"""

import numpy as np
from typing import Dict, Any, List, Optional
from collections import defaultdict, deque


class MetricsCollector:
    """
    Collects and computes metrics for AdaSociety experiments.
    """
    
    def __init__(self, window_size: int = 100):
        """
        Initialize the metrics collector.
        
        Args:
            window_size: Size of rolling window for computing moving averages
        """
        self.window_size = window_size
        self.reset()
    
    def reset(self) -> None:
        """Reset all collected metrics."""
        self.episode_data = []
        
        # Rolling windows for moving averages
        self.reward_window = deque(maxlen=self.window_size)
        self.length_window = deque(maxlen=self.window_size)
        
        # Cumulative statistics
        self.total_episodes = 0
        self.total_steps = 0
        self.total_rewards = 0
        
        # Agent-specific metrics
        self.agent_metrics = defaultdict(lambda: {
            "total_reward": 0,
            "episode_count": 0,
            "avg_reward": 0
        })
        
        # Social emergence metrics
        self.coalition_metrics = {
            "formation_events": 0,
            "dissolution_events": 0,
            "max_coalition_size": 0,
            "cooperation_instances": 0
        }
        
        # Resource efficiency metrics
        self.resource_metrics = {
            "total_gathered": defaultdict(int),
            "total_crafted": defaultdict(int),
            "waste_events": 0,
            "efficiency_score": 0
        }
    
    def add_episode_data(self, episode_data: Dict[str, Any]) -> None:
        """
        Add data from a completed episode.
        
        Args:
            episode_data: Dictionary containing episode information
        """
        self.episode_data.append(episode_data)
        
        # Extract basic metrics
        episode_reward = episode_data.get("total_reward", 0)
        episode_length = episode_data.get("episode_length", 0)
        
        # Update rolling windows
        self.reward_window.append(episode_reward)
        self.length_window.append(episode_length)
        
        # Update cumulative stats
        self.total_episodes += 1
        self.total_steps += episode_length
        self.total_rewards += episode_reward
        
        # Update agent-specific metrics
        agent_rewards = episode_data.get("agent_rewards", {})
        for agent_name, reward in agent_rewards.items():
            self.agent_metrics[agent_name]["total_reward"] += reward
            self.agent_metrics[agent_name]["episode_count"] += 1
            self.agent_metrics[agent_name]["avg_reward"] = (
                self.agent_metrics[agent_name]["total_reward"] / 
                self.agent_metrics[agent_name]["episode_count"]
            )
        
        # Analyze episode for social emergence
        self._analyze_social_dynamics(episode_data)
        
        # Analyze resource usage
        self._analyze_resource_usage(episode_data)
    
    def _analyze_social_dynamics(self, episode_data: Dict[str, Any]) -> None:
        """Analyze social dynamics from episode data."""
        steps = episode_data.get("steps", [])
        
        for step_data in steps:
            # Look for coalition formation/dissolution in actions
            actions = step_data.get("actions", {})
            
            for agent_name, action in actions.items():
                action_type = action.get("action", "")
                
                # Count social actions
                if action_type == "add_relation":
                    self.coalition_metrics["formation_events"] += 1
                elif action_type == "remove_relation":
                    self.coalition_metrics["dissolution_events"] += 1
                elif action_type == "join_group":
                    self.coalition_metrics["formation_events"] += 1
                elif action_type == "quit_group":
                    self.coalition_metrics["dissolution_events"] += 1
                
                # Count cooperative behaviors (resource sharing, etc.)
                if action_type == "dump_by_name":
                    self.coalition_metrics["cooperation_instances"] += 1
    
    def _analyze_resource_usage(self, episode_data: Dict[str, Any]) -> None:
        """Analyze resource usage efficiency from episode data."""
        steps = episode_data.get("steps", [])
        
        for step_data in steps:
            actions = step_data.get("actions", {})
            
            for agent_name, action in actions.items():
                action_type = action.get("action", "")
                
                # Count resource gathering
                if action_type == "pick_by_name":
                    resource_name = action.get("kwargs", {}).get("resource_name", "unknown")
                    self.resource_metrics["total_gathered"][resource_name] += 1
                
                # Count crafting
                elif action_type == "produce":
                    self.resource_metrics["total_crafted"]["items"] += 1
                
                # Count waste (dumping valuable items)
                elif action_type == "dump_by_name":
                    resource_name = action.get("kwargs", {}).get("resource_name", "unknown")
                    if resource_name in ["hammer", "torch", "steel"]:  # Valuable items
                        self.resource_metrics["waste_events"] += 1
    
    def compute_final_metrics(self) -> Dict[str, Any]:
        """
        Compute final metrics summary.
        
        Returns:
            Dictionary of computed metrics
        """
        if self.total_episodes == 0:
            return {"error": "No episodes recorded"}
        
        # Basic performance metrics
        avg_reward = self.total_rewards / self.total_episodes
        avg_length = self.total_steps / self.total_episodes
        
        # Moving averages
        recent_avg_reward = np.mean(list(self.reward_window)) if self.reward_window else 0
        recent_avg_length = np.mean(list(self.length_window)) if self.length_window else 0
        
        # Stability metrics
        reward_std = np.std(list(self.reward_window)) if self.reward_window else 0
        length_std = np.std(list(self.length_window)) if self.length_window else 0
        
        # Learning progress (if we have enough episodes)
        learning_progress = 0
        if len(self.reward_window) >= 20:
            first_half = list(self.reward_window)[:len(self.reward_window)//2]
            second_half = list(self.reward_window)[len(self.reward_window)//2:]
            learning_progress = np.mean(second_half) - np.mean(first_half)
        
        # Social emergence metrics
        social_activity_rate = (
            (self.coalition_metrics["formation_events"] + 
             self.coalition_metrics["dissolution_events"]) / 
            max(self.total_steps, 1)
        )
        
        cooperation_rate = self.coalition_metrics["cooperation_instances"] / max(self.total_steps, 1)
        
        # Resource efficiency
        total_gathered = sum(self.resource_metrics["total_gathered"].values())
        total_crafted = sum(self.resource_metrics["total_crafted"].values())
        efficiency_score = total_crafted / max(total_gathered, 1)
        
        waste_rate = self.resource_metrics["waste_events"] / max(self.total_steps, 1)
        
        return {
            "performance": {
                "avg_reward": avg_reward,
                "avg_episode_length": avg_length,
                "recent_avg_reward": recent_avg_reward,
                "recent_avg_length": recent_avg_length,
                "reward_stability": 1 / (1 + reward_std),  # Higher is more stable
                "length_stability": 1 / (1 + length_std),
                "learning_progress": learning_progress
            },
            "social_emergence": {
                "social_activity_rate": social_activity_rate,
                "cooperation_rate": cooperation_rate,
                "coalition_formation_events": self.coalition_metrics["formation_events"],
                "coalition_dissolution_events": self.coalition_metrics["dissolution_events"],
                "cooperation_instances": self.coalition_metrics["cooperation_instances"]
            },
            "resource_efficiency": {
                "efficiency_score": efficiency_score,
                "waste_rate": waste_rate,
                "total_resources_gathered": total_gathered,
                "total_items_crafted": total_crafted,
                "waste_events": self.resource_metrics["waste_events"]
            },
            "agent_performance": dict(self.agent_metrics),
            "summary": {
                "total_episodes": self.total_episodes,
                "total_steps": self.total_steps,
                "total_rewards": self.total_rewards
            }
        }
    
    def get_episode_rewards(self) -> List[float]:
        """Get list of episode rewards."""
        return [ep.get("total_reward", 0) for ep in self.episode_data]
    
    def get_episode_lengths(self) -> List[int]:
        """Get list of episode lengths."""
        return [ep.get("episode_length", 0) for ep in self.episode_data]
    
    def get_moving_average_reward(self, window: int = 50) -> List[float]:
        """Get moving average of rewards."""
        rewards = self.get_episode_rewards()
        if len(rewards) < window:
            return rewards
        
        moving_avg = []
        for i in range(window - 1, len(rewards)):
            avg = np.mean(rewards[i - window + 1:i + 1])
            moving_avg.append(avg)
        
        return moving_avg
    
    def export_metrics(self) -> Dict[str, Any]:
        """Export all metrics for analysis."""
        return {
            "final_metrics": self.compute_final_metrics(),
            "episode_rewards": self.get_episode_rewards(),
            "episode_lengths": self.get_episode_lengths(),
            "moving_average_rewards": self.get_moving_average_reward(),
            "raw_episode_data": self.episode_data
        }