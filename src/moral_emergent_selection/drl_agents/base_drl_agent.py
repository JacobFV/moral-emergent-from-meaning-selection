"""
Base DRL Agent for AdaSociety

This module provides the base class for all Deep Reinforcement Learning agents.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn


class BaseDRLAgent(ABC):
    """
    Abstract base class for all DRL agents in AdaSociety.
    """
    
    def __init__(self, agent_name: str, agent_id: str, 
                 observation_space: Dict[str, Any], action_space: Dict[str, Any],
                 device: str = "cpu"):
        """
        Initialize the base DRL agent.
        
        Args:
            agent_name: Name of the agent
            agent_id: Unique identifier for the agent
            observation_space: Environment observation space
            action_space: Environment action space
            device: Device to run the agent on ("cpu" or "cuda")
        """
        self.agent_name = agent_name
        self.agent_id = agent_id
        self.observation_space = observation_space
        self.action_space = action_space
        self.device = torch.device(device)
        
        # Training state
        self.training = True
        self.step_count = 0
        self.episode_count = 0
        
        # Network and optimizer will be set by subclasses
        self.network = None
        self.optimizer = None
        
    @abstractmethod
    def get_action(self, observation: Dict[str, Any], epsilon: float = 0.0) -> Tuple[Dict[str, Any], Any]:
        """
        Get an action from the agent given an observation.
        
        Args:
            observation: Current observation from the environment
            epsilon: Exploration epsilon (for epsilon-greedy policies)
            
        Returns:
            Tuple of (action_dict, internal_action_representation)
        """
        pass
    
    @abstractmethod
    def update(self, experiences: Dict[str, Any]) -> Dict[str, float]:
        """
        Update the agent's policy based on experiences.
        
        Args:
            experiences: Dictionary containing training experiences
            
        Returns:
            Dictionary of training metrics
        """
        pass
    
    @abstractmethod
    def save_model(self, filepath: str) -> None:
        """Save the agent's model to disk."""
        pass
    
    @abstractmethod
    def load_model(self, filepath: str) -> None:
        """Load the agent's model from disk."""
        pass
    
    def preprocess_observation(self, observation: Dict[str, Any]) -> torch.Tensor:
        """
        Preprocess the observation into a format suitable for the neural network.
        
        Args:
            observation: Raw observation from AdaSociety
            
        Returns:
            Preprocessed observation tensor
        """
        # Basic preprocessing - extract key features
        features = []
        
        # Map information
        if "Map" in observation:
            map_info = observation["Map"]
            
            # Block grids (simplified to single values)
            if "block_grids" in map_info:
                grids = np.array(map_info["block_grids"])
                features.extend([
                    grids.sum(),  # Total blocks
                    grids.shape[0] * grids.shape[1],  # Total grid size
                ])
            else:
                features.extend([0.0, 0.0])
            
            # Resources
            if "resources" in map_info:
                resources = map_info["resources"]
                resource_counts = {"wood": 0, "stone": 0, "coal": 0, "iron": 0}
                for res in resources:
                    name = res["name"].lower()
                    amount = res.get("amount", res.get("num", 1))
                    if name in resource_counts:
                        resource_counts[name] += amount
                features.extend(list(resource_counts.values()))
            else:
                features.extend([0.0, 0.0, 0.0, 0.0])
            
            # Events
            if "events" in map_info:
                events = map_info["events"]
                event_count = len(events)
                features.append(float(event_count))
            else:
                features.append(0.0)
            
            # Players
            if "players" in map_info:
                players = map_info["players"]
                player_count = len(players)
                features.append(float(player_count))
            else:
                features.append(0.0)
        else:
            # No map info - pad with zeros
            features.extend([0.0] * 8)
        
        # Player inventory
        if "Player" in observation:
            player_info = observation["Player"]
            if "inventory" in player_info:
                inventory = player_info["inventory"]
                inv_counts = {"wood": 0, "stone": 0, "coal": 0, "iron": 0, "hammer": 0, "torch": 0}
                for item in inventory:
                    name = item["name"].lower()
                    amount = item.get("amount", item.get("num", 1))
                    if name in inv_counts:
                        inv_counts[name] += amount
                features.extend(list(inv_counts.values()))
            else:
                features.extend([0.0] * 6)
        else:
            features.extend([0.0] * 6)
        
        # Convert to tensor
        feature_tensor = torch.FloatTensor(features).to(self.device)
        return feature_tensor
    
    def action_to_dict(self, action_idx: int) -> Dict[str, Any]:
        """
        Convert action index to AdaSociety action dictionary.
        
        Args:
            action_idx: Index of the action
            
        Returns:
            Action dictionary for AdaSociety
        """
        # Define action mapping
        action_map = {
            0: {"action": "no_act"},
            1: {"action": "move_up"},
            2: {"action": "move_down"},
            3: {"action": "move_left"},
            4: {"action": "move_right"},
            5: {"action": "pick_by_name", "kwargs": {"resource_name": "wood"}},
            6: {"action": "pick_by_name", "kwargs": {"resource_name": "stone"}},
            7: {"action": "pick_by_name", "kwargs": {"resource_name": "coal"}},
            8: {"action": "pick_by_name", "kwargs": {"resource_name": "iron"}},
            9: {"action": "produce"},  # Craft
            10: {"action": "dump_by_name", "kwargs": {"resource_name": "hammer"}},
        }
        
        return action_map.get(action_idx, {"action": "no_act"})
    
    def get_action_space_size(self) -> int:
        """Get the size of the action space."""
        return 11  # Number of discrete actions
    
    def set_training_mode(self, training: bool) -> None:
        """Set the agent's training mode."""
        self.training = training
        if self.network:
            self.network.train(training)
    
    def reset_episode(self) -> None:
        """Reset agent state for new episode."""
        self.episode_count += 1