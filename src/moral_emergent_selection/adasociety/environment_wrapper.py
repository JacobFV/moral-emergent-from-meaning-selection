"""
AdaSociety Environment Wrapper

This module provides a clean interface to the AdaSociety environment
for easy integration with different agent types.
"""

import os
import sys
import json
from typing import Dict, Any, Tuple, List, Optional
import numpy as np

# Add the AdaSociety project path for imports
adasociety_project_path = os.path.join(os.path.dirname(__file__), 'project')
if adasociety_project_path not in sys.path:
    sys.path.insert(0, adasociety_project_path)

try:
    from tasks.llm.llm_env_wrapper import LLMEnvWrapper
except ImportError:
    # Create a simple mock environment for testing if AdaSociety imports fail
    class LLMEnvWrapper:
        def __init__(self):
            self.agent_names = ["carpenter_0", "miner_0"]
            
        def reset(self):
            obs = {name: {"Map": {"resources": [], "events": [], "players": []}, "Player": {"inventory": []}} for name in self.agent_names}
            info = {name: {} for name in self.agent_names}
            return obs, info
            
        def step(self, actions):
            obs = {name: {"Map": {"resources": [], "events": [], "players": []}, "Player": {"inventory": []}} for name in self.agent_names}
            rewards = {name: 0.0 for name in self.agent_names}
            dones = {name: False for name in self.agent_names}
            infos = {name: {} for name in self.agent_names}
            return obs, rewards, dones, infos


class AdaSocietyWrapper:
    """
    A clean wrapper around the AdaSociety environment that provides
    a standardized interface for both LLM and DRL agents.
    """
    
    def __init__(self, task_name: str = "social_structure_unconnected", 
                 config_path: Optional[str] = None):
        """
        Initialize the AdaSociety environment wrapper.
        
        Args:
            task_name: Name of the task to run
            config_path: Optional path to custom config file
        """
        self.task_name = task_name
        self.config_path = config_path
        
        # Initialize the environment
        self.env = LLMEnvWrapper()
        
        # Store environment info
        self.agent_names = []
        self.num_agents = 0
        self.episode_length = 0
        
    def reset(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Reset the environment and return initial observations."""
        obs, info = self.env.reset()
        
        # Extract agent information
        self.agent_names = list(info.keys())
        self.num_agents = len(self.agent_names)
        
        return obs, info
    
    def step(self, actions: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, float], 
                                                    Dict[str, bool], Dict[str, Any]]:
        """
        Take a step in the environment.
        
        Args:
            actions: Dictionary mapping agent names to their actions
            
        Returns:
            observations, rewards, dones, infos
        """
        return self.env.step(actions)
    
    def get_agent_names(self) -> List[str]:
        """Get the names of all agents in the environment."""
        return self.agent_names.copy()
    
    def get_observation_space(self) -> Dict[str, Any]:
        """Get the observation space structure."""
        # This would need to be implemented based on AdaSociety's observation format
        return {}
    
    def get_action_space(self) -> Dict[str, Any]:
        """Get the action space structure."""
        # This would need to be implemented based on AdaSociety's action format
        return {}
    
    def render(self) -> None:
        """Render the environment."""
        if hasattr(self.env, 'render'):
            self.env.render()
    
    def close(self) -> None:
        """Close the environment."""
        if hasattr(self.env, 'close'):
            self.env.close()
    
    def get_task_info(self) -> Dict[str, Any]:
        """Get information about the current task."""
        if hasattr(self.env, 'env_handler') and hasattr(self.env.env_handler, 'config_loader'):
            return self.env.env_handler.config_loader.config.task
        return {}