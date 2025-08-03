"""
Base LLM Agent for AdaSociety

This module provides the base class for all LLM-based agents.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import json


class BaseLLMAgent(ABC):
    """
    Abstract base class for all LLM-based agents in AdaSociety.
    """
    
    def __init__(self, agent_name: str, agent_id: str, model_name: str = "gpt-4o"):
        """
        Initialize the base LLM agent.
        
        Args:
            agent_name: Name of the agent (e.g., "carpenter_0")
            agent_id: Unique identifier for the agent
            model_name: Name of the LLM model to use
        """
        self.agent_name = agent_name
        self.agent_id = agent_id
        self.model_name = model_name
        
        # State tracking
        self.step_count = 0
        self.action_history = []
        self.observation_history = []
        
    @abstractmethod
    def get_action(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get an action from the agent given an observation.
        
        Args:
            observation: Current observation from the environment
            
        Returns:
            Action dictionary to be executed in the environment
        """
        pass
    
    @abstractmethod
    def process_observation(self, observation: Dict[str, Any]) -> str:
        """
        Process the observation into a format suitable for the LLM.
        
        Args:
            observation: Raw observation from AdaSociety
            
        Returns:
            Formatted observation string for the LLM
        """
        pass
    
    def parse_action_response(self, response: str) -> Dict[str, Any]:
        """
        Parse the LLM response into a valid AdaSociety action.
        
        Args:
            response: Raw response from the LLM
            
        Returns:
            Parsed action dictionary
        """
        # Basic parsing logic - this should be overridden by subclasses
        try:
            # Look for action patterns in the response
            lines = response.strip().split('\n')
            for line in lines:
                if line.startswith('Plan:'):
                    action_text = line.replace('Plan:', '').strip()
                    return self._parse_action_text(action_text)
            
            # Fallback: no action
            return {"action": "no_act"}
            
        except Exception as e:
            print(f"Error parsing action response: {e}")
            return {"action": "no_act"}
    
    def _parse_action_text(self, action_text: str) -> Dict[str, Any]:
        """
        Parse action text into a valid action dictionary.
        
        Args:
            action_text: Text description of the action
            
        Returns:
            Action dictionary
        """
        action_text = action_text.upper().strip()
        
        # Movement actions
        if "EXPLORE MAP" in action_text:
            return {"action": "move_up"}  # Simplified exploration
        elif "MOVE UP" in action_text:
            return {"action": "move_up"}
        elif "MOVE DOWN" in action_text:
            return {"action": "move_down"}
        elif "MOVE LEFT" in action_text:
            return {"action": "move_left"}
        elif "MOVE RIGHT" in action_text:
            return {"action": "move_right"}
        
        # Resource actions
        elif "GATHER" in action_text or "PICK" in action_text:
            # Extract resource type and amount
            parts = action_text.split()
            resource_name = None
            amount = 1
            
            for i, part in enumerate(parts):
                if part.isdigit():
                    amount = int(part)
                elif part in ["WOOD", "STONE", "IRON", "COAL", "TORCH", "HAMMER"]:
                    resource_name = part.lower()
            
            if resource_name:
                return {
                    "action": "pick_by_name",
                    "kwargs": {"resource_name": resource_name}
                }
        
        # Crafting actions
        elif "CRAFT" in action_text and "HAMMER" in action_text:
            return {"action": "produce"}
        elif "DUMP" in action_text and "HAMMER" in action_text:
            return {
                "action": "dump_by_name",
                "kwargs": {"resource_name": "hammer"}
            }
        
        # Default action
        return {"action": "no_act"}
    
    def update_history(self, observation: Dict[str, Any], action: Dict[str, Any]):
        """
        Update the agent's history with the latest observation and action.
        
        Args:
            observation: Latest observation
            action: Action taken
        """
        self.step_count += 1
        self.observation_history.append(observation)
        self.action_history.append(action)
        
        # Keep only recent history to avoid memory issues
        max_history = 100
        if len(self.observation_history) > max_history:
            self.observation_history = self.observation_history[-max_history:]
            self.action_history = self.action_history[-max_history:]
    
    def reset(self):
        """Reset the agent's state for a new episode."""
        self.step_count = 0
        self.action_history.clear()
        self.observation_history.clear()