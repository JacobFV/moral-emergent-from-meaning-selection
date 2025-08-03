"""
PPO Agent for AdaSociety

This module implements a Proximal Policy Optimization (PPO) agent
for the AdaSociety environment.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from typing import Dict, Any, Tuple, List
from .base_drl_agent import BaseDRLAgent


class PPONetwork(nn.Module):
    """Neural network for PPO agent."""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super(PPONetwork, self).__init__()
        
        # Shared layers
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Policy head (actor)
        self.policy_head = nn.Linear(hidden_dim, output_dim)
        
        # Value head (critic)
        self.value_head = nn.Linear(hidden_dim, 1)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (action_logits, value)
        """
        shared_features = self.shared_layers(x)
        action_logits = self.policy_head(shared_features)
        value = self.value_head(shared_features)
        return action_logits, value


class PPOAgent(BaseDRLAgent):
    """
    PPO agent implementation for AdaSociety.
    """
    
    def __init__(self, agent_name: str, agent_id: str,
                 observation_space: Dict[str, Any], action_space: Dict[str, Any],
                 learning_rate: float = 3e-4, gamma: float = 0.99,
                 epsilon: float = 0.2, value_coeff: float = 0.5,
                 entropy_coeff: float = 0.01, hidden_dim: int = 256,
                 device: str = "cpu"):
        """
        Initialize the PPO agent.
        
        Args:
            agent_name: Name of the agent
            agent_id: Unique identifier
            observation_space: Environment observation space
            action_space: Environment action space
            learning_rate: Learning rate for optimization
            gamma: Discount factor
            epsilon: PPO clipping parameter
            value_coeff: Value loss coefficient
            entropy_coeff: Entropy bonus coefficient
            hidden_dim: Hidden layer dimension
            device: Device to run on
        """
        super().__init__(agent_name, agent_id, observation_space, action_space, device)
        
        # PPO hyperparameters
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.value_coeff = value_coeff
        self.entropy_coeff = entropy_coeff
        
        # Network setup
        self.input_dim = 14  # Based on our observation preprocessing
        self.output_dim = self.get_action_space_size()
        
        self.network = PPONetwork(self.input_dim, hidden_dim, self.output_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)
        
        # Experience buffer
        self.memory = {
            "observations": [],
            "actions": [],
            "rewards": [],
            "values": [],
            "log_probs": [],
            "dones": []
        }
        
    def get_action(self, observation: Dict[str, Any], epsilon: float = 0.0) -> Tuple[Dict[str, Any], Any]:
        """
        Get an action using the PPO policy.
        
        Args:
            observation: Current observation
            epsilon: Exploration parameter (not used in PPO)
            
        Returns:
            Tuple of (action_dict, action_info)
        """
        # Preprocess observation
        obs_tensor = self.preprocess_observation(observation).unsqueeze(0)
        
        with torch.no_grad():
            action_logits, value = self.network(obs_tensor)
            
            # Create action distribution
            action_dist = Categorical(logits=action_logits)
            
            if self.training:
                # Sample action during training
                action = action_dist.sample()
            else:
                # Use greedy action during evaluation
                action = torch.argmax(action_logits, dim=-1)
            
            # Get log probability and value
            log_prob = action_dist.log_prob(action)
            
        action_idx = action.item()
        action_dict = self.action_to_dict(action_idx)
        
        # Store additional info for training
        action_info = {
            "action_idx": action_idx,
            "log_prob": log_prob.item(),
            "value": value.item(),
            "observation_tensor": obs_tensor.squeeze(0)
        }
        
        return action_dict, action_info
    
    def store_experience(self, observation_tensor: torch.Tensor, action_idx: int,
                        reward: float, value: float, log_prob: float, done: bool):
        """Store experience in memory buffer."""
        self.memory["observations"].append(observation_tensor)
        self.memory["actions"].append(action_idx)
        self.memory["rewards"].append(reward)
        self.memory["values"].append(value)
        self.memory["log_probs"].append(log_prob)
        self.memory["dones"].append(done)
    
    def update(self, experiences: Dict[str, Any] = None) -> Dict[str, float]:
        """
        Update the PPO agent using collected experiences.
        
        Args:
            experiences: Optional external experiences (uses internal memory if None)
            
        Returns:
            Dictionary of training metrics
        """
        if len(self.memory["observations"]) < 2:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        
        # Convert memory to tensors
        observations = torch.stack(self.memory["observations"]).to(self.device)
        actions = torch.LongTensor(self.memory["actions"]).to(self.device)
        rewards = torch.FloatTensor(self.memory["rewards"]).to(self.device)
        old_values = torch.FloatTensor(self.memory["values"]).to(self.device)
        old_log_probs = torch.FloatTensor(self.memory["log_probs"]).to(self.device)
        dones = torch.BoolTensor(self.memory["dones"]).to(self.device)
        
        # Compute returns and advantages
        returns = self._compute_returns(rewards, old_values, dones)
        advantages = returns - old_values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        for _ in range(4):  # Multiple epochs
            # Forward pass
            action_logits, values = self.network(observations)
            action_dist = Categorical(logits=action_logits)
            
            new_log_probs = action_dist.log_prob(actions)
            entropy = action_dist.entropy().mean()
            
            # Compute losses
            ratio = torch.exp(new_log_probs - old_log_probs)
            clipped_ratio = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon)
            
            policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
            value_loss = F.mse_loss(values.squeeze(), returns)
            
            total_loss = policy_loss + self.value_coeff * value_loss - self.entropy_coeff * entropy
            
            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
            self.optimizer.step()
        
        # Clear memory
        self._clear_memory()
        
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item()
        }
    
    def _compute_returns(self, rewards: torch.Tensor, values: torch.Tensor, 
                        dones: torch.Tensor) -> torch.Tensor:
        """Compute discounted returns."""
        returns = torch.zeros_like(rewards)
        running_return = 0
        
        for t in reversed(range(len(rewards))):
            if dones[t]:
                running_return = 0
            running_return = rewards[t] + self.gamma * running_return
            returns[t] = running_return
        
        return returns
    
    def _clear_memory(self):
        """Clear the experience memory."""
        for key in self.memory:
            self.memory[key].clear()
    
    def save_model(self, filepath: str) -> None:
        """Save the agent's model."""
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'hyperparameters': {
                'learning_rate': self.learning_rate,
                'gamma': self.gamma,
                'epsilon': self.epsilon,
                'value_coeff': self.value_coeff,
                'entropy_coeff': self.entropy_coeff
            }
        }, filepath)
    
    def load_model(self, filepath: str) -> None:
        """Load the agent's model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    def reset_episode(self) -> None:
        """Reset for new episode."""
        super().reset_episode()
        self._clear_memory()