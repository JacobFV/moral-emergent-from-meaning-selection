"""
Rainbow DQN Agent for AdaSociety

This module implements a simplified Rainbow DQN agent for the AdaSociety environment.
Rainbow DQN combines multiple improvements to DQN including:
- Double DQN
- Dueling DQN
- Prioritized Experience Replay
- Noisy Networks
- Distributional RL
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from typing import Dict, Any, Tuple, List
from collections import deque, namedtuple
from .base_drl_agent import BaseDRLAgent


Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class NoisyLinear(nn.Module):
    """Noisy linear layer for exploration."""
    
    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5):
        super(NoisyLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init
        
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
        
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))
        
        self.reset_parameters()
        self.reset_noise()
    
    def reset_parameters(self):
        """Reset parameters."""
        mu_range = 1 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / np.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / np.sqrt(self.out_features))
    
    def _scale_noise(self, size: int) -> torch.Tensor:
        """Generate scaled noise."""
        x = torch.randn(size)
        return x.sign().mul_(x.abs().sqrt_())
    
    def reset_noise(self):
        """Reset noise."""
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        if self.training:
            return F.linear(x, self.weight_mu + self.weight_sigma * self.weight_epsilon,
                          self.bias_mu + self.bias_sigma * self.bias_epsilon)
        else:
            return F.linear(x, self.weight_mu, self.bias_mu)


class DuelingNetwork(nn.Module):
    """Dueling network architecture with noisy layers."""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_atoms: int = 51):
        super(DuelingNetwork, self).__init__()
        self.num_atoms = num_atoms
        self.output_dim = output_dim
        
        # Shared layers
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Value stream
        self.value_stream = nn.Sequential(
            NoisyLinear(hidden_dim, hidden_dim),
            nn.ReLU(),
            NoisyLinear(hidden_dim, num_atoms)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            NoisyLinear(hidden_dim, hidden_dim),
            nn.ReLU(),
            NoisyLinear(hidden_dim, output_dim * num_atoms)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        shared_features = self.shared_layers(x)
        
        # Value and advantage
        value = self.value_stream(shared_features).view(-1, 1, self.num_atoms)
        advantage = self.advantage_stream(shared_features).view(-1, self.output_dim, self.num_atoms)
        
        # Combine using dueling architecture
        q_dist = value + advantage - advantage.mean(dim=1, keepdim=True)
        return F.softmax(q_dist, dim=-1)
    
    def reset_noise(self):
        """Reset noise in noisy layers."""
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()


class PrioritizedReplayBuffer:
    """Prioritized experience replay buffer."""
    
    def __init__(self, capacity: int, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.pos = 0
        self.priorities = np.zeros((capacity,), dtype=np.float32)
    
    def add(self, state, action, reward, next_state, done, priority=None):
        """Add experience to buffer."""
        max_prio = self.priorities.max() if self.buffer else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        
        self.buffer[self.pos] = Experience(state, action, reward, next_state, done)
        self.priorities[self.pos] = max_prio if priority is None else priority
        
        self.pos = (self.pos + 1) % self.capacity
    
    def sample(self, batch_size: int, beta: float = 0.4):
        """Sample batch with prioritized sampling."""
        if len(self.buffer) < batch_size:
            return None
        
        priorities = self.priorities[:len(self.buffer)]
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        experiences = [self.buffer[idx] for idx in indices]
        
        # Importance sampling weights
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()
        
        return experiences, indices, weights
    
    def update_priorities(self, indices, priorities):
        """Update priorities for sampled experiences."""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
    
    def __len__(self):
        return len(self.buffer)


class RainbowAgent(BaseDRLAgent):
    """
    Rainbow DQN agent implementation for AdaSociety.
    """
    
    def __init__(self, agent_name: str, agent_id: str,
                 observation_space: Dict[str, Any], action_space: Dict[str, Any],
                 learning_rate: float = 6.25e-5, gamma: float = 0.99,
                 epsilon: float = 0.1, buffer_size: int = 100000,
                 batch_size: int = 32, target_update_freq: int = 8000,
                 num_atoms: int = 51, v_min: float = -10, v_max: float = 10,
                 alpha: float = 0.5, beta: float = 0.4, hidden_dim: int = 512,
                 device: str = "cpu"):
        """
        Initialize the Rainbow agent.
        
        Args:
            agent_name: Name of the agent
            agent_id: Unique identifier
            observation_space: Environment observation space
            action_space: Environment action space
            learning_rate: Learning rate
            gamma: Discount factor
            epsilon: Exploration parameter
            buffer_size: Replay buffer size
            batch_size: Training batch size
            target_update_freq: Frequency of target network updates
            num_atoms: Number of atoms for distributional RL
            v_min: Minimum value for value distribution
            v_max: Maximum value for value distribution
            alpha: Prioritized replay alpha parameter
            beta: Prioritized replay beta parameter
            hidden_dim: Hidden layer dimension
            device: Device to run on
        """
        super().__init__(agent_name, agent_id, observation_space, action_space, device)
        
        # Rainbow hyperparameters
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.alpha = alpha
        self.beta = beta
        
        # Network setup
        self.input_dim = 14  # Based on our observation preprocessing
        self.output_dim = self.get_action_space_size()
        
        self.online_network = DuelingNetwork(self.input_dim, hidden_dim, self.output_dim, num_atoms).to(self.device)
        self.target_network = DuelingNetwork(self.input_dim, hidden_dim, self.output_dim, num_atoms).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = PrioritizedReplayBuffer(buffer_size, alpha)
        
        # Value distribution support
        self.register_buffer('supports', torch.linspace(v_min, v_max, num_atoms).to(self.device))
        self.delta_z = (v_max - v_min) / (num_atoms - 1)
        
        # Training state
        self.update_count = 0
    
    def register_buffer(self, name: str, tensor: torch.Tensor):
        """Register a buffer tensor."""
        setattr(self, name, tensor)
    
    def get_action(self, observation: Dict[str, Any], epsilon: float = 0.0) -> Tuple[Dict[str, Any], Any]:
        """
        Get an action using the Rainbow policy.
        
        Args:
            observation: Current observation
            epsilon: Exploration parameter (not used due to noisy networks)
            
        Returns:
            Tuple of (action_dict, action_info)
        """
        # Preprocess observation
        obs_tensor = self.preprocess_observation(observation).unsqueeze(0)
        
        with torch.no_grad():
            # Get Q-value distribution
            q_dist = self.online_network(obs_tensor)
            
            # Compute Q-values
            q_values = (q_dist * self.supports).sum(dim=-1)
            
            if self.training and np.random.random() < self.epsilon:
                # Random action for exploration
                action_idx = np.random.randint(self.output_dim)
            else:
                # Greedy action
                action_idx = q_values.argmax().item()
        
        action_dict = self.action_to_dict(action_idx)
        
        action_info = {
            "action_idx": action_idx,
            "q_values": q_values.cpu().numpy(),
            "observation_tensor": obs_tensor.squeeze(0)
        }
        
        return action_dict, action_info
    
    def store_experience(self, state: torch.Tensor, action: int, reward: float,
                        next_state: torch.Tensor, done: bool):
        """Store experience in replay buffer."""
        self.replay_buffer.add(state.cpu(), action, reward, next_state.cpu(), done)
    
    def update(self, experiences: Dict[str, Any] = None) -> Dict[str, float]:
        """
        Update the Rainbow agent.
        
        Args:
            experiences: External experiences (not used, uses replay buffer)
            
        Returns:
            Training metrics
        """
        if len(self.replay_buffer) < self.batch_size:
            return {"loss": 0.0}
        
        # Sample from replay buffer
        batch_data = self.replay_buffer.sample(self.batch_size, self.beta)
        if batch_data is None:
            return {"loss": 0.0}
        
        experiences, indices, weights = batch_data
        
        # Prepare batch tensors
        states = torch.stack([exp.state for exp in experiences]).to(self.device)
        actions = torch.LongTensor([exp.action for exp in experiences]).to(self.device)
        rewards = torch.FloatTensor([exp.reward for exp in experiences]).to(self.device)
        next_states = torch.stack([exp.next_state for exp in experiences]).to(self.device)
        dones = torch.BoolTensor([exp.done for exp in experiences]).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        
        # Current Q-value distributions
        current_q_dist = self.online_network(states)
        current_q_dist = current_q_dist[range(self.batch_size), actions]
        
        # Next Q-value distributions (Double DQN)
        with torch.no_grad():
            next_q_dist = self.online_network(next_states)
            next_actions = (next_q_dist * self.supports).sum(dim=-1).argmax(dim=-1)
            
            target_q_dist = self.target_network(next_states)
            target_q_dist = target_q_dist[range(self.batch_size), next_actions]
            
            # Compute target distribution
            target_support = rewards.unsqueeze(-1) + self.gamma * self.supports.unsqueeze(0) * (~dones).unsqueeze(-1)
            target_support = target_support.clamp(self.v_min, self.v_max)
            
            # Distribute target support
            b = (target_support - self.v_min) / self.delta_z
            l = b.floor().long()
            u = b.ceil().long()
            
            target_q_dist_projected = torch.zeros_like(target_q_dist)
            for i in range(self.batch_size):
                for j in range(self.num_atoms):
                    if l[i, j] == u[i, j]:
                        target_q_dist_projected[i, l[i, j]] += target_q_dist[i, j]
                    else:
                        target_q_dist_projected[i, l[i, j]] += target_q_dist[i, j] * (u[i, j] - b[i, j])
                        target_q_dist_projected[i, u[i, j]] += target_q_dist[i, j] * (b[i, j] - l[i, j])
        
        # Compute loss
        loss = -(target_q_dist_projected * current_q_dist.log()).sum(dim=-1)
        loss = (weights * loss).mean()
        
        # Update priorities
        td_errors = loss.detach().cpu().numpy()
        self.replay_buffer.update_priorities(indices, td_errors + 1e-6)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), 10)
        self.optimizer.step()
        
        # Reset noise
        self.online_network.reset_noise()
        self.target_network.reset_noise()
        
        # Update target network
        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())
        
        return {"loss": loss.item()}
    
    def save_model(self, filepath: str) -> None:
        """Save the agent's model."""
        torch.save({
            'online_network_state_dict': self.online_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'hyperparameters': {
                'learning_rate': self.learning_rate,
                'gamma': self.gamma,
                'num_atoms': self.num_atoms,
                'v_min': self.v_min,
                'v_max': self.v_max
            }
        }, filepath)
    
    def load_model(self, filepath: str) -> None:
        """Load the agent's model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.online_network.load_state_dict(checkpoint['online_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])