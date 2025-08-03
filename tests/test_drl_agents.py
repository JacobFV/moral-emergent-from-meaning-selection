"""
Tests for DRL agents.
"""

import unittest
import torch
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from moral_emergent_selection.drl_agents.base_drl_agent import BaseDRLAgent
from moral_emergent_selection.drl_agents.ppo_agent import PPOAgent
from moral_emergent_selection.drl_agents.rainbow_agent import RainbowAgent


class TestBaseDRLAgent(unittest.TestCase):
    """Test the base DRL agent class."""
    
    def setUp(self):
        """Set up test fixtures."""
        class TestDRLAgent(BaseDRLAgent):
            def get_action(self, observation, epsilon=0.0):
                return {"action": "no_act"}, 0
            
            def update(self, experiences=None):
                return {"loss": 0.0}
            
            def save_model(self, filepath):
                pass
            
            def load_model(self, filepath):
                pass
        
        self.agent = TestDRLAgent("test_agent", "test_id", {}, {})
    
    def test_initialization(self):
        """Test agent initialization."""
        self.assertEqual(self.agent.agent_name, "test_agent")
        self.assertEqual(self.agent.agent_id, "test_id")
        self.assertEqual(self.agent.step_count, 0)
        self.assertEqual(self.agent.episode_count, 0)
        self.assertTrue(self.agent.training)
    
    def test_observation_preprocessing(self):
        """Test observation preprocessing."""
        observation = {
            "Map": {
                "block_grids": [[1, 0], [0, 1]],
                "resources": [{"name": "wood", "amount": 3}],
                "events": [{"name": "hammer_craft"}],
                "players": [{"name": "agent_1"}]
            },
            "Player": {
                "inventory": [{"name": "stone", "num": 2}]
            }
        }
        
        obs_tensor = self.agent.preprocess_observation(observation)
        
        self.assertIsInstance(obs_tensor, torch.Tensor)
        self.assertEqual(obs_tensor.shape[0], 14)  # Expected feature dimension
        self.assertEqual(obs_tensor.device, self.agent.device)
    
    def test_action_conversion(self):
        """Test action index to dictionary conversion."""
        # Test no action
        action_dict = self.agent.action_to_dict(0)
        self.assertEqual(action_dict["action"], "no_act")
        
        # Test movement
        action_dict = self.agent.action_to_dict(1)
        self.assertEqual(action_dict["action"], "move_up")
        
        # Test resource gathering
        action_dict = self.agent.action_to_dict(5)
        self.assertEqual(action_dict["action"], "pick_by_name")
        self.assertEqual(action_dict["kwargs"]["resource_name"], "wood")
        
        # Test crafting
        action_dict = self.agent.action_to_dict(9)
        self.assertEqual(action_dict["action"], "produce")
    
    def test_training_mode(self):
        """Test training mode setting."""
        self.assertTrue(self.agent.training)
        
        self.agent.set_training_mode(False)
        self.assertFalse(self.agent.training)
        
        self.agent.set_training_mode(True)
        self.assertTrue(self.agent.training)


class TestPPOAgent(unittest.TestCase):
    """Test the PPO agent class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.agent = PPOAgent("test_agent", "test_id", {}, {}, device="cpu")
    
    def test_initialization(self):
        """Test PPO agent initialization."""
        self.assertEqual(self.agent.agent_name, "test_agent")
        self.assertIsNotNone(self.agent.network)
        self.assertIsNotNone(self.agent.optimizer)
        self.assertEqual(self.agent.gamma, 0.99)
        self.assertEqual(self.agent.epsilon, 0.2)
    
    def test_network_forward(self):
        """Test network forward pass."""
        # Create dummy input
        dummy_input = torch.randn(1, 14)
        
        action_logits, value = self.agent.network(dummy_input)
        
        self.assertEqual(action_logits.shape, (1, self.agent.output_dim))
        self.assertEqual(value.shape, (1, 1))
    
    def test_get_action(self):
        """Test action selection."""
        observation = {
            "Map": {"resources": [], "events": [], "players": []},
            "Player": {"inventory": []}
        }
        
        action_dict, action_info = self.agent.get_action(observation)
        
        self.assertIn("action", action_dict)
        self.assertIn("action_idx", action_info)
        self.assertIn("log_prob", action_info)
        self.assertIn("value", action_info)
        self.assertIn("observation_tensor", action_info)
    
    def test_experience_storage(self):
        """Test experience storage."""
        obs_tensor = torch.randn(14)
        
        self.agent.store_experience(obs_tensor, 1, 1.0, 0.5, -0.1, False)
        
        self.assertEqual(len(self.agent.memory["observations"]), 1)
        self.assertEqual(len(self.agent.memory["actions"]), 1)
        self.assertEqual(len(self.agent.memory["rewards"]), 1)


class TestRainbowAgent(unittest.TestCase):
    """Test the Rainbow DQN agent class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.agent = RainbowAgent("test_agent", "test_id", {}, {}, device="cpu")
    
    def test_initialization(self):
        """Test Rainbow agent initialization."""
        self.assertEqual(self.agent.agent_name, "test_agent")
        self.assertIsNotNone(self.agent.online_network)
        self.assertIsNotNone(self.agent.target_network)
        self.assertIsNotNone(self.agent.replay_buffer)
        self.assertEqual(self.agent.num_atoms, 51)
    
    def test_network_forward(self):
        """Test network forward pass."""
        # Create dummy input
        dummy_input = torch.randn(1, 14)
        
        q_dist = self.agent.online_network(dummy_input)
        
        expected_shape = (1, self.agent.output_dim, self.agent.num_atoms)
        self.assertEqual(q_dist.shape, expected_shape)
        
        # Check that distributions sum to 1
        dist_sums = q_dist.sum(dim=-1)
        self.assertTrue(torch.allclose(dist_sums, torch.ones_like(dist_sums), atol=1e-6))
    
    def test_get_action(self):
        """Test action selection."""
        observation = {
            "Map": {"resources": [], "events": [], "players": []},
            "Player": {"inventory": []}
        }
        
        action_dict, action_info = self.agent.get_action(observation)
        
        self.assertIn("action", action_dict)
        self.assertIn("action_idx", action_info)
        self.assertIn("q_values", action_info)
        self.assertIn("observation_tensor", action_info)
    
    def test_experience_storage(self):
        """Test experience storage in replay buffer."""
        state = torch.randn(14)
        next_state = torch.randn(14)
        
        initial_length = len(self.agent.replay_buffer)
        
        self.agent.store_experience(state, 1, 1.0, next_state, False)
        
        self.assertEqual(len(self.agent.replay_buffer), initial_length + 1)


if __name__ == '__main__':
    unittest.main()