"""
Tests for LLM agents.
"""

import unittest
from unittest.mock import Mock, patch
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from moral_emergent_selection.llm_agents.base_llm_agent import BaseLLMAgent
from moral_emergent_selection.llm_agents.gpt4_agent import GPT4Agent


class TestBaseLLMAgent(unittest.TestCase):
    """Test the base LLM agent class."""
    
    def setUp(self):
        """Set up test fixtures."""
        class TestLLMAgent(BaseLLMAgent):
            def get_action(self, observation):
                return {"action": "no_act"}, {}
            
            def process_observation(self, observation):
                return "test observation"
        
        self.agent = TestLLMAgent("test_agent", "test_id")
    
    def test_initialization(self):
        """Test agent initialization."""
        self.assertEqual(self.agent.agent_name, "test_agent")
        self.assertEqual(self.agent.agent_id, "test_id")
        self.assertEqual(self.agent.step_count, 0)
        self.assertEqual(len(self.agent.action_history), 0)
        self.assertEqual(len(self.agent.observation_history), 0)
    
    def test_action_parsing(self):
        """Test action parsing."""
        # Test movement actions
        action = self.agent._parse_action_text("EXPLORE MAP")
        self.assertEqual(action["action"], "move_up")
        
        action = self.agent._parse_action_text("MOVE LEFT")
        self.assertEqual(action["action"], "move_left")
        
        # Test gathering actions
        action = self.agent._parse_action_text("GATHER 3 WOOD")
        self.assertEqual(action["action"], "pick_by_name")
        self.assertEqual(action["kwargs"]["resource_name"], "wood")
        
        # Test crafting actions
        action = self.agent._parse_action_text("CRAFT 1 HAMMER")
        self.assertEqual(action["action"], "produce")
        
        # Test dumping actions
        action = self.agent._parse_action_text("DUMP HAMMER")
        self.assertEqual(action["action"], "dump_by_name")
        self.assertEqual(action["kwargs"]["resource_name"], "hammer")
    
    def test_history_update(self):
        """Test history tracking."""
        obs = {"test": "observation"}
        action = {"action": "test_action"}
        
        self.agent.update_history(obs, action)
        
        self.assertEqual(self.agent.step_count, 1)
        self.assertEqual(len(self.agent.observation_history), 1)
        self.assertEqual(len(self.agent.action_history), 1)
        self.assertEqual(self.agent.observation_history[0], obs)
        self.assertEqual(self.agent.action_history[0], action)
    
    def test_reset(self):
        """Test agent reset."""
        # Add some history
        self.agent.update_history({"test": "obs"}, {"test": "action"})
        self.assertEqual(self.agent.step_count, 1)
        
        # Reset
        self.agent.reset()
        self.assertEqual(self.agent.step_count, 0)
        self.assertEqual(len(self.agent.action_history), 0)
        self.assertEqual(len(self.agent.observation_history), 0)


class TestGPT4Agent(unittest.TestCase):
    """Test the GPT-4o agent class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Mock the OpenAI client to avoid API calls in tests
        with patch('moral_emergent_selection.llm_agents.gpt4_agent.openai.OpenAI'):
            self.agent = GPT4Agent("carpenter_0", "test_id", api_key="test_key")
    
    def test_initialization(self):
        """Test GPT-4o agent initialization."""
        self.assertEqual(self.agent.agent_name, "carpenter_0")
        self.assertEqual(self.agent.model_name, "gpt-4o")
        self.assertIsNotNone(self.agent.system_prompt)
        self.assertIn("carpenter", self.agent.system_prompt)
    
    def test_observation_processing(self):
        """Test observation processing."""
        observation = {
            "Map": {
                "resources": [{"name": "wood", "amount": 3}],
                "events": [{"name": "hammer_craft"}],
                "players": []
            },
            "Player": {
                "inventory": [{"name": "stone", "num": 2}]
            }
        }
        
        obs_text = self.agent.process_observation(observation)
        
        self.assertIn("wood", obs_text)
        self.assertIn("stone", obs_text)
        self.assertIn("hammer_craft", obs_text)
        self.assertIn("inventory", obs_text.lower())
    
    @patch('moral_emergent_selection.llm_agents.gpt4_agent.openai.OpenAI')
    def test_get_action_with_mock_response(self, mock_openai):
        """Test getting action with mocked OpenAI response."""
        # Mock the OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Thoughts: I need wood.\\nPlan: GATHER 2 WOOD"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        agent = GPT4Agent("carpenter_0", "test_id", api_key="test_key")
        agent.client = mock_client
        
        observation = {"Map": {"resources": []}, "Player": {"inventory": []}}
        action_dict, _ = agent.get_action(observation)
        
        self.assertIn("action", action_dict)
        
        # Verify the API was called
        mock_client.chat.completions.create.assert_called_once()


if __name__ == '__main__':
    unittest.main()