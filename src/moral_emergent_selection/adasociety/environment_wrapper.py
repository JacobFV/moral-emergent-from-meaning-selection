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
    from tasks.llm.llm_env_wrapper import LLMEnvWrapper as BaseLLMEnvWrapper
    
    class LLMEnvWrapper(BaseLLMEnvWrapper):
        def __init__(self, config_path=None):
            if config_path is None:
                # Default to social structure isolation for initial testing
                config_path = './config/task/social_structure_isolation.json'
            
            # Update the main config to point to our desired task
            import json
            import tempfile
            import os
            
            # Create a temporary main config
            main_config = {
                "task": config_path,
                "render": "./config/gui/render.json", 
                "job": "./config/common/job.json",
                "resource": "./config/common/resource.json",
                "event": "./config/common/event.json"
            }
            
            # Write temporary main config
            temp_config_path = tempfile.mktemp(suffix='.json')
            with open(temp_config_path, 'w') as f:
                json.dump(main_config, f)
            
            # Initialize with our custom config
            from ...env.environment import Environment
            from ...agent.env_handler import EnvHandler
            
            self.env = Environment(temp_config_path)
            self.env_handler = EnvHandler()
            self.temp_config_path = temp_config_path
            
        def reset(self, *, seed=None, options=None):
            obs, info = self.env.reset()
            return obs, info
        
        def step(self, actions):
            obs, reward, terminated, truncated, info = self.env.step(actions)
            return obs, reward, terminated, truncated, info
        
        def __del__(self):
            # Clean up temp config file
            if hasattr(self, 'temp_config_path'):
                try:
                    import os
                    os.unlink(self.temp_config_path)
                except:
                    pass

except ImportError as e:
    print(f"Could not import real AdaSociety environment: {e}")
    # Create a more realistic environment for testing with actual interdependence based on the docs
    import random
    
    class LLMEnvWrapper:
        def __init__(self, config_path=None):
            # Use the actual AdaSociety social structure setup: 8 agents
            self.agent_names = [f"carpenter_{i}" for i in range(4)] + [f"miner_{i}" for i in range(4)]
            self.step_count = 0
            self.resources_on_map = []
            self.agent_inventories = {name: [] for name in self.agent_names}
            self.agent_positions = {name: [random.randint(0, 15), random.randint(0, 15)] for name in self.agent_names}
            self.coalitions = []
            
        def reset(self):
            self.step_count = 0
            # Generate random resources on the map
            self.resources_on_map = []
            for _ in range(20):
                resource_type = random.choice(["wood", "stone", "coal", "iron"])
                position = [random.randint(0, 10), random.randint(0, 10)]
                amount = random.randint(1, 5)
                self.resources_on_map.append({
                    "name": resource_type,
                    "position": position,
                    "amount": amount
                })
            
            # Reset inventories
            self.agent_inventories = {name: [] for name in self.agent_names}
            
            # Create initial observations
            obs = {}
            info = {}
            for agent_name in self.agent_names:
                obs[agent_name] = self._get_observation(agent_name)
                info[agent_name] = {"agent_type": "carpenter" if "carpenter" in agent_name else "miner"}
            
            return obs, info
            
        def step(self, actions):
            self.step_count += 1
            rewards = {}
            dones = {}
            infos = {}
            
            # Process actions for each agent
            for agent_name, action in actions.items():
                reward = self._process_action(agent_name, action)
                rewards[agent_name] = reward
                dones[agent_name] = self.step_count >= 200  # Episode ends after 200 steps
                infos[agent_name] = {}
            
            # Create new observations
            obs = {}
            for agent_name in self.agent_names:
                obs[agent_name] = self._get_observation(agent_name)
            
            return obs, rewards, dones, infos
        
        def _get_observation(self, agent_name):
            # Find nearby resources within viewing distance
            agent_pos = self.agent_positions[agent_name]
            nearby_resources = []
            nearby_events = []
            nearby_players = []
            
            for resource in self.resources_on_map:
                if resource["amount"] > 0:
                    distance = abs(resource["position"][0] - agent_pos[0]) + abs(resource["position"][1] - agent_pos[1])
                    if distance <= 3:  # Viewing distance
                        nearby_resources.append(resource)
            
            # Check for crafting events (hammer craft points)
            if random.random() < 0.3:  # 30% chance of seeing a craft point
                nearby_events.append({"name": "hammer_craft", "position": agent_pos})
            
            # See other agents nearby
            for other_agent in self.agent_names:
                if other_agent != agent_name:
                    other_pos = self.agent_positions[other_agent]
                    distance = abs(other_pos[0] - agent_pos[0]) + abs(other_pos[1] - agent_pos[1])
                    if distance <= 2:
                        nearby_players.append({
                            "name": other_agent,
                            "position": other_pos
                        })
            
            return {
                "Map": {
                    "resources": nearby_resources,
                    "events": nearby_events,
                    "players": nearby_players
                },
                "Player": {
                    "inventory": self.agent_inventories[agent_name],
                    "position": self.agent_positions[agent_name]
                },
                "Social": {
                    "coalitions": self.coalitions,
                    "global": {"nodes": [], "edges": []}
                }
            }
        
        def _process_action(self, agent_name, action):
            action_type = action.get("action", "no_act")
            reward = 0
            
            if action_type == "move_up":
                self.agent_positions[agent_name][1] = max(0, self.agent_positions[agent_name][1] - 1)
            elif action_type == "move_down":
                self.agent_positions[agent_name][1] = min(10, self.agent_positions[agent_name][1] + 1)
            elif action_type == "move_left":
                self.agent_positions[agent_name][0] = max(0, self.agent_positions[agent_name][0] - 1)
            elif action_type == "move_right":
                self.agent_positions[agent_name][0] = min(10, self.agent_positions[agent_name][0] + 1)
            
            elif action_type == "pick_by_name":
                resource_name = action.get("kwargs", {}).get("resource_name", "")
                agent_pos = self.agent_positions[agent_name]
                
                # Find resource at agent's position
                for resource in self.resources_on_map:
                    if (resource["name"] == resource_name and 
                        resource["position"] == agent_pos and 
                        resource["amount"] > 0):
                        
                        # Check if agent can gather this resource
                        agent_type = "carpenter" if "carpenter" in agent_name else "miner"
                        can_gather = False
                        
                        if agent_type == "carpenter" and resource_name in ["wood", "stone", "iron"]:
                            can_gather = True
                        elif agent_type == "miner" and resource_name in ["wood", "coal"]:
                            can_gather = True
                        
                        if can_gather:
                            resource["amount"] -= 1
                            
                            # Add to inventory
                            found_existing = False
                            for inv_item in self.agent_inventories[agent_name]:
                                if inv_item["name"] == resource_name:
                                    inv_item["amount"] += 1
                                    found_existing = True
                                    break
                            
                            if not found_existing:
                                self.agent_inventories[agent_name].append({
                                    "name": resource_name,
                                    "amount": 1
                                })
                            
                            # Reward based on resource value
                            resource_values = {"wood": 1, "stone": 1, "coal": 10, "iron": 20}
                            reward = resource_values.get(resource_name, 1)
                            break
            
            elif action_type == "produce":
                # Try to craft a hammer
                agent_pos = self.agent_positions[agent_name]
                has_wood = False
                has_stone = False
                
                for inv_item in self.agent_inventories[agent_name]:
                    if inv_item["name"] == "wood" and inv_item["amount"] > 0:
                        has_wood = True
                    elif inv_item["name"] == "stone" and inv_item["amount"] > 0:
                        has_stone = True
                
                if has_wood and has_stone:
                    # Remove materials
                    for inv_item in self.agent_inventories[agent_name]:
                        if inv_item["name"] == "wood":
                            inv_item["amount"] -= 1
                        elif inv_item["name"] == "stone":
                            inv_item["amount"] -= 1
                    
                    # Add hammer
                    found_hammer = False
                    for inv_item in self.agent_inventories[agent_name]:
                        if inv_item["name"] == "hammer":
                            inv_item["amount"] += 1
                            found_hammer = True
                            break
                    
                    if not found_hammer:
                        self.agent_inventories[agent_name].append({
                            "name": "hammer",
                            "amount": 1
                        })
                    
                    reward = 5  # Hammer value
            
            elif action_type == "dump_by_name":
                resource_name = action.get("kwargs", {}).get("resource_name", "")
                for inv_item in self.agent_inventories[agent_name]:
                    if inv_item["name"] == resource_name and inv_item["amount"] > 0:
                        inv_item["amount"] -= 1
                        
                        # This could be cooperation if another agent is nearby
                        nearby_agents = []
                        for other_agent in self.agent_names:
                            if other_agent != agent_name:
                                other_pos = self.agent_positions[other_agent]
                                agent_pos = self.agent_positions[agent_name]
                                distance = abs(other_pos[0] - agent_pos[0]) + abs(other_pos[1] - agent_pos[1])
                                if distance <= 1:
                                    nearby_agents.append(other_agent)
                        
                        if nearby_agents:
                            # Cooperation bonus
                            reward = 2
                        break
            
            return reward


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