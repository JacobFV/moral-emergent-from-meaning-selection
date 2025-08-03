"""
GPT-4o Agent for AdaSociety

This module implements an agent that uses OpenAI's GPT-4o model
to make decisions in the AdaSociety environment.
"""

import os
from typing import Dict, Any, Optional
import openai
from .base_llm_agent import BaseLLMAgent


class GPT4Agent(BaseLLMAgent):
    """
    An agent that uses GPT-4o to make decisions in AdaSociety.
    """
    
    def __init__(self, agent_name: str, agent_id: str, api_key: Optional[str] = None):
        """
        Initialize the GPT-4o agent.
        
        Args:
            agent_name: Name of the agent (e.g., "carpenter_0")
            agent_id: Unique identifier for the agent
            api_key: OpenAI API key (if None, will try to get from environment)
        """
        super().__init__(agent_name, agent_id, "gpt-4o")
        
        # Set up OpenAI client
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
        
        self.client = openai.OpenAI(api_key=api_key)
        
        # Agent-specific prompts
        self.system_prompt = self._create_system_prompt()
        
    def _create_system_prompt(self) -> str:
        """Create the system prompt for this agent."""
        agent_type = "carpenter" if "carpenter" in self.agent_name else "miner"
        
        base_prompt = f"""You are {self.agent_name}, a {agent_type} agent in the AdaSociety multi-agent environment.

ENVIRONMENT RULES:
- Resources: Wood, Stone, Coal, Iron, Hammer, Torch
- You can gather resources, craft items, move around, and interact with other agents
- Your goal is to maximize your reward by collecting valuable resources and crafting items

AGENT CAPABILITIES:
"""
        
        if agent_type == "carpenter":
            agent_prompt = """- You can gather: Wood, Stone, Iron
- You cannot gather: Coal
- You can own many torches
- Your inventory can ONLY own 1 hammer at a time
- You can craft hammers using Wood + Stone
- Hammers are needed to gather Coal (but you can't gather coal directly)"""
        else:  # miner
            agent_prompt = """- You can gather: Wood, Coal
- You cannot gather: Stone, Iron
- You can own many hammers
- Your inventory can ONLY own 1 torch at a time
- Torches are needed to discover Iron"""
        
        action_prompt = """
AVAILABLE ACTIONS:
1. GATHER <NUM> <RESOURCE>: Gather resources (only ones you can see and are allowed to gather)
2. CRAFT 1 HAMMER: Craft a hammer (requires Wood + Stone, must be at craft point)
3. EXPLORE MAP: Move randomly to explore
4. DUMP HAMMER: Drop hammer if you have one and need space

RESPONSE FORMAT:
Always respond with:
Thoughts: (Your analysis of the current situation)
Plan: (Your chosen action - exactly one of the actions above)

Example:
Thoughts: I see wood and stone nearby. I need to gather stone to craft a hammer.
Plan: GATHER 2 STONE
"""
        
        return base_prompt + agent_prompt + action_prompt
    
    def get_action(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get an action from GPT-4o given the current observation.
        
        Args:
            observation: Current observation from AdaSociety
            
        Returns:
            Action dictionary for AdaSociety
        """
        try:
            # Process observation into text
            obs_text = self.process_observation(observation)
            
            # Create the prompt
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": obs_text}
            ]
            
            # Get response from GPT-4o
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                max_tokens=200,
                temperature=0.7
            )
            
            response_text = response.choices[0].message.content
            print(f"{self.agent_name} response: {response_text}")
            
            # Parse the response into an action
            action = self.parse_action_response(response_text)
            
            # Update history
            self.update_history(observation, action)
            
            return action, {"response": response_text}
            
        except Exception as e:
            print(f"Error getting action for {self.agent_name}: {e}")
            return {"action": "no_act"}, {"error": str(e)}
    
    def process_observation(self, observation: Dict[str, Any]) -> str:
        """
        Process the AdaSociety observation into text for GPT-4o.
        
        Args:
            observation: Raw observation from AdaSociety
            
        Returns:
            Formatted observation text
        """
        obs_text = f"Step: {self.step_count}\n\n"
        
        # Extract key information from observation
        if "Map" in observation:
            map_info = observation["Map"]
            
            # Resources in view
            if "resources" in map_info:
                resources = map_info["resources"]
                if resources:
                    resource_names = [r["name"] for r in resources]
                    resource_amounts = [r.get("amount", r.get("num", 1)) for r in resources]
                    obs_text += f"Resources visible: {resource_names} with amounts {resource_amounts}\n"
                else:
                    obs_text += "No resources visible.\n"
            
            # Events in view
            if "events" in map_info:
                events = map_info["events"]
                if events:
                    event_names = [e["name"] for e in events]
                    obs_text += f"Events available: {event_names}\n"
                else:
                    obs_text += "No crafting events available.\n"
            
            # Other players
            if "players" in map_info:
                players = map_info["players"]
                if players:
                    player_names = [p["name"] for p in players]
                    obs_text += f"Other players visible: {player_names}\n"
        
        # Player inventory
        if "Player" in observation:
            player_info = observation["Player"]
            if "inventory" in player_info:
                inventory = player_info["inventory"]
                if inventory:
                    inv_text = []
                    for item in inventory:
                        name = item["name"]
                        amount = item.get("amount", item.get("num", 1))
                        inv_text.append(f"{amount} {name}")
                    obs_text += f"Your inventory: {', '.join(inv_text)}\n"
                else:
                    obs_text += "Your inventory is empty.\n"
        
        # Social information (simplified)
        if "Social" in observation:
            social_info = observation["Social"]
            if "global" in social_info and "nodes" in social_info["global"]:
                nodes = social_info["global"]["nodes"]
                # Count coalition members
                coalition_size = len([n for n in nodes if n.get("type") == "player"])
                obs_text += f"Coalition size: {coalition_size}\n"
        
        obs_text += "\nWhat is your next action?"
        
        return obs_text