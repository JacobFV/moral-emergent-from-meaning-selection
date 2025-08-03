#!/usr/bin/env python3
"""
Example script for running DRL experiments with AdaSociety.

This script demonstrates how to train fresh DRL agents (PPO or Rainbow)
from scratch in the AdaSociety environment.
"""

import os
import sys
import argparse
import torch

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from moral_emergent_selection.utils.experiment_runner import ExperimentRunner


def main():
    """Main function to run DRL experiments."""
    parser = argparse.ArgumentParser(description="Run DRL experiments in AdaSociety")
    parser.add_argument("--task", type=str, default="social_structure_unconnected",
                       choices=["social_structure_unconnected", "social_structure_connected",
                               "social_structure_ind_group", "social_structure_ovlp_group",
                               "social_structure_hierarchical", "social_structure_dynamic"],
                       help="AdaSociety task to run")
    parser.add_argument("--agent", type=str, default="ppo",
                       choices=["ppo", "rainbow"],
                       help="DRL agent type to use")
    parser.add_argument("--episodes", type=int, default=1000,
                       help="Number of training episodes")
    parser.add_argument("--max-steps", type=int, default=200,
                       help="Maximum steps per episode")
    parser.add_argument("--lr", type=float, default=3e-4,
                       help="Learning rate")
    parser.add_argument("--device", type=str, default="auto",
                       choices=["auto", "cpu", "cuda"],
                       help="Device to use for training")
    parser.add_argument("--output-dir", type=str, default="experiments",
                       help="Directory to save results")
    parser.add_argument("--save-freq", type=int, default=100,
                       help="Frequency to save model checkpoints")
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print(f"Running DRL experiment:")
    print(f"  Task: {args.task}")
    print(f"  Agent: {args.agent}")
    print(f"  Episodes: {args.episodes}")
    print(f"  Max steps per episode: {args.max_steps}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Device: {device}")
    print(f"  Output directory: {args.output_dir}")
    print()
    
    # Initialize experiment runner
    runner = ExperimentRunner(output_dir=args.output_dir)
    
    try:
        # Run the experiment
        results = runner.run_drl_experiment(
            task_name=args.task,
            agent_type=args.agent,
            num_episodes=args.episodes,
            max_steps_per_episode=args.max_steps,
            learning_rate=args.lr,
            save_freq=args.save_freq
        )
        
        # Print summary
        print("\\n" + "="*50)
        print("EXPERIMENT SUMMARY")
        print("="*50)
        
        final_metrics = results.get("final_metrics", {})
        
        # Performance metrics
        performance = final_metrics.get("performance", {})
        print(f"Average Reward: {performance.get('avg_reward', 0):.2f}")
        print(f"Recent Average Reward: {performance.get('recent_avg_reward', 0):.2f}")
        print(f"Learning Progress: {performance.get('learning_progress', 0):.2f}")
        print(f"Average Episode Length: {performance.get('avg_episode_length', 0):.1f}")
        print(f"Reward Stability: {performance.get('reward_stability', 0):.3f}")
        print()
        
        # Social emergence metrics
        social = final_metrics.get("social_emergence", {})
        print("Social Emergence:")
        print(f"  Coalition Formation Events: {social.get('coalition_formation_events', 0)}")
        print(f"  Cooperation Instances: {social.get('cooperation_instances', 0)}")
        print(f"  Social Activity Rate: {social.get('social_activity_rate', 0):.4f}")
        print()
        
        # Resource efficiency
        resource = final_metrics.get("resource_efficiency", {})
        print("Resource Efficiency:")
        print(f"  Efficiency Score: {resource.get('efficiency_score', 0):.3f}")
        print(f"  Total Resources Gathered: {resource.get('total_resources_gathered', 0)}")
        print(f"  Total Items Crafted: {resource.get('total_items_crafted', 0)}")
        print()
        
        print(f"Experiment ID: {results['experiment_id']}")
        print(f"Duration: {results['duration_seconds']:.1f} seconds")
        
        return 0
        
    except KeyboardInterrupt:
        print("\\nExperiment interrupted by user")
        return 1
    except Exception as e:
        print(f"\\nError running experiment: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())