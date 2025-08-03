#!/usr/bin/env python3
"""
Script for comparing multiple experiments.

This script loads and compares results from different experiment runs,
creating visualizations and analysis reports.
"""

import os
import sys
import argparse
import json
from typing import List

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from moral_emergent_selection.utils.experiment_runner import ExperimentRunner
from moral_emergent_selection.utils.visualization import Visualizer


def load_experiment(experiment_id: str, experiments_dir: str) -> dict:
    """Load experiment results from file."""
    filepath = os.path.join(experiments_dir, f"{experiment_id}.json")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Experiment file not found: {filepath}")
    
    with open(filepath, 'r') as f:
        return json.load(f)


def main():
    """Main function to compare experiments."""
    parser = argparse.ArgumentParser(description="Compare multiple AdaSociety experiments")
    parser.add_argument("experiment_ids", nargs="+",
                       help="Experiment IDs to compare")
    parser.add_argument("--experiments-dir", type=str, default="experiments",
                       help="Directory containing experiment results")
    parser.add_argument("--output-dir", type=str, default="comparisons",
                       help="Directory to save comparison results")
    
    args = parser.parse_args()
    
    print(f"Comparing experiments: {args.experiment_ids}")
    print(f"Experiments directory: {args.experiments_dir}")
    print(f"Output directory: {args.output_dir}")
    print()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load experiments
    experiments = []
    for exp_id in args.experiment_ids:
        try:
            exp = load_experiment(exp_id, args.experiments_dir)
            experiments.append(exp)
            print(f"Loaded experiment: {exp_id}")
        except FileNotFoundError as e:
            print(f"Error: {e}")
            return 1
    
    if not experiments:
        print("No valid experiments found")
        return 1
    
    print(f"\\nLoaded {len(experiments)} experiments")
    
    # Initialize visualizer
    visualizer = Visualizer()
    
    # Create comparison plots
    plot_paths = visualizer.create_comparison_plots(experiments, args.output_dir)
    
    # Print experiment summaries
    print("\\n" + "="*60)
    print("EXPERIMENT COMPARISON SUMMARY")
    print("="*60)
    
    for i, exp in enumerate(experiments):
        print(f"\\nExperiment {i+1}: {exp['experiment_id']}")
        metadata = exp.get('metadata', {})
        print(f"  Type: {metadata.get('type', 'unknown')}")
        print(f"  Task: {metadata.get('task_name', 'unknown')}")
        
        if metadata.get('type') == 'llm':
            print(f"  Model: {metadata.get('model_name', 'unknown')}")
        elif metadata.get('type') == 'drl':
            print(f"  Agent: {metadata.get('agent_type', 'unknown')}")
            print(f"  Learning Rate: {metadata.get('learning_rate', 'unknown')}")
        
        print(f"  Episodes: {metadata.get('num_episodes', 'unknown')}")
        print(f"  Duration: {exp.get('duration_seconds', 0):.1f}s")
        
        # Performance summary
        final_metrics = exp.get('final_metrics', {})
        performance = final_metrics.get('performance', {})
        social = final_metrics.get('social_emergence', {})
        
        print(f"  Average Reward: {performance.get('avg_reward', 0):.2f}")
        print(f"  Cooperation Rate: {social.get('cooperation_rate', 0):.4f}")
        print(f"  Social Activity Rate: {social.get('social_activity_rate', 0):.4f}")
    
    # Print plot information
    print(f"\\n" + "="*60)
    print("GENERATED PLOTS")
    print("="*60)
    for plot_name, plot_path in plot_paths.items():
        print(f"  {plot_name}: {plot_path}")
    
    # Create summary comparison table
    create_comparison_table(experiments, args.output_dir)
    
    print(f"\\nComparison complete! Results saved to {args.output_dir}")
    return 0


def create_comparison_table(experiments: List[dict], output_dir: str):
    """Create a CSV comparison table."""
    import csv
    
    csv_path = os.path.join(output_dir, "comparison_table.csv")
    
    with open(csv_path, 'w', newline='') as csvfile:
        fieldnames = [
            'experiment_id', 'type', 'task_name', 'episodes', 'duration_seconds',
            'avg_reward', 'recent_avg_reward', 'reward_stability', 'learning_progress',
            'cooperation_rate', 'social_activity_rate', 'coalition_formation_events',
            'efficiency_score', 'total_resources_gathered', 'total_items_crafted'
        ]
        
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for exp in experiments:
            metadata = exp.get('metadata', {})
            final_metrics = exp.get('final_metrics', {})
            performance = final_metrics.get('performance', {})
            social = final_metrics.get('social_emergence', {})
            resource = final_metrics.get('resource_efficiency', {})
            
            row = {
                'experiment_id': exp['experiment_id'],
                'type': metadata.get('type', ''),
                'task_name': metadata.get('task_name', ''),
                'episodes': metadata.get('num_episodes', 0),
                'duration_seconds': exp.get('duration_seconds', 0),
                'avg_reward': performance.get('avg_reward', 0),
                'recent_avg_reward': performance.get('recent_avg_reward', 0),
                'reward_stability': performance.get('reward_stability', 0),
                'learning_progress': performance.get('learning_progress', 0),
                'cooperation_rate': social.get('cooperation_rate', 0),
                'social_activity_rate': social.get('social_activity_rate', 0),
                'coalition_formation_events': social.get('coalition_formation_events', 0),
                'efficiency_score': resource.get('efficiency_score', 0),
                'total_resources_gathered': resource.get('total_resources_gathered', 0),
                'total_items_crafted': resource.get('total_items_crafted', 0)
            }
            
            writer.writerow(row)
    
    print(f"Comparison table saved to: {csv_path}")


if __name__ == "__main__":
    exit(main())