#!/usr/bin/env python3
"""
Simple launcher script for DPO training with Qwen 7B.
"""

import subprocess
import sys
import os
import yaml
from pathlib import Path

def load_config(config_path: str = "config/dpo-training.yaml"):
    """Load training configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def build_training_command(config):
    """Build the training command from configuration."""
    cmd = [
        sys.executable, "scripts/train_qwen_dpo_final.py",
        "--model_name_or_path", config["model_name_or_path"],
        "--dataset_path", config["dataset_path"],
        "--output_dir", config["output_dir"],
        "--max_length", str(config["max_length"]),
        "--max_prompt_length", str(config["max_prompt_length"]),
        "--beta", str(config["beta"]),
        "--num_train_epochs", str(config["num_train_epochs"]),
        "--per_device_train_batch_size", str(config["per_device_train_batch_size"]),
        "--per_device_eval_batch_size", str(config["per_device_eval_batch_size"]),
        "--gradient_accumulation_steps", str(config["gradient_accumulation_steps"]),
        "--learning_rate", str(config["learning_rate"]),
        "--weight_decay", str(config["weight_decay"]),
        "--warmup_ratio", str(config["warmup_ratio"]),
        "--lr_scheduler_type", config["lr_scheduler_type"],
        "--logging_steps", str(config["logging_steps"]),
        "--eval_strategy", config["eval_strategy"],
        "--eval_steps", str(config["eval_steps"]),
        "--save_strategy", config["save_strategy"],
        "--save_steps", str(config["save_steps"]),
        "--save_total_limit", str(config["save_total_limit"]),
        "--seed", str(config["seed"]),
        "--dataloader_num_workers", str(config["dataloader_num_workers"]),
        "--gradient_checkpointing",
        "--lora_r", str(config["lora_r"]),
        "--lora_alpha", str(config["lora_alpha"]),
        "--lora_dropout", str(config["lora_dropout"]),
        "--wandb_project", config["wandb_project"],
        "--wandb_run_name", config["wandb_run_name"],
    ]
    
    # Add boolean flags
    if config.get("use_lora", True):
        cmd.append("--use_lora")
    
    if config.get("overwrite_output_dir", False):
        cmd.append("--overwrite_output_dir")
    
    if config.get("load_best_model_at_end", False):
        cmd.append("--load_best_model_at_end")
    
    if config.get("remove_unused_columns", False):
        cmd.append("--remove_unused_columns")
    
    if config.get("bf16", False):
        cmd.append("--bf16")
    
    if config.get("use_wandb", True):
        cmd.append("--use_wandb")
    
    if config.get("cache_dir"):
        cmd.extend(["--cache_dir", config["cache_dir"]])
    
    return cmd

def main():
    print("🚀 Starting Qwen 7B DPO Training for Cleanup Agent")
    print("=" * 60)
    
    # Check if dataset exists
    config = load_config()
    dataset_path = config["dataset_path"]
    
    if not os.path.exists(dataset_path):
        print(f"❌ Error: Dataset not found at {dataset_path}")
        print("Please run the preference pair generation script first:")
        print("python scripts/create_prompt_type_pairs.py --input data/consolidated_completions.jsonl --output data/preference_pairs_all_5_types.jsonl --max-pairs 15000 --analyze")
        sys.exit(1)
    
    # Create output directory
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Build and run training command
    cmd = build_training_command(config)
    
    print("Training Configuration:")
    print(f"  Model: {config['model_name_or_path']}")
    print(f"  Dataset: {config['dataset_path']}")
    print(f"  Output: {config['output_dir']}")
    print(f"  Epochs: {config['num_train_epochs']}")
    print(f"  Batch Size: {config['per_device_train_batch_size']} (per device)")
    print(f"  Gradient Accumulation: {config['gradient_accumulation_steps']}")
    print(f"  Learning Rate: {config['learning_rate']}")
    print(f"  LoRA: {'Yes' if config.get('use_lora', True) else 'No'}")
    print(f"  W&B Project: {config['wandb_project']}")
    print()
    
    print("Starting training...")
    print("Command:", " ".join(cmd))
    print()
    
    try:
        result = subprocess.run(cmd, check=True)
        print("✅ Training completed successfully!")
        print(f"Model saved to: {config['output_dir']}")
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed with exit code {e.returncode}")
        sys.exit(1)
    
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
        sys.exit(1)

if __name__ == "__main__":
    main()
