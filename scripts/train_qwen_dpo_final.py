#!/usr/bin/env python3
"""
DPO Training Script for Qwen 2.5 7B Model
Direct Preference Optimization training with LoRA support
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import transformers
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    set_seed,
)
from trl import DPOTrainer, DPOConfig

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="DPO Training for Qwen 2.5 7B")
    
    # Model arguments
    parser.add_argument("--model_name_or_path", type=str, required=True,
                       help="Path to pretrained model or model identifier")
    parser.add_argument("--tokenizer_name", type=str, default=None,
                       help="Pretrained tokenizer name or path if not the same as model_name")
    parser.add_argument("--cache_dir", type=str, default=None,
                       help="Directory to store downloaded models")
    
    # Data arguments
    parser.add_argument("--dataset_path", type=str, required=True,
                       help="Path to the preference pairs dataset (JSONL format)")
    parser.add_argument("--max_length", type=int, default=1024,
                       help="Maximum sequence length")
    parser.add_argument("--max_prompt_length", type=int, default=512,
                       help="Maximum prompt length")
    
    # DPO arguments
    parser.add_argument("--beta", type=float, default=0.1,
                       help="DPO loss beta parameter")
    
    # LoRA arguments
    parser.add_argument("--use_lora", action="store_true",
                       help="Use LoRA for efficient fine-tuning")
    parser.add_argument("--lora_r", type=int, default=16,
                       help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                       help="LoRA alpha parameter")
    parser.add_argument("--lora_dropout", type=float, default=0.1,
                       help="LoRA dropout")
    
    # Training arguments
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory for model and logs")
    parser.add_argument("--overwrite_output_dir", action="store_true",
                       help="Overwrite the content of the output directory")
    parser.add_argument("--num_train_epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--per_device_train_batch_size", type=int, default=1,
                       help="Batch size per GPU/TPU core/CPU for training")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1,
                       help="Batch size per GPU/TPU core/CPU for evaluation")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8,
                       help="Number of updates steps to accumulate gradients")
    parser.add_argument("--learning_rate", type=float, default=5e-6,
                       help="Initial learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                       help="Weight decay coefficient")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                       help="Warmup ratio")
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine",
                       help="Learning rate scheduler type")
    parser.add_argument("--logging_steps", type=int, default=10,
                       help="Log every X updates steps")
    parser.add_argument("--eval_strategy", type=str, default="steps",
                       help="Evaluation strategy")
    parser.add_argument("--eval_steps", type=int, default=100,
                       help="Run evaluation every X steps")
    parser.add_argument("--save_strategy", type=str, default="steps",
                       help="Save strategy")
    parser.add_argument("--save_steps", type=int, default=500,
                       help="Save checkpoint every X steps")
    parser.add_argument("--save_total_limit", type=int, default=3,
                       help="Maximum number of checkpoints to keep")
    parser.add_argument("--load_best_model_at_end", action="store_true",
                       help="Load best model at the end of training")
    parser.add_argument("--metric_for_best_model", type=str, default="eval_loss",
                       help="Metric to use to compare models")
    parser.add_argument("--greater_is_better", action="store_true",
                       help="Whether better models have higher metric values")
    parser.add_argument("--dataloader_num_workers", type=int, default=4,
                       help="Number of data loader workers")
    parser.add_argument("--remove_unused_columns", action="store_true",
                       help="Remove unused columns from dataset")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                       help="Use gradient checkpointing to save memory")
    parser.add_argument("--fp16", action="store_true",
                       help="Use 16-bit floating point precision")
    parser.add_argument("--bf16", action="store_true",
                       help="Use bfloat16 precision")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    # Weights & Biases arguments
    parser.add_argument("--use_wandb", action="store_true",
                       help="Use Weights & Biases for logging")
    parser.add_argument("--wandb_project", type=str, default="qwen-dpo-cleanup",
                       help="W&B project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                       help="W&B run name")
    
    return parser.parse_args()

def load_dataset(dataset_path: str) -> Dataset:
    """Load preference pairs dataset from JSONL file."""
    logger.info(f"Loading dataset from {dataset_path}")
    
    data = []
    line_count = 0
    error_count = 0
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line_count += 1
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
                
            try:
                # Try to parse JSON
                item = json.loads(line)
                
                # Validate required keys
                if all(key in item for key in ['prompt', 'chosen', 'rejected']):
                    # Clean and validate the data
                    cleaned_item = {
                        'prompt': str(item['prompt']).strip(),
                        'chosen': str(item['chosen']).strip(), 
                        'rejected': str(item['rejected']).strip()
                    }
                    
                    # Skip if any field is empty
                    if all(len(v) > 0 for v in cleaned_item.values()):
                        data.append(cleaned_item)
                    else:
                        logger.warning(f"Line {line_num}: Skipping item with empty fields")
                        error_count += 1
                else:
                    missing_keys = [k for k in ['prompt', 'chosen', 'rejected'] if k not in item]
                    logger.warning(f"Line {line_num}: Missing keys: {missing_keys}")
                    error_count += 1
                    
            except json.JSONDecodeError as e:
                logger.warning(f"Line {line_num}: JSON decode error - {e}")
                logger.warning(f"Line content preview: {line[:100]}...")
                error_count += 1
            except Exception as e:
                logger.warning(f"Line {line_num}: Unexpected error - {e}")
                error_count += 1
    
    logger.info(f"Processed {line_count} lines")
    logger.info(f"Successfully loaded {len(data)} preference pairs")
    logger.info(f"Errors/skipped: {error_count} lines")
    
    if len(data) == 0:
        raise ValueError("No valid preference pairs found in dataset!")
    
    # Create train/eval split (90/10)
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    eval_data = data[split_idx:]
    
    train_dataset = Dataset.from_list(train_data)
    eval_dataset = Dataset.from_list(eval_data)
    
    logger.info(f"Train dataset: {len(train_dataset)} examples")
    logger.info(f"Eval dataset: {len(eval_dataset)} examples")
    
    return train_dataset, eval_dataset

def setup_model_and_tokenizer(args) -> tuple:
    """Setup model and tokenizer with optional LoRA."""
    logger.info(f"Loading model and tokenizer: {args.model_name_or_path}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name if args.tokenizer_name else args.model_name_or_path,
        cache_dir=args.cache_dir,
        trust_remote_code=True,
    )
    
    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32),
        device_map="auto",
        trust_remote_code=True,
    )
    
    # Setup LoRA if requested
    if args.use_lora:
        logger.info("Setting up LoRA configuration")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    
    return model, tokenizer

def setup_training_args(args) -> DPOConfig:
    """Setup training arguments."""
    training_args = DPOConfig(
        output_dir=args.output_dir,
        overwrite_output_dir=args.overwrite_output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_steps=args.logging_steps,
        eval_strategy=args.eval_strategy,
        eval_steps=args.eval_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=args.load_best_model_at_end,
        metric_for_best_model=args.metric_for_best_model,
        greater_is_better=args.greater_is_better,
        dataloader_num_workers=args.dataloader_num_workers,
        remove_unused_columns=args.remove_unused_columns,
        gradient_checkpointing=args.gradient_checkpointing,
        fp16=args.fp16,
        bf16=args.bf16,
        seed=args.seed,
        report_to="wandb" if args.use_wandb else None,
        run_name=args.wandb_run_name,
        # DPO specific
        beta=args.beta,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
    )
    
    return training_args

def main():
    """Main training function."""
    args = parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Setup W&B if requested
    if args.use_wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=vars(args)
        )
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load dataset
    train_dataset, eval_dataset = load_dataset(args.dataset_path)
    
    # Setup model and tokenizer
    model, tokenizer = setup_model_and_tokenizer(args)
    
    # Setup training arguments
    training_args = setup_training_args(args)
    
    # Create DPO trainer
    logger.info("Initializing DPO trainer")
    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    
    # Start training
    logger.info("Starting DPO training")
    trainer.train()
    
    # Save final model
    logger.info(f"Saving final model to {args.output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)
    
    # Save training state
    trainer.save_state()
    
    logger.info("Training completed successfully!")

if __name__ == "__main__":
    main()
