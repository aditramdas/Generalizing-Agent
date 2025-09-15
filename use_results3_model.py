#!/usr/bin/env python3
"""
Use the finetuned model from results3 directory
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

def merge_and_save_model():
    """Merge LoRA adapter from results3 and save as full model."""
    print("🔄 Merging LoRA adapter from results3...")
    
    # Paths
    base_model_path = "Qwen/Qwen2.5-7B-Instruct"
    adapter_path = "./results3"
    output_path = "./merged_model_results3"
    
    # Create cache directory
    cache_dir = "./model_cache"
    os.makedirs(cache_dir, exist_ok=True)
    
    try:
        # Load base model
        print(f"📥 Loading base model: {base_model_path}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            cache_dir=cache_dir
        )
        
        # Load tokenizer
        print(f"📥 Loading tokenizer: {base_model_path}")
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            cache_dir=cache_dir
        )
        
        # Load LoRA adapter
        print(f"📥 Loading LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(base_model, adapter_path)
        
        # Merge and unload
        print("🔀 Merging LoRA adapter into base model...")
        merged_model = model.merge_and_unload()
        
        # Create output directory
        os.makedirs(output_path, exist_ok=True)
        
        # Save merged model
        print(f"💾 Saving merged model to: {output_path}")
        merged_model.save_pretrained(output_path, safe_serialization=True)
        tokenizer.save_pretrained(output_path)
        
        print("✅ Model merge completed successfully!")
        return output_path
        
    except Exception as e:
        print(f"❌ Error during merge: {e}")
        return None

def test_direct_lora_inference():
    """Test the LoRA adapter directly without merging."""
    print("🧪 Testing direct LoRA inference...")
    
    try:
        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-7B-Instruct",
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-7B-Instruct",
            trust_remote_code=True
        )
        
        # Load LoRA adapter
        model = PeftModel.from_pretrained(base_model, "./results3")
        
        # Test prompt
        test_prompt = """<|im_start|>user
Clean up this code and make it more efficient:

def calculate_sum(numbers):
    total = 0
    for i in range(len(numbers)):
        total = total + numbers[i]
    return total
<|im_end|>
<|im_start|>assistant
"""
        
        print("🔍 Testing with prompt:")
        print(test_prompt)
        
        # Generate response
        inputs = tokenizer(test_prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("\n📝 Model Response:")
        print("=" * 50)
        print(response[len(test_prompt):])  # Only show the generated part
        print("=" * 50)
        
        return True
        
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        return False

def test_merged_model(merged_model_path):
    """Test the merged model."""
    print(f"🧪 Testing merged model from: {merged_model_path}")
    
    try:
        # Load merged model
        model = AutoModelForCausalLM.from_pretrained(
            merged_model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        tokenizer = AutoTokenizer.from_pretrained(
            merged_model_path,
            trust_remote_code=True
        )
        
        # Test prompt
        test_prompt = """<|im_start|>user
Clean up this messy Python function:

def process_data(data):
    result = []
    for item in data:
        if item is not None:
            if len(item) > 0:
                result.append(item.strip().lower())
    return result
<|im_end|>
<|im_start|>assistant
"""
        
        print("🔍 Testing merged model with prompt:")
        print(test_prompt)
        
        # Generate response
        inputs = tokenizer(test_prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("\n📝 Merged Model Response:")
        print("=" * 50)
        print(response[len(test_prompt):])  # Only show the generated part
        print("=" * 50)
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing merged model: {e}")
        return False

def main():
    print("🚀 Results3 Model Usage Script")
    print("=" * 50)
    
    # Option 1: Test direct LoRA inference
    print("\n1️⃣ Testing Direct LoRA Inference...")
    if test_direct_lora_inference():
        print("✅ Direct LoRA inference successful!")
    else:
        print("❌ Direct LoRA inference failed!")
    
    # Option 2: Merge and test
    print("\n2️⃣ Merging LoRA adapter...")
    merged_path = merge_and_save_model()
    
    if merged_path:
        print(f"✅ Model merged successfully to: {merged_path}")
        
        print("\n3️⃣ Testing merged model...")
        if test_merged_model(merged_path):
            print("✅ Merged model test successful!")
        else:
            print("❌ Merged model test failed!")
    else:
        print("❌ Model merge failed!")
    
    print("\n🎉 Usage script completed!")
    print("\nNext steps:")
    print("- Use direct LoRA inference for quick testing")
    print("- Use merged model for production deployment")
    print("- Create Ollama model with merged model for easy use")

if __name__ == "__main__":
    main()

