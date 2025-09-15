import torch
import json
import re
from typing import List, Optional, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM
from loguru import logger

from result import Result, Ok, Err
from src.helper import timeout
from src.typing.message import Message
from .Base import Genner


class QwenMergedGenner(Genner):
    """Qwen genner that uses a merged (non-PEFT) model directly."""
    
    # Class-level cache to avoid reloading models
    _model_cache = {}
    
    def __init__(self, model_path: str, device: str = "auto"):
        super().__init__("qwen-merged")
        
        self.model_path = model_path
        
        # Create cache key
        cache_key = f"{model_path}:{device}"
        
        # Check if model is already cached
        if cache_key in self._model_cache:
            logger.info(f"Using cached model for {cache_key}")
            cached_data = self._model_cache[cache_key]
            self.tokenizer = cached_data["tokenizer"]
            self.model = cached_data["model"]
            self.device = cached_data["device"]
        else:
            logger.info(f"Loading merged model: {model_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, 
                trust_remote_code=True
            )
            
            # Load merged model
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map=device if device != "auto" else "auto",
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            
            # Set pad token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Get device
            self.device = next(self.model.parameters()).device
            logger.info(f"Model loaded on device: {self.device}")
            
            # Cache the loaded model
            self._model_cache[cache_key] = {
                "tokenizer": self.tokenizer,
                "model": self.model,
                "device": self.device
            }
            logger.info(f"Model cached for future use")
    
    def plist_completion(self, messages: List[Message]) -> Result[str, str]:
        try:
            # Format messages for Qwen
            formatted_prompt = self._format_messages(messages)
            
            # Tokenize
            inputs = self.tokenizer(
                formatted_prompt, 
                return_tensors="pt", 
                truncation=True, 
                max_length=2048
            ).to(self.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.8,
                    top_k=40,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            # Decode response
            response = self.tokenizer.decode(
                outputs[0][inputs.input_ids.shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            return Ok(response)
            
        except Exception as e:
            logger.error(f"Error in merged model completion: {e}")
            return Err(str(e))
    
    def _format_messages(self, messages: List[Message]) -> str:
        """Format messages for Qwen chat template."""
        formatted = ""
        
        for message in messages:
            if message.role == "system":
                formatted += f"<|im_start|>system\n{message.content}<|im_end|>\n"
            elif message.role == "user":
                formatted += f"<|im_start|>user\n{message.content}<|im_end|>\n"
            elif message.role == "assistant":
                formatted += f"<|im_start|>assistant\n{message.content}<|im_end|>\n"
        
        formatted += "<|im_start|>assistant\n"
        return formatted
    
    def extract_code(self, response: str) -> Result[str, str]:
        """Extract code from response."""
        # Look for code blocks
        code_pattern = r"```(?:python|bash|sh)?\n(.*?)```"
        matches = re.findall(code_pattern, response, re.DOTALL)
        
        if matches:
            return Ok(matches[0].strip())
        
        # If no code blocks, look for lines that look like code
        lines = response.strip().split('\n')
        code_lines = []
        
        for line in lines:
            line = line.strip()
            if (line.startswith('import ') or 
                line.startswith('from ') or
                line.startswith('def ') or
                line.startswith('class ') or
                line.startswith('if ') or
                line.startswith('for ') or
                line.startswith('while ') or
                '=' in line or
                line.startswith('print(') or
                line.startswith('return ')):
                code_lines.append(line)
        
        if code_lines:
            return Ok('\n'.join(code_lines))
        
        return Err("No code found in response")
    
    def extract_list(self, response: str) -> Result[List[str], str]:
        """Extract list from response."""
        # Look for numbered lists
        lines = response.strip().split('\n')
        items = []
        
        for line in lines:
            line = line.strip()
            # Match numbered lists: 1. item, 1) item, - item, * item
            if re.match(r'^\d+[\.\)]\s+', line):
                item = re.sub(r'^\d+[\.\)]\s+', '', line).strip()
                if item:
                    items.append(item)
            elif line.startswith('- ') or line.startswith('* '):
                item = line[2:].strip()
                if item:
                    items.append(item)
        
        if items:
            return Ok(items)
        
        return Err("No list found in response")



