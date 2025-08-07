"""
Intelligent Configuration Loader and Hardware Resource Manager
============================================================
This module handles dynamic configuration loading, hardware detection,
and intelligent parameter optimization based on available resources.
"""

import os
import json
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("⚠️ psutil not available. Hardware detection will be limited.")

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠️ PyTorch not available. Some features will be limited.")

from typing import Dict, Any, Tuple, Optional, List
import logging
from pathlib import Path

# Import configuration
from config import *

class IntelligentConfigLoader:
    """
    Intelligent configuration manager that automatically optimizes settings
    based on hardware capabilities and model size requirements.
    """
    
    def __init__(self):
        """Initialize the configuration loader with hardware detection"""
        self.logger = self._setup_logging()
        self.hardware_info = self._detect_hardware()
        self.model_info = self._analyze_model_requirements()
        
        # Dynamic configuration storage
        self.optimized_config = {}
        
    def _setup_logging(self) -> logging.Logger:
        """Setup intelligent logging system"""
        log_level = getattr(logging, LOGGING_CONFIG["log_level"])
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('finetuning.log') if LOGGING_CONFIG["save_logs"] else logging.NullHandler()
            ]
        )
        return logging.getLogger(__name__)
    
    def _detect_hardware(self) -> Dict[str, Any]:
        """Intelligent hardware detection and capability analysis"""
        self.logger.info("🔍 Detecting hardware capabilities...")
        
        hardware = {
            # GPU Detection
            "gpu_available": TORCH_AVAILABLE and torch.cuda.is_available() if TORCH_AVAILABLE else False,
            "gpu_count": torch.cuda.device_count() if TORCH_AVAILABLE and torch.cuda.is_available() else 0,
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if TORCH_AVAILABLE and torch.cuda.is_available() else [],
            "gpu_memory": [],
            "gpu_compute_capability": [],
            
            # CPU Detection
            "cpu_count": os.cpu_count(),
            "cpu_physical_cores": psutil.cpu_count(logical=False) if PSUTIL_AVAILABLE else os.cpu_count(),
            "cpu_logical_cores": psutil.cpu_count(logical=True) if PSUTIL_AVAILABLE else os.cpu_count(),
            "cpu_frequency": psutil.cpu_freq().max if PSUTIL_AVAILABLE and psutil.cpu_freq() else None,
            
            # Memory Detection
            "ram_total": psutil.virtual_memory().total if PSUTIL_AVAILABLE else 8 * 1024**3,  # Default 8GB
            "ram_available": psutil.virtual_memory().available if PSUTIL_AVAILABLE else 4 * 1024**3,  # Default 4GB
            "ram_percent": psutil.virtual_memory().percent if PSUTIL_AVAILABLE else 50.0,
            
            # Storage Detection
            "disk_free": psutil.disk_usage('.').free if PSUTIL_AVAILABLE else 100 * 1024**3,  # Default 100GB
            "disk_total": psutil.disk_usage('.').total if PSUTIL_AVAILABLE else 500 * 1024**3,  # Default 500GB
        }
        
        # Show warning if psutil is not available
        if not PSUTIL_AVAILABLE:
            self.logger.warning("⚠️ psutil not available - using default hardware estimates")
        
        # Detailed GPU information
        if hardware["gpu_available"] and TORCH_AVAILABLE:
            for i in range(hardware["gpu_count"]):
                gpu_props = torch.cuda.get_device_properties(i)
                hardware["gpu_memory"].append(gpu_props.total_memory)
                hardware["gpu_compute_capability"].append(f"{gpu_props.major}.{gpu_props.minor}")
        
        self._log_hardware_info(hardware)
        return hardware
    
    def _log_hardware_info(self, hardware: Dict[str, Any]):
        """Log detected hardware information"""
        self.logger.info("💻 Hardware Configuration Detected:")
        self.logger.info(f"  📱 GPUs: {hardware['gpu_count']} available")
        
        if hardware["gpu_available"]:
            for i, (name, memory, compute) in enumerate(zip(
                hardware["gpu_names"], 
                hardware["gpu_memory"], 
                hardware["gpu_compute_capability"]
            )):
                memory_gb = memory / (1024**3)
                self.logger.info(f"    GPU {i}: {name} ({memory_gb:.1f}GB, Compute {compute})")
        
        self.logger.info(f"  🧠 CPU: {hardware['cpu_physical_cores']} cores ({hardware['cpu_logical_cores']} threads)")
        self.logger.info(f"  💾 RAM: {hardware['ram_total'] / (1024**3):.1f}GB total, {hardware['ram_available'] / (1024**3):.1f}GB available")
        self.logger.info(f"  💿 Disk: {hardware['disk_free'] / (1024**3):.1f}GB free")
    
    def _analyze_model_requirements(self) -> Dict[str, Any]:
        """Analyze model requirements based on selected model"""
        source, model_name = get_model_info()
        
        # Model size estimation (in parameters)
        model_sizes = {
            # Phi models
            "phi-3-mini": {"params": "3.8B", "memory_gb": 8, "category": "small"},
            "phi-3-medium": {"params": "14B", "memory_gb": 28, "category": "medium"},
            
            # Llama models  
            "llama-2-7b": {"params": "7B", "memory_gb": 14, "category": "medium"},
            "llama-2-13b": {"params": "13B", "memory_gb": 26, "category": "large"},
            "llama-2-70b": {"params": "70B", "memory_gb": 140, "category": "xl"},
            
            # Mistral models
            "mistral-7b": {"params": "7B", "memory_gb": 14, "category": "medium"},
            "mixtral-8x7b": {"params": "47B", "memory_gb": 94, "category": "xl"},
            
            # Default for unknown models
            "unknown": {"params": "7B", "memory_gb": 14, "category": "medium"}
        }
        
        # Find matching model
        model_key = "unknown"
        for key in model_sizes.keys():
            if key.replace("-", "").lower() in model_name.lower().replace("-", "").replace("_", ""):
                model_key = key
                break
        
        model_info = model_sizes[model_key].copy()
        model_info["source"] = source
        model_info["name"] = model_name
        
        self.logger.info(f"📊 Model Analysis: {model_info['params']} parameters, ~{model_info['memory_gb']}GB memory, {model_info['category']} size")
        
        return model_info
    
    def _calculate_optimal_batch_size(self) -> int:
        """Calculate optimal batch size based on available GPU memory"""
        if not self.hardware_info["gpu_available"]:
            return 1
        
        # Get available GPU memory in GB
        gpu_memory_gb = min(self.hardware_info["gpu_memory"]) / (1024**3)
        
        # Estimate memory requirements based on model size
        model_memory_gb = self.model_info["memory_gb"]
        
        # Calculate available memory for batching (reserve 20% for overhead)
        available_memory = (gpu_memory_gb * HARDWARE_CONFIG["gpu_memory_fraction"] - model_memory_gb) * 0.8
        
        # Estimate memory per sample (rough approximation)
        memory_per_sample = {
            "small": 0.5,    # 500MB per sample
            "medium": 1.0,   # 1GB per sample  
            "large": 2.0,    # 2GB per sample
            "xl": 4.0        # 4GB per sample
        }
        
        sample_memory = memory_per_sample.get(self.model_info["category"], 1.0)
        optimal_batch_size = max(1, int(available_memory / sample_memory))
        
        # Cap batch size for stability
        optimal_batch_size = min(optimal_batch_size, 32)
        
        return optimal_batch_size
    
    def _calculate_gradient_accumulation(self, target_effective_batch_size: int = 32) -> int:
        """Calculate gradient accumulation steps for target effective batch size"""
        batch_size = self._calculate_optimal_batch_size()
        return max(1, target_effective_batch_size // batch_size)
    
    def _determine_optimal_lora_params(self) -> Tuple[int, int]:
        """Determine optimal LoRA rank and alpha based on model size"""
        lora_params = {
            "small": {"rank": 16, "alpha": 32},    # 3B parameters
            "medium": {"rank": 32, "alpha": 64},   # 7-14B parameters
            "large": {"rank": 64, "alpha": 128},   # 13-30B parameters
            "xl": {"rank": 128, "alpha": 256}      # 30B+ parameters
        }
        
        params = lora_params.get(self.model_info["category"], lora_params["medium"])
        return params["rank"], params["alpha"]
    
    def _get_target_modules(self) -> List[str]:
        """Get target modules for LoRA based on model architecture"""
        # Common target modules for different architectures
        target_modules_map = {
            "llama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "mistral": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 
            "phi": ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
            "default": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        }
        
        model_name = self.model_info["name"].lower()
        
        for arch in target_modules_map:
            if arch in model_name:
                return target_modules_map[arch]
        
        return target_modules_map["default"]
    
    def _optimize_precision_settings(self) -> Dict[str, Any]:
        """Optimize precision settings based on hardware capabilities"""
        precision_config = {}
        
        if self.hardware_info["gpu_available"]:
            # Check for bf16 support (Ampere GPUs and newer)
            bf16_supported = torch.cuda.is_bf16_supported()
            
            if bf16_supported:
                precision_config["bf16"] = True
                precision_config["fp16"] = False
                precision_config["mixed_precision"] = "bf16"
            else:
                precision_config["bf16"] = False  
                precision_config["fp16"] = True
                precision_config["mixed_precision"] = "fp16"
        else:
            # CPU training
            precision_config["bf16"] = False
            precision_config["fp16"] = False
            precision_config["mixed_precision"] = "fp32"
        
        return precision_config
    
    def _calculate_dataloader_workers(self) -> int:
        """Calculate optimal number of dataloader workers"""
        cpu_cores = self.hardware_info["cpu_physical_cores"]
        
        # Use 1/4 of physical cores, capped at 8
        optimal_workers = min(max(1, cpu_cores // 4), 8)
        
        return optimal_workers
    
    def load_system_prompt(self) -> Dict[str, Any]:
        """Load and validate system prompt configuration"""
        try:
            with open(DATA_CONFIG["system_prompt_file"], "r", encoding="utf-8") as f:
                prompt_config = json.load(f)
            
            active_prompt = prompt_config.get("active_prompt", "default")
            active_template = prompt_config.get("active_template", "instruction_format")
            
            if active_prompt not in prompt_config["system_prompts"]:
                self.logger.warning(f"Active prompt '{active_prompt}' not found, using 'default'")
                active_prompt = "default"
            
            self.logger.info(f"📝 Loaded system prompt: {active_prompt}")
            return prompt_config
            
        except FileNotFoundError:
            self.logger.warning(f"System prompt file not found: {DATA_CONFIG['system_prompt_file']}")
            return self._create_default_system_prompt()
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid JSON in system prompt file: {e}")
            return self._create_default_system_prompt()
    
    def _create_default_system_prompt(self) -> Dict[str, Any]:
        """Create default system prompt configuration"""
        return {
            "system_prompts": {
                "default": {
                    "role": "system",
                    "content": "You are a helpful AI assistant."
                }
            },
            "active_prompt": "default",
            "active_template": "instruction_format"
        }
    
    def validate_input_file(self) -> bool:
        """Validate input training file"""
        input_file = DATA_CONFIG["input_file"]
        
        if not os.path.exists(input_file):
            self.logger.error(f"❌ Input file not found: {input_file}")
            return False
        
        # Check file format
        if input_file.endswith('.jsonl'):
            return self._validate_jsonl_file(input_file)
        elif input_file.endswith('.json'):
            return self._validate_json_file(input_file)
        else:
            self.logger.error(f"❌ Unsupported file format: {input_file}")
            return False
    
    def _validate_jsonl_file(self, file_path: str) -> bool:
        """Validate JSONL training file format"""
        try:
            sample_count = 0
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    if line.strip():
                        try:
                            data = json.loads(line.strip())
                            if sample_count == 0:  # Validate first sample
                                if "input" not in data or "output" not in data:
                                    self.logger.error(f"❌ Line {line_num}: Missing 'input' or 'output' fields")
                                    return False
                            sample_count += 1
                        except json.JSONDecodeError:
                            self.logger.error(f"❌ Line {line_num}: Invalid JSON")
                            return False
            
            self.logger.info(f"✅ JSONL file validated: {sample_count} samples")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Error validating JSONL file: {e}")
            return False
    
    def _validate_json_file(self, file_path: str) -> bool:
        """Validate JSON training file format"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if not isinstance(data, list):
                self.logger.error("❌ JSON file must contain a list of training samples")
                return False
            
            if len(data) == 0:
                self.logger.error("❌ JSON file is empty")
                return False
            
            # Validate first sample
            sample = data[0]
            if "input" not in sample or "output" not in sample:
                self.logger.error("❌ Training samples must have 'input' and 'output' fields")
                return False
            
            self.logger.info(f"✅ JSON file validated: {len(data)} samples")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Error validating JSON file: {e}")
            return False
    
    def generate_optimized_config(self) -> Dict[str, Any]:
        """Generate optimized configuration based on hardware and model analysis"""
        self.logger.info("⚙️ Generating optimized configuration...")
        
        # Calculate optimal parameters
        optimal_batch_size = self._calculate_optimal_batch_size()
        gradient_accumulation = self._calculate_gradient_accumulation()
        lora_rank, lora_alpha = self._determine_optimal_lora_params()
        target_modules = self._get_target_modules()
        precision_config = self._optimize_precision_settings()
        dataloader_workers = self._calculate_dataloader_workers()
        
        # Build optimized configuration
        optimized_config = {
            "model": {
                **MODEL_CONFIG,
                "source": self.model_info["source"],
                "name": self.model_info["name"],
                "target_modules": target_modules,
            },
            
            "training": {
                **TRAINING_CONFIG,
                "per_device_train_batch_size": optimal_batch_size,
                "gradient_accumulation_steps": gradient_accumulation,
                "dataloader_num_workers": dataloader_workers,
                **precision_config,
            },
            
            "lora": {
                **LORA_CONFIG,
                "r": lora_rank,
                "lora_alpha": lora_alpha,
                "target_modules": target_modules,
            },
            
            "hardware": {
                **HARDWARE_CONFIG,
                "detected_gpus": self.hardware_info["gpu_count"],
                "gpu_memory_gb": [mem / (1024**3) for mem in self.hardware_info["gpu_memory"]],
                "cpu_cores": self.hardware_info["cpu_physical_cores"],
                "ram_gb": self.hardware_info["ram_total"] / (1024**3),
            },
            
            "data": DATA_CONFIG.copy(),
            "output": OUTPUT_CONFIG,
            "logging": LOGGING_CONFIG,
            "advanced": ADVANCED_CONFIG,
            "validation": VALIDATION_CONFIG,
            "deployment": DEPLOYMENT_CONFIG,
            "reasoning": self._optimize_reasoning_config(),
        }
        
        self._log_optimization_summary(optimized_config)
        return optimized_config
    
    def _optimize_reasoning_config(self) -> Dict[str, Any]:
        """Optimize reasoning model configuration based on hardware and model"""
        reasoning_config = REASONING_CONFIG.copy()
        
        if not reasoning_config["enable_reasoning"]:
            return reasoning_config
            
        # Adjust thinking length based on available memory
        gpu_memory_gb = min(self.hardware_info["gpu_memory"]) / (1024**3) if self.hardware_info["gpu_available"] else 0
        model_memory = self.model_info["memory_gb"]
        
        # Calculate safe thinking length
        if gpu_memory_gb > model_memory * 2:
            # High memory - can support longer thinking
            max_thinking = min(reasoning_config["max_thinking_length"], 2048)
        elif gpu_memory_gb > model_memory * 1.5:
            # Medium memory - moderate thinking
            max_thinking = min(reasoning_config["max_thinking_length"], 1024)
        else:
            # Low memory - shorter thinking
            max_thinking = min(reasoning_config["max_thinking_length"], 512)
        
        reasoning_config["max_thinking_length"] = max_thinking
        
        # Adjust data config for reasoning
        if reasoning_config["enable_reasoning"]:
            # Increase max sequence length to accommodate thinking + response
            original_max_length = DATA_CONFIG["max_seq_length"]
            total_length = max_thinking + original_max_length
            
            # Cap total length based on model capability
            if "phi" in self.model_info["name"].lower():
                max_model_length = 4096
            elif "llama" in self.model_info["name"].lower():
                max_model_length = 8192
            else:
                max_model_length = 4096
            
            reasoning_config["adjusted_max_seq_length"] = min(total_length, max_model_length)
            
            self.logger.info(f"🧠 Reasoning optimization:")
            self.logger.info(f"   - Max thinking length: {max_thinking}")
            self.logger.info(f"   - Adjusted sequence length: {reasoning_config['adjusted_max_seq_length']}")
            if reasoning_config.get("reasoning_token"):
                self.logger.info(f"   - Using thinking tokens: {reasoning_config['reasoning_token']} ... {reasoning_config['reasoning_end_token']}")
        
        return reasoning_config

    def _log_optimization_summary(self, config: Dict[str, Any]):
        """Log optimization summary"""
        self.logger.info("🚀 Configuration Optimization Summary:")
        self.logger.info(f"  📦 Batch Size: {config['training']['per_device_train_batch_size']}")
        self.logger.info(f"  🔄 Gradient Accumulation: {config['training']['gradient_accumulation_steps']}")
        self.logger.info(f"  🎯 Effective Batch Size: {config['training']['per_device_train_batch_size'] * config['training']['gradient_accumulation_steps']}")
        self.logger.info(f"  🧬 LoRA Rank: {config['lora']['r']}, Alpha: {config['lora']['lora_alpha']}")
        self.logger.info(f"  🎚️ Precision: {config['training'].get('mixed_precision', 'fp32')}")
        self.logger.info(f"  👥 DataLoader Workers: {config['training']['dataloader_num_workers']}")
        
        # Add reasoning summary
        if config['reasoning']['enable_reasoning']:
            self.logger.info("🧠 Reasoning Model Configuration:")
            self.logger.info(f"  💭 Max Thinking Length: {config['reasoning']['max_thinking_length']}")
            self.logger.info(f"  📏 Adjusted Sequence Length: {config['reasoning'].get('adjusted_max_seq_length', 'Not calculated')}")
            if config['reasoning'].get('hide_thinking_tags', False):
                self.logger.info("  🤐 Silent Thinking: ENABLED (thinking tags will be hidden from users)")
            else:
                self.logger.info(f"  🏷️ Thinking Tags: {config['reasoning']['reasoning_token']} ... {config['reasoning']['reasoning_end_token']}")
            self.logger.info(f"  🎯 Chain-of-Thought: {'Enabled' if config['reasoning'].get('chain_of_thought', False) else 'Disabled'}")
        else:
            self.logger.info("💬 Standard Model Configuration: Reasoning disabled")
    
    def save_config_summary(self, config: Dict[str, Any], output_path: str = "config_summary.json"):
        """Save configuration summary for reference"""
        summary = {
            "generated_at": "Configuration loaded successfully" if not TORCH_AVAILABLE else str(torch.utils.data.get_worker_info() or "main_process"),
            "hardware_info": self.hardware_info,
            "model_info": self.model_info,
            "optimized_config": config,
            "resource_usage": {
                "gpu_memory_usage": f"{HARDWARE_CONFIG['gpu_memory_fraction'] * 100:.0f}%",
                "cpu_usage": f"{HARDWARE_CONFIG.get('cpu_usage', 0.8) * 100:.0f}%",
                "ram_usage": f"{HARDWARE_CONFIG.get('ram_usage', 0.85) * 100:.0f}%",
            }
        }
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, default=str)
            self.logger.info(f"💾 Configuration summary saved to: {output_path}")
        except Exception as e:
            self.logger.error(f"❌ Failed to save configuration summary: {e}")


def load_intelligent_config() -> Tuple[Dict[str, Any], IntelligentConfigLoader]:
    """
    Main function to load and optimize configuration
    Returns optimized config and the loader instance
    """
    loader = IntelligentConfigLoader()
    
    # Validate configuration
    validate_config()
    
    # Validate input files
    if not loader.validate_input_file():
        raise ValueError("Input file validation failed")
    
    # Load system prompts
    system_prompts = loader.load_system_prompt()
    
    # Generate optimized configuration
    optimized_config = loader.generate_optimized_config()
    
    # Add system prompts to config
    optimized_config["system_prompts"] = system_prompts
    
    # Save configuration summary
    loader.save_config_summary(optimized_config)
    
    return optimized_config, loader


if __name__ == "__main__":
    """Test the configuration loader"""
    try:
        config, loader = load_intelligent_config()
        print("✅ Configuration loaded successfully!")
        print(f"🎯 Model: {config['model']['name']}")
        print(f"📊 Batch size: {config['training']['per_device_train_batch_size']}")
        print(f"🧬 LoRA rank: {config['lora']['r']}")
        
        # Show reasoning info if enabled
        if config['reasoning']['enable_reasoning']:
            print(f"🧠 Reasoning: Enabled (thinking length: {config['reasoning']['max_thinking_length']})")
        else:
            print("💬 Reasoning: Disabled (standard conversational AI)")
        
    except Exception as e:
        print(f"❌ Configuration loading failed: {e}")
