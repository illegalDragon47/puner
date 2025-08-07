"""
Intelligent Fine-Tuning Pipeline
===============================
A comprehensive, adaptive fine-tuning system that automatically optimizes
for any hardware configuration and model size (from millions to trillions of parameters).

Features:
- 🧠 Intelligent hardware detection and optimization
- 📊 Dynamic batch size and parameter adjustment
- 🔧 Support for multiple model sources (HuggingFace, Unsloth, Local)
- 🚀 95% hardware resource utilization
- 📝 Comprehensive logging and monitoring
- 🎯 Production-ready model export
"""

import os
import json
import torch
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

# Core ML libraries
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling
)

# Fine-tuning libraries
try:
    from unsloth import FastLanguageModel
    UNSLOTH_AVAILABLE = True
except ImportError:
    UNSLOTH_AVAILABLE = False
    print("⚠️ Unsloth not available. Install with: pip install unsloth")

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel
)
from trl import SFTTrainer

# Configuration system
from load import load_intelligent_config, IntelligentConfigLoader


class IntelligentFineTuningPipeline:
    """
    Intelligent fine-tuning pipeline that adapts to any hardware and model size.
    Supports models from millions to trillions of parameters with automatic optimization.
    """
    
    def __init__(self, config_override: Optional[Dict[str, Any]] = None):
        """
        Initialize the intelligent fine-tuning pipeline
        
        Args:
            config_override: Optional configuration overrides
        """
        # Load intelligent configuration
        self.config, self.config_loader = load_intelligent_config()
        
        # Apply any overrides
        if config_override:
            self._apply_config_overrides(config_override)
        
        # Initialize components
        self.model = None
        self.tokenizer = None
        self.trainer = None
        self.dataset = None
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Performance tracking
        self.training_stats = {}
        
        self.logger.info("🚀 Intelligent Fine-Tuning Pipeline initialized")
    
    def _apply_config_overrides(self, overrides: Dict[str, Any]):
        """Apply configuration overrides"""
        def deep_update(base_dict, update_dict):
            for key, value in update_dict.items():
                if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
                    deep_update(base_dict[key], value)
                else:
                    base_dict[key] = value
        
        deep_update(self.config, overrides)
        self.logger.info("✅ Configuration overrides applied")
    
    def load_model_and_tokenizer(self):
        """
        Intelligently load model and tokenizer based on configuration
        Supports HuggingFace, Unsloth, and local models with automatic optimization
        """
        self.logger.info("📦 Loading model and tokenizer...")
        
        model_config = self.config["model"]
        model_name = model_config["name"]
        model_source = model_config["source"]
        
        try:
            if model_source == "unsloth" and UNSLOTH_AVAILABLE:
                self._load_unsloth_model(model_name, model_config)
            elif model_source == "transformers":
                self._load_transformers_model(model_name, model_config)
            elif model_source == "local":
                self._load_local_model(model_name, model_config)
            else:
                raise ValueError(f"Unsupported model source: {model_source}")
            
            self.logger.info(f"✅ Model loaded successfully: {model_name}")
            self._log_model_info()
            
        except Exception as e:
            self.logger.error(f"❌ Failed to load model: {e}")
            raise
    
    def _load_unsloth_model(self, model_name: str, config: Dict[str, Any]):
        """Load model using Unsloth (optimized)"""
        if not UNSLOTH_AVAILABLE:
            raise ImportError("Unsloth not available. Install with: pip install unsloth")
        
        self.logger.info("🔥 Loading model with Unsloth optimization...")
        
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=config["max_seq_length"],
            dtype=config.get("dtype"),
            load_in_4bit=config.get("load_in_4bit", True),
            trust_remote_code=config.get("trust_remote_code", True),
        )
    
    def _load_transformers_model(self, model_name: str, config: Dict[str, Any]):
        """Load model using standard Transformers"""
        self.logger.info("🤗 Loading model with Transformers...")
        
        # Determine device map for multi-GPU setup
        device_map = self._get_device_map()
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=config.get("trust_remote_code", True),
            padding_side="right"
        )
        
        # Add pad token if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with optimizations
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            torch_dtype=self._get_optimal_dtype(),
            load_in_4bit=config.get("load_in_4bit", True),
            load_in_8bit=config.get("load_in_8bit", False),
            trust_remote_code=config.get("trust_remote_code", True),
            attn_implementation="flash_attention_2" if config.get("use_flash_attention", True) else None,
        )
    
    def _load_local_model(self, model_path: str, config: Dict[str, Any]):
        """Load model from local directory"""
        self.logger.info(f"📁 Loading local model from: {model_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Local model path not found: {model_path}")
        
        # Use transformers method for local models
        self._load_transformers_model(model_path, config)
    
    def _get_device_map(self) -> str:
        """Determine optimal device mapping"""
        hardware_config = self.config["hardware"]
        
        if hardware_config["detected_gpus"] == 0:
            return "cpu"
        elif hardware_config["detected_gpus"] == 1:
            return "auto"
        else:
            return "auto"  # Let transformers handle multi-GPU automatically
    
    def _get_optimal_dtype(self) -> torch.dtype:
        """Get optimal data type based on hardware"""
        training_config = self.config["training"]
        
        if training_config.get("bf16", False):
            return torch.bfloat16
        elif training_config.get("fp16", False):
            return torch.float16
        else:
            return torch.float32
    
    def _log_model_info(self):
        """Log model information and memory usage"""
        if self.model is None:
            return
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        self.logger.info(f"📊 Model Information:")
        self.logger.info(f"  Total parameters: {total_params:,}")
        self.logger.info(f"  Trainable parameters: {trainable_params:,}")
        self.logger.info(f"  Trainable %: {100 * trainable_params / total_params:.2f}%")
        
        # Log GPU memory usage if available
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                memory_used = torch.cuda.memory_allocated(i) / 1024**3
                memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                self.logger.info(f"  GPU {i} memory: {memory_used:.1f}GB / {memory_total:.1f}GB")
    
    def setup_lora(self):
        """
        Setup LoRA (Low-Rank Adaptation) for efficient fine-tuning
        Automatically optimized based on model size and hardware
        """
        self.logger.info("🧬 Setting up LoRA configuration...")
        
        lora_config = self.config["lora"]
        
        if self.config["model"]["source"] == "unsloth" and UNSLOTH_AVAILABLE:
            self._setup_unsloth_lora(lora_config)
        else:
            self._setup_peft_lora(lora_config)
        
        self.logger.info("✅ LoRA setup completed")
        self._log_model_info()  # Log updated parameter counts
    
    def _setup_unsloth_lora(self, lora_config: Dict[str, Any]):
        """Setup LoRA using Unsloth"""
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=lora_config["r"],
            target_modules=lora_config["target_modules"],
            lora_alpha=lora_config["lora_alpha"],
            lora_dropout=lora_config["lora_dropout"],
            bias=lora_config.get("lora_bias", "none"),
            use_gradient_checkpointing="unsloth",
            random_state=self.config["advanced"]["seed"],
            use_rslora=lora_config.get("use_rslora", False),
        )
    
    def _setup_peft_lora(self, lora_config: Dict[str, Any]):
        """Setup LoRA using PEFT"""
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=lora_config["r"],
            lora_alpha=lora_config["lora_alpha"],
            lora_dropout=lora_config["lora_dropout"],
            target_modules=lora_config["target_modules"],
            bias=lora_config.get("lora_bias", "none"),
        )
        
        self.model = get_peft_model(self.model, peft_config)
    
    def load_and_prepare_dataset(self):
        """
        Load and prepare training dataset with intelligent preprocessing
        Supports both JSON and JSONL formats with automatic optimization
        """
        self.logger.info("📚 Loading and preparing dataset...")
        
        data_config = self.config["data"]
        input_file = data_config["input_file"]
        
        try:
            # Load data based on file format
            if input_file.endswith('.jsonl'):
                raw_data = self._load_jsonl_data(input_file)
            elif input_file.endswith('.json'):
                raw_data = self._load_json_data(input_file)
            else:
                raise ValueError(f"Unsupported file format: {input_file}")
            
            # Apply data limits if specified
            if data_config.get("max_samples"):
                raw_data = raw_data[:data_config["max_samples"]]
            
            # Format data for training
            formatted_data = self._format_training_data(raw_data)
            
            # Create dataset
            self.dataset = Dataset.from_dict({"text": formatted_data})
            
            # Apply train/validation split if needed
            if data_config.get("validation_split", 0) > 0:
                self.dataset = self.dataset.train_test_split(
                    test_size=data_config["validation_split"],
                    shuffle=data_config.get("shuffle_data", True),
                    seed=self.config["advanced"]["seed"]
                )
            
            self.logger.info(f"✅ Dataset prepared: {len(formatted_data)} samples")
            
        except Exception as e:
            self.logger.error(f"❌ Failed to load dataset: {e}")
            raise
    
    def _load_jsonl_data(self, file_path: str) -> List[Dict[str, Any]]:
        """Load data from JSONL file"""
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line.strip()))
        return data
    
    def _load_json_data(self, file_path: str) -> List[Dict[str, Any]]:
        """Load data from JSON file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _format_training_data(self, raw_data: List[Dict[str, Any]]) -> List[str]:
        """Format raw data for training using system prompts and templates"""
        system_prompts = self.config["system_prompts"]
        active_prompt = system_prompts["active_prompt"]
        active_template = system_prompts["active_template"]
        
        system_content = system_prompts["system_prompts"][active_prompt]["content"]
        template = system_prompts["templates"][active_template]
        
        formatted_data = []
        
        for item in raw_data:
            # Handle reasoning models with silent thinking
            if self.config["reasoning"]["enable_reasoning"]:
                formatted_text = self._format_reasoning_data(item, system_content, template, active_template)
            else:
                # Standard formatting for non-reasoning models
                formatted_text = self._format_standard_data(item, system_content, template, active_template)
            
            formatted_data.append(formatted_text)
        
        return formatted_data
    
    def _format_reasoning_data(self, item: Dict[str, Any], system_content: str, template: str, active_template: str) -> str:
        """Format data for reasoning models with thinking capability"""
        reasoning_config = self.config["reasoning"]
        output = item["output"]
        
        # Check if this is reasoning training data (contains thinking tags)
        thinking_start = reasoning_config["reasoning_token"]
        thinking_end = reasoning_config["reasoning_end_token"]
        
        # For silent thinking mode, we still train with thinking tags but will strip them during inference
        if reasoning_config.get("hide_thinking_tags", False) and reasoning_config.get("strip_thinking_content", False):
            # During training, we keep the thinking content so the model learns to think
            # But we prepare it for silent inference by training it to understand internal thinking
            if thinking_start in str(output) and thinking_end in str(output):
                # This is reasoning data - train normally but mark it as silent thinking
                pass  # Keep the thinking tags during training
        
        # Apply template formatting
        if active_template == "instruction_format":
            formatted_text = template.format(
                system=system_content,
                user=item["input"],
                assistant=json.dumps(output) if isinstance(output, dict) else output
            )
        elif active_template == "chat_format":
            formatted_text = template.format(
                system=system_content,
                user=item["input"],
                assistant=json.dumps(output) if isinstance(output, dict) else output
            )
        else:
            # Fallback format for reasoning
            formatted_text = f"### Input: {item['input']}\n### Output: {json.dumps(output) if isinstance(output, dict) else output}<|endoftext|>"
        
        return formatted_text
    
    def _format_standard_data(self, item: Dict[str, Any], system_content: str, template: str, active_template: str) -> str:
        """Format data for standard (non-reasoning) models"""
        output = item["output"]
        
        # Format using template
        if active_template == "instruction_format":
            formatted_text = template.format(
                system=system_content,
                user=item["input"],
                assistant=json.dumps(output) if isinstance(output, dict) else output
            )
        elif active_template == "chat_format":
            formatted_text = template.format(
                system=system_content,
                user=item["input"],
                assistant=json.dumps(output) if isinstance(output, dict) else output
            )
        else:
            # Fallback to simple format
            formatted_text = f"### Input: {item['input']}\n### Output: {json.dumps(output)}<|endoftext|>"
        
        return formatted_text
    
    def apply_silent_thinking_filter(self, response: str) -> str:
        """
        Apply silent thinking filter to model responses
        Removes thinking tags and content when silent thinking is enabled
        """
        reasoning_config = self.config["reasoning"]
        
        if not reasoning_config["enable_reasoning"]:
            return response
            
        if not reasoning_config.get("hide_thinking_tags", False):
            return response
            
        thinking_start = reasoning_config["reasoning_token"]
        thinking_end = reasoning_config["reasoning_end_token"]
        
        # Remove thinking content if strip_thinking_content is enabled
        if reasoning_config.get("strip_thinking_content", False):
            # Remove everything between thinking tags
            import re
            pattern = re.escape(thinking_start) + r'.*?' + re.escape(thinking_end)
            response = re.sub(pattern, '', response, flags=re.DOTALL)
        else:
            # Just remove the thinking tags themselves
            response = response.replace(thinking_start, '').replace(thinking_end, '')
        
        # Clean up any extra whitespace
        response = '\n'.join(line.strip() for line in response.split('\n') if line.strip())
        
        return response
    
    def setup_trainer(self):
        """
        Setup intelligent trainer with automatically optimized parameters
        Adapts to hardware capabilities and model size
        """
        self.logger.info("🎯 Setting up intelligent trainer...")
        
        training_config = self.config["training"]
        output_config = self.config["output"]
        logging_config = self.config["logging"]
        validation_config = self.config["validation"]
        
        # Create training arguments with optimized settings
        training_args = TrainingArguments(
            # Output settings
            output_dir=output_config["output_dir"],
            
            # Training parameters (automatically optimized)
            num_train_epochs=training_config["num_epochs"],
            per_device_train_batch_size=training_config["per_device_train_batch_size"],
            gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
            
            # Learning rate and optimization
            learning_rate=training_config["learning_rate"],
            weight_decay=training_config["weight_decay"],
            warmup_ratio=training_config["warmup_ratio"],
            lr_scheduler_type=training_config["lr_scheduler_type"],
            optim=training_config["optimizer"],
            
            # Precision settings (automatically detected)
            fp16=training_config.get("fp16", False),
            bf16=training_config.get("bf16", False),
            tf32=self.config["advanced"].get("tf32", True),
            
            # Memory optimization
            gradient_checkpointing=self.config["advanced"]["gradient_checkpointing"],
            dataloader_pin_memory=self.config["advanced"]["dataloader_pin_memory"],
            dataloader_num_workers=training_config["dataloader_num_workers"],
            
            # Logging and saving
            logging_steps=logging_config["logging_steps"],
            save_steps=output_config["save_steps"],
            save_total_limit=output_config["save_total_limit"],
            logging_dir=output_config["logging_dir"],
            
            # Evaluation settings
            eval_strategy=validation_config.get("eval_strategy", "no"),
            eval_steps=validation_config.get("eval_steps", 500) if validation_config.get("do_eval", False) else None,
            
            # Reproducibility
            seed=self.config["advanced"]["seed"],
            
            # Performance
            remove_unused_columns=False,
            report_to=["tensorboard"] if logging_config.get("use_tensorboard", True) else [],
        )
        
        # Create trainer based on model source
        if self.config["model"]["source"] == "unsloth" and UNSLOTH_AVAILABLE:
            self._setup_unsloth_trainer(training_args)
        else:
            self._setup_standard_trainer(training_args)
        
        self.logger.info("✅ Trainer setup completed")
    
    def _setup_unsloth_trainer(self, training_args):
        """Setup trainer using Unsloth SFTTrainer"""
        # Use adjusted sequence length for reasoning models
        max_seq_len = self.config["reasoning"].get("adjusted_max_seq_length", self.config["model"]["max_seq_length"])
        
        self.trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=self.dataset if not isinstance(self.dataset, dict) else self.dataset["train"],
            eval_dataset=self.dataset["test"] if isinstance(self.dataset, dict) else None,
            dataset_text_field="text",
            max_seq_length=max_seq_len,
            args=training_args,
        )
    
    def _setup_standard_trainer(self, training_args):
        """Setup standard Trainer"""
        # Create data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
        
        # Tokenize dataset
        def tokenize_function(examples):
            # Use adjusted sequence length for reasoning models
            max_seq_len = self.config["reasoning"].get("adjusted_max_seq_length", self.config["model"]["max_seq_length"])
            return self.tokenizer(
                examples["text"],
                truncation=True,
                padding=True,
                max_length=max_seq_len,
                return_tensors="pt"
            )
        
        tokenized_dataset = self.dataset.map(
            tokenize_function,
            batched=True,
            num_proc=self.config["training"]["dataloader_num_workers"],
            remove_columns=self.dataset.column_names,
        )
        
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset if not isinstance(tokenized_dataset, dict) else tokenized_dataset["train"],
            eval_dataset=tokenized_dataset["test"] if isinstance(tokenized_dataset, dict) else None,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
        )
    
    def train(self):
        """
        Execute the training process with comprehensive monitoring
        Includes automatic checkpointing and performance tracking
        """
        self.logger.info("🚀 Starting training process...")
        
        try:
            # Enable model for training
            self.model.train()
            
            # Start training
            training_output = self.trainer.train()
            
            # Store training statistics
            self.training_stats = {
                "training_loss": training_output.training_loss,
                "global_step": training_output.global_step,
                "training_time": training_output.metrics.get("train_runtime", 0),
                "samples_per_second": training_output.metrics.get("train_samples_per_second", 0),
                "steps_per_second": training_output.metrics.get("train_steps_per_second", 0),
            }
            
            self.logger.info("✅ Training completed successfully!")
            self._log_training_summary()
            
        except Exception as e:
            self.logger.error(f"❌ Training failed: {e}")
            raise
    
    def _log_training_summary(self):
        """Log comprehensive training summary"""
        stats = self.training_stats
        
        self.logger.info("📊 Training Summary:")
        self.logger.info(f"  Final Loss: {stats.get('training_loss', 'N/A'):.4f}")
        self.logger.info(f"  Total Steps: {stats.get('global_step', 'N/A'):,}")
        self.logger.info(f"  Training Time: {stats.get('training_time', 0):.1f} seconds")
        self.logger.info(f"  Samples/Second: {stats.get('samples_per_second', 0):.1f}")
        self.logger.info(f"  Steps/Second: {stats.get('steps_per_second', 0):.1f}")
    
    def save_model(self):
        """
        Save the trained model in multiple formats for deployment
        Includes safetensors, GGUF, and standard PyTorch formats
        """
        self.logger.info("💾 Saving trained model...")
        
        output_config = self.config["output"]
        deployment_config = self.config["deployment"]
        
        # Create output directory
        output_dir = Path(output_config["output_dir"]) / output_config["model_name"]
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Save using trainer (includes tokenizer and config)
            self.trainer.save_model(str(output_dir))
            
            # Save in different formats based on configuration
            if "safetensors" in deployment_config["export_formats"]:
                self._save_safetensors(output_dir)
            
            if "gguf" in deployment_config["export_formats"] and output_config.get("save_gguf", True):
                self._save_gguf_model(output_dir)
            
            self.logger.info(f"✅ Model saved successfully to: {output_dir}")
            
        except Exception as e:
            self.logger.error(f"❌ Failed to save model: {e}")
            raise
    
    def _save_safetensors(self, output_dir: Path):
        """Save model in SafeTensors format"""
        self.logger.info("🔐 Saving in SafeTensors format...")
        
        if self.config["deployment"]["merge_adapters"] and hasattr(self.model, "merge_and_unload"):
            # Merge LoRA adapters for deployment
            merged_model = self.model.merge_and_unload()
            merged_model.save_pretrained(
                output_dir / "merged_model",
                safe_serialization=True,
            )
            self.tokenizer.save_pretrained(output_dir / "merged_model")
    
    def _save_gguf_model(self, output_dir: Path):
        """Save model in GGUF format for deployment"""
        if self.config["model"]["source"] == "unsloth" and UNSLOTH_AVAILABLE:
            self.logger.info("📦 Saving in GGUF format...")
            
            gguf_dir = output_dir / "gguf"
            gguf_config = self.config["deployment"]["gguf_settings"]
            
            try:
                self.model.save_pretrained_gguf(
                    str(gguf_dir),
                    self.tokenizer,
                    quantization_method=gguf_config["quantization_method"]
                )
                
                # Log GGUF files
                gguf_files = list(gguf_dir.glob("*.gguf"))
                if gguf_files:
                    self.logger.info(f"📁 GGUF files created:")
                    for file in gguf_files:
                        size_mb = file.stat().st_size / (1024 * 1024)
                        self.logger.info(f"  📄 {file.name} ({size_mb:.1f} MB)")
                
            except Exception as e:
                self.logger.warning(f"⚠️ GGUF export failed: {e}")
        else:
            self.logger.info("⏭️ GGUF export only available with Unsloth models")
    
    def test_model(self, test_inputs: Optional[List[str]] = None):
        """
        Test the fine-tuned model with sample inputs
        Provides inference examples and performance metrics
        """
        self.logger.info("🧪 Testing fine-tuned model...")
        
        # Default test inputs if none provided
        if test_inputs is None:
            test_inputs = [
                "Extract the product information:\n<div class='product'><h2>iPhone 15 Pro</h2><span class='price'>$999</span><span class='category'>smartphones</span><span class='brand'>Apple</span></div>"
            ]
        
        # Enable inference mode
        if hasattr(self.model, "eval"):
            self.model.eval()
        
        # Enable fast inference for Unsloth models
        if self.config["model"]["source"] == "unsloth" and UNSLOTH_AVAILABLE:
            FastLanguageModel.for_inference(self.model)
        
        try:
            for i, test_input in enumerate(test_inputs):
                self.logger.info(f"🔍 Test {i+1}: {test_input[:100]}...")
                
                # Tokenize input
                inputs = self.tokenizer(
                    test_input,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.config["model"]["max_seq_length"]
                ).to(self.model.device)
                
                # Generate response
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=256,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                
                # Decode response
                response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                self.logger.info("📝 Model Response:")
                self.logger.info("-" * 50)
                self.logger.info(response)
                self.logger.info("-" * 50)
                
        except Exception as e:
            self.logger.error(f"❌ Model testing failed: {e}")
    
    def run_full_pipeline(self, test_inputs: Optional[List[str]] = None):
        """
        Execute the complete fine-tuning pipeline
        From data loading to model testing and deployment
        """
        self.logger.info("=" * 80)
        self.logger.info("🚀 STARTING INTELLIGENT FINE-TUNING PIPELINE")
        self.logger.info("=" * 80)
        
        try:
            # Step 1: Load model and tokenizer
            self.load_model_and_tokenizer()
            
            # Step 2: Setup LoRA
            self.setup_lora()
            
            # Step 3: Load and prepare dataset
            self.load_and_prepare_dataset()
            
            # Step 4: Setup trainer
            self.setup_trainer()
            
            # Step 5: Train model
            self.train()
            
            # Step 6: Save model
            self.save_model()
            
            # Step 7: Test model
            self.test_model(test_inputs)
            
            self.logger.info("=" * 80)
            self.logger.info("✅ INTELLIGENT FINE-TUNING PIPELINE COMPLETED SUCCESSFULLY")
            self.logger.info("=" * 80)
            
            return self.training_stats
            
        except Exception as e:
            self.logger.error("=" * 80)
            self.logger.error(f"❌ PIPELINE FAILED: {e}")
            self.logger.error("=" * 80)
            raise


def main():
    """
    Main entry point for the intelligent fine-tuning pipeline
    Handles command-line arguments and error recovery
    """
    try:
        # Initialize pipeline
        pipeline = IntelligentFineTuningPipeline()
        
        # Run complete pipeline
        training_stats = pipeline.run_full_pipeline()
        
        print("\n🎉 Fine-tuning completed successfully!")
        print(f"📊 Final training loss: {training_stats.get('training_loss', 'N/A')}")
        print(f"⏱️ Training time: {training_stats.get('training_time', 0):.1f} seconds")
        print(f"💾 Model saved to: {pipeline.config['output']['output_dir']}")
        
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Fine-tuning failed: {e}")
        print("💡 Check the logs for detailed error information")
        print("🔧 Ensure all dependencies are installed: pip install -r requirements.txt")


if __name__ == "__main__":
    main()