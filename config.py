"""
Fine-Tuning Configuration File
=============================    # 🎨 REASONING PROMPT STYLE - How to format thinking
    "reasoning_format": "chain_of_thought",  # Options: "chain_of_thought", "step_by_step", "custom"
    "chain_of_thought": True,                # Enable chain-of-thought reasoning style
    "show_thinking_to_user": False,          # Should users see the thinking process? (legacy setting)is file contains all the configuration settings for fine-tuning LLMs.
Modify the values below according to your needs.
"""

"""
🚀 SUPER EASY FINE-TUNING CONFIGURATION
======================================
This file lets you customize your AI model training.
Just change the settings below - it's as easy as filling out a form!

🔧 WHAT YOU NEED TO DO:
1. Choose your AI model (Section 1) 
2. Set your training data file name (Section 3)
3. Run the training!

Everything else is automatically optimized for you! 🎯
"""

# =============================================================================
# 🤖 SECTION 1: CHOOSE YOUR AI MODEL 
# =============================================================================

# 🏠 MODEL OPTIONS - Pick ONE option by setting it to True, others to False
MODEL_OPTIONS = {
    # 🏠 OPTION 1: Use HuggingFace Models (Most Popular)
    # ✅ Good for: General use, lots of model choices
    # 💻 Needs: Internet connection to download
    # 🔥 Popular choices: Phi, Llama, Mistral models
    "use_transformers": True,
    "transformers_model": "microsoft/Phi-3-mini-4k-instruct",
    
    # ⚡ OPTION 2: Use Unsloth Models (Super Fast Training)
    # ✅ Good for: Fastest training, saves time and money  
    # 💻 Needs: Internet connection, works best with NVIDIA GPUs
    # 🚀 Benefit: 2x faster training than regular models
    "use_unsloth": False,
    "unsloth_model": "unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
    
    # 📁 OPTION 3: Use Your Own Model Files
    # ✅ Good for: Using models you already downloaded
    # 💻 Needs: Model files stored on your computer
    # 🔒 Benefit: Works offline, full privacy
    "use_local": False,
    "local_model_path": "./models/my-local-model",
}

# 🧠 SPECIAL MODEL TYPES - Choose what kind of AI you're training
REASONING_CONFIG = {
    # 🤔 REASONING MODELS - For AI that "thinks" before answering
    # ✅ Good for: Math problems, complex questions, step-by-step thinking
    # 🧠 How it works: AI shows its thinking process like humans do
    # 📚 Examples: OpenAI o1, QwQ, DeepSeek-R1, Llama-3-reasoning
    "enable_reasoning": True,           # Set to True for thinking models
    
    # 🎯 REASONING SETTINGS (only used if enable_reasoning = True)
    "reasoning_token": "<|thinking|>",   # Special token that starts thinking
    "reasoning_end_token": "<|/thinking|>",  # Special token that ends thinking
    "max_thinking_length": 8192,        # How long the AI can "think" (in tokens)
    "thinking_in_training": True,        # Should AI practice thinking during training?
    
    # 🤐 SILENT THINKING MODE - Hide thinking process from users
    "hide_thinking_tags": True,          # Remove <|thinking|> tags from final output (silent thinking)
    "strip_thinking_content": True,      # Remove the thinking content completely from responses
    
    # 🎨 REASONING PROMPT STYLE - How to format thinking
    "reasoning_format": "chain_of_thought",  # Options: "chain_of_thought", "step_by_step", "custom"
    "show_thinking_to_user": False,      # Should users see the thinking process? (legacy setting)
}

# 📊 MODEL SETTINGS - Technical stuff (automatically optimized for you!)
MODEL_CONFIG = {
    "max_seq_length": 2048,        # How long conversations can be (bigger = longer chats)
    "dtype": None,                 # Number precision (auto-detected for best performance)
    "load_in_4bit": True,         # Compress model to save memory (recommended: True)
    "load_in_8bit": False,        # Alternative compression (use if 4bit doesn't work)
    "trust_remote_code": True,    # Allow downloading custom model code (safe for popular models)
}

# =============================================================================
# 💻 SECTION 2: COMPUTER POWER SETTINGS (Auto-optimized - usually don't change!)
# =============================================================================

# 🖥️ HARDWARE SETTINGS - Your computer will be automatically detected and optimized
HARDWARE_CONFIG = {
    # 🎮 GPU SETTINGS - Graphics card usage
    "num_gpus": "auto",           # How many GPUs to use (auto = use all available)
    "gpu_memory_fraction": 0.95,  # How much GPU memory to use (95% = almost all)
    "cpu_cores": "auto",          # CPU cores to use (auto = optimal amount)
    "ram_usage": 0.85,           # RAM memory to use (85% = safe amount)
    
    # ⚡ PERFORMANCE BOOSTS - Speed and memory optimizations
    "use_gradient_checkpointing": True,    # Save memory during training (recommended: True)
    "dataloader_num_workers": "auto",     # How many workers load data (auto = optimal)
    "pin_memory": True,                   # Speed up data transfer (recommended: True)
    "mixed_precision": "auto",            # Use faster math (auto = best for your GPU)
}

# =============================================================================
# 📚 SECTION 3: YOUR TRAINING DATA (This is what you need to change!)
# =============================================================================

# 📁 DATA FILES - Tell the system where your training data is
DATA_CONFIG = {
    # 📝 MAIN SETTINGS - Change these for your project
    "input_file": "training.jsonl",       # 👈 PUT YOUR DATA FILE NAME HERE!
    "system_prompt_file": "system_prompt.json",  # File with instructions for your AI
    
    # 🔄 DATA PROCESSING - How to handle your training data
    "validation_split": 0.1,              # Save 10% of data for testing (0.1 = 10%)
    "shuffle_data": True,                 # Mix up the data order (recommended: True)
    "max_samples": None,                  # Limit training examples (None = use all)
    
    # 📝 DATA FORMAT - How to structure the training
    "input_template": "### Input: {input}\n### Output: {output}",  # How to format each example
    "chat_template": True,                # Use chat format for conversation models
}

# =============================================================================
# 💾 SECTION 4: WHERE TO SAVE YOUR TRAINED MODEL
# =============================================================================

# 📁 OUTPUT SETTINGS - Where your trained AI model will be saved
OUTPUT_CONFIG = {
    "output_dir": "./outputs",            # Folder where models are saved
    "model_name": "my-finetuned-model",   # 👈 GIVE YOUR MODEL A NAME!
    "save_steps": 500,                    # Save progress every 500 steps
    "save_total_limit": 3,                # Keep only the last 3 saves (saves disk space)
    "logging_dir": "./logs",              # Folder for training logs
    
    # 🚀 EXPORT OPTIONS - Different formats for using your model
    "save_gguf": True,                    # Save for fast inference (recommended: True)
    "gguf_quantization": "q4_k_m",        # Compression level (q4_k_m = good balance)
    "save_safetensors": True,             # Save in secure format (recommended: True)
}

# =============================================================================
# 🎓 SECTION 5: TRAINING SETTINGS (Auto-optimized - beginners can skip!)
# =============================================================================

# 🏃‍♂️ TRAINING BASICS - How long and fast to train
TRAINING_CONFIG = {
    # ⏰ TIME SETTINGS
    "num_epochs": 3,                      # How many times to see all data (3 = good start)
    "learning_rate": 2e-4,               # How fast AI learns (2e-4 = good default)
    "batch_size": "auto",                # How many examples at once (auto = optimal)
    "gradient_accumulation_steps": "auto", # Memory trick for bigger batches (auto = optimal)
    
    # 🎯 ADVANCED SETTINGS - Usually don't need to change these
    "warmup_ratio": 0.03,                # Slow start percentage (3% warmup)
    "weight_decay": 0.01,                # Prevent overfitting (0.01 = light regularization)
    "max_grad_norm": 1.0,                # Prevent training explosions (1.0 = safe)
    "lr_scheduler_type": "cosine",       # Learning rate pattern (cosine = smooth)
    
    # ⚙️ OPTIMIZER SETTINGS - The math behind training
    "optimizer": "adamw_torch",          # Training algorithm (adamw = modern and good)
    "adam_beta1": 0.9,                   # Momentum setting 1 (0.9 = standard)
    "adam_beta2": 0.999,                 # Momentum setting 2 (0.999 = standard)
    "adam_epsilon": 1e-8,                # Numerical stability (1e-8 = safe)
}

# =============================================================================
# 🧬 SECTION 6: LORA SETTINGS (Efficient training method - auto-optimized!)
# =============================================================================

# 🔬 LORA CONFIG - Smart way to train models efficiently
LORA_CONFIG = {
    "use_lora": True,                     # Use efficient training method (recommended: True)
    "lora_rank": "auto",                  # Training complexity (auto = optimal for your model)
    "lora_alpha": "auto",                 # Training strength (auto = 2x rank, which is good)
    "lora_dropout": 0.05,                # Prevent overfitting (5% dropout)
    
    # 🎯 TARGET MODULES - Which parts of AI to train (auto-detected)
    "target_modules": "auto",             # Which layers to train (auto = best for your model)
    
    # 🚀 ADVANCED LORA - Cutting-edge techniques
    "use_rslora": False,                  # Rank Stabilized LoRA (experimental)
    "use_dora": False,                    # DoRA technique (experimental) 
    "lora_bias": "none",                  # Bias training (none = standard)
}

# =============================================================================
# 📊 SECTION 7: MONITORING & TRACKING (Watch your training progress!)
# =============================================================================

# 📈 LOGGING SETTINGS - How to track training progress
LOGGING_CONFIG = {
    "log_level": "INFO",                  # How detailed logs should be (INFO = just important stuff)
    "logging_steps": 10,                  # Show progress every 10 steps
    "eval_steps": 500,                    # Test model every 500 steps
    "save_logs": True,                    # Save logs to file (recommended: True)
    
    # 🌐 ONLINE MONITORING - Optional cloud tracking
    "use_wandb": False,                   # Use Weights & Biases (advanced users)
    "wandb_project": "my-ai-training",    # Project name for W&B
    "use_tensorboard": True,              # Use TensorBoard (recommended: True)
}

# =============================================================================
# ⚙️ SECTION 8: ADVANCED SETTINGS (Experts only - don't change unless you know what you're doing!)
# =============================================================================

# 🚀 PERFORMANCE SETTINGS - Advanced optimizations
ADVANCED_CONFIG = {
    # 💨 SPEED OPTIMIZATIONS
    "use_flash_attention": True,          # Faster attention (recommended: True)
    "gradient_checkpointing": True,       # Trade speed for memory (recommended: True)
    "dataloader_pin_memory": True,        # Faster data loading (recommended: True)
    
    # 🎯 PRECISION SETTINGS - Number accuracy vs speed
    "bf16": "auto",                       # Use bfloat16 if available (auto = smart choice)
    "fp16": False,                        # Use float16 (backup option)
    "tf32": True,                         # Use TensorFloat-32 on newer GPUs (recommended: True)
    
    # 🎲 REPRODUCIBILITY SETTINGS
    "seed": 42,                           # Random seed for consistent results
    "deterministic": False,               # Exact same results every time (slower)
    "benchmark": True,                    # Optimize for your specific hardware
}

# =============================================================================
# 🧪 SECTION 9: VALIDATION & TESTING (Check if your AI is learning well!)
# =============================================================================

# ✅ VALIDATION SETTINGS - Test your model during training
VALIDATION_CONFIG = {
    "do_eval": True,                      # Test model during training (recommended: True)
    "eval_strategy": "steps",             # When to test ("steps" = every N steps)
    "eval_steps": 500,                    # Test every 500 training steps
    "eval_accumulation_steps": 1,         # How many test batches to combine
    
    # ⏰ EARLY STOPPING - Stop training if model stops improving
    "early_stopping": False,              # Stop early if no improvement (False = train full time)
    "early_stopping_patience": 3,        # How many bad tests before stopping
    "early_stopping_threshold": 0.001,   # Minimum improvement to continue
}

# =============================================================================
# 🚀 SECTION 10: DEPLOYMENT SETTINGS (How to use your trained model!)
# =============================================================================

# 📦 EXPORT SETTINGS - Different formats for different uses
DEPLOYMENT_CONFIG = {
    # 📁 EXPORT FORMATS - Which file types to create
    "export_formats": ["safetensors", "gguf"],  # safetensors = secure, gguf = fast inference
    
    # ⚡ GGUF SETTINGS - For super fast AI responses
    "gguf_settings": {
        "quantization_method": "q4_k_m",   # Compression level (q4_k_m = good balance)
        "context_length": 2048,            # How much conversation to remember
    },
    
    # 🎯 OPTIMIZATION SETTINGS
    "optimize_for_inference": True,        # Make model faster for actual use
    "merge_adapters": True,               # Combine training parts into one model
}

# =============================================================================
# 🚫 DON'T TOUCH THIS SECTION - System validation code
# =============================================================================

def validate_config():
    """Check if your settings are correct"""
    # Make sure only one model option is selected
    model_options = [MODEL_OPTIONS["use_transformers"], 
                    MODEL_OPTIONS["use_unsloth"], 
                    MODEL_OPTIONS["use_local"]]
    
    if sum(model_options) != 1:
        raise ValueError("❌ ERROR: Please select exactly ONE model option in MODEL_OPTIONS")
    
    # Check if GPU memory setting is safe
    if HARDWARE_CONFIG["gpu_memory_fraction"] > 0.99:
        print("⚠️ WARNING: Using >99% GPU memory may cause crashes. Consider using 0.95 or less.")
    
    # Check if training data file exists
    import os
    if not os.path.exists(DATA_CONFIG["input_file"]):
        print(f"⚠️ WARNING: Training file '{DATA_CONFIG['input_file']}' not found")
        print("💡 TIP: Make sure your training data file is in the same folder as this config file")
    
    # Check reasoning model settings
    if REASONING_CONFIG["enable_reasoning"]:
        if REASONING_CONFIG["max_thinking_length"] < 512:
            print("⚠️ WARNING: max_thinking_length might be too short for reasoning models")
    
    print("✅ Configuration looks good!")

def get_model_info():
    """Get information about which model you selected"""
    if MODEL_OPTIONS["use_transformers"]:
        return "transformers", MODEL_OPTIONS["transformers_model"]
    elif MODEL_OPTIONS["use_unsloth"]:
        return "unsloth", MODEL_OPTIONS["unsloth_model"]
    else:
        return "local", MODEL_OPTIONS["local_model_path"]

def get_quick_start_tips():
    """Show helpful tips for beginners"""
    print("🎯 QUICK START TIPS:")
    print("1. 📝 Put your training data in 'training.jsonl' file")
    print("2. 🤖 Choose your model in Section 1 (Phi-3 is great for beginners)")
    print("3. 🚀 Run: python main.py")
    print("4. ☕ Wait for training to complete (grab some coffee!)")
    print("5. 🎉 Your AI model will be saved in the 'outputs' folder!")
    
    # Show reasoning tips if enabled
    if REASONING_CONFIG["enable_reasoning"]:
        print("\n🧠 REASONING MODEL TIPS:")
        print("- Your AI will learn to 'think' before answering")
        print("- Great for math, logic, and complex problems")
        print("- Training might take longer but results are better!")

# Auto-check your configuration when you import this file
if __name__ == "__main__":
    print("🔍 Checking your configuration...")
    validate_config()
    source, model = get_model_info()
    print(f"📊 Selected model: {model} (source: {source})")
    
    if REASONING_CONFIG["enable_reasoning"]:
        print("🧠 Reasoning mode: ENABLED (AI will learn to think step-by-step)")
    else:
        print("💬 Normal mode: ENABLED (standard conversational AI)")
        
    print("\n" + "="*60)
    get_quick_start_tips()
    print("="*60)