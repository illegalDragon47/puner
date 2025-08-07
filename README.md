# 🚀 Intelligent Fine-Tuning Pipeline

An advanced, adaptive fine-tuning system that automatically optimizes for any hardware configuration and model size (from millions to trillions of parameters).

## ✨ Features

- 🧠 **Intelligent Hardware Detection**: Automatically detects and optimizes for your GPU, CPU, and memory
- 📊 **Dynamic Parameter Optimization**: Adapts batch sizes, LoRA parameters, and training settings based on model size
- 🔧 **Multiple Model Sources**: Supports HuggingFace Transformers, Unsloth, and local models
- 🚀 **95% Hardware Utilization**: Maximizes your hardware resources for optimal performance
- 📝 **Comprehensive Logging**: Detailed monitoring and performance tracking
- 🎯 **Production Ready**: Exports models in multiple formats (SafeTensors, GGUF, PyTorch)
- 📚 **Flexible Data Formats**: Supports JSON and JSONL training data
- 🎨 **Customizable System Prompts**: Easy template management for different use cases

## 📁 Project Structure

```
Fine Tuning Demo/
├── config.py              # User-friendly configuration (MODIFY THIS)
├── load.py                 # Intelligent configuration loader (DO NOT MODIFY)
├── main.py                 # Main fine-tuning pipeline
├── example.py              # Usage examples
├── system_prompt.json      # System prompt templates
├── training.jsonl          # Training data template
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## 🔧 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Your Settings
Edit `config.py` to match your needs:

```python
# Choose your model source (set ONE to True)
MODEL_OPTIONS = {
    "use_transformers": True,           # HuggingFace models
    "transformers_model": "microsoft/Phi-3-mini-4k-instruct",
    
    "use_unsloth": False,              # Unsloth optimized models
    "unsloth_model": "unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
    
    "use_local": False,                # Local model directory
    "local_model_path": "./models/my-model",
}

# Hardware will be auto-detected and optimized
HARDWARE_CONFIG = {
    "gpu_memory_fraction": 0.95,       # Use 95% of GPU memory
    "num_gpus": "auto",                # Auto-detect GPUs
}

# Your training data
DATA_CONFIG = {
    "input_file": "training.jsonl",    # Your data file
}
```

### 3. Prepare Your Data
Create a `training.jsonl` file with your training data:

```jsonl
{"input": "Extract product info: <div><h2>iPhone 15</h2><span>$999</span></div>", "output": {"name": "iPhone 15", "price": "$999"}}
{"input": "Extract product info: <div><h2>Samsung TV</h2><span>$1200</span></div>", "output": {"name": "Samsung TV", "price": "$1200"}}
```

### 4. Run Training
```bash
# Basic usage
python main.py

# Or with examples
python example.py basic      # Basic training
python example.py custom     # Custom configuration  
python example.py step       # Step-by-step control
```

## ⚙️ Configuration Guide

### Model Configuration

#### Option 1: HuggingFace Transformers
```python
MODEL_OPTIONS = {
    "use_transformers": True,
    "transformers_model": "microsoft/Phi-3-mini-4k-instruct",
    # Supports any HuggingFace model
}
```

#### Option 2: Unsloth (Optimized)
```python
MODEL_OPTIONS = {
    "use_unsloth": True,
    "unsloth_model": "unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
    # Optimized models with 4-bit quantization
}
```

#### Option 3: Local Model
```python
MODEL_OPTIONS = {
    "use_local": True,
    "local_model_path": "./my-models/custom-model",
    # Use models stored locally
}
```

### Hardware Optimization

The system automatically detects and optimizes for:

- **GPUs**: Supports 1-8 GPUs with automatic memory management
- **Memory**: Uses 95% of available GPU/RAM by default
- **CPU**: Optimizes data loading and processing workers
- **Precision**: Auto-selects bf16/fp16/fp32 based on hardware

### Training Parameters

All parameters are automatically optimized, but you can override:

```python
TRAINING_CONFIG = {
    "num_epochs": 3,
    "learning_rate": 2e-4,
    "batch_size": "auto",              # Auto-calculated
    "gradient_accumulation_steps": "auto",
}
```

### LoRA Configuration

Automatically optimized based on model size:

```python
LORA_CONFIG = {
    "lora_rank": "auto",               # 16-128 based on model size
    "lora_alpha": "auto",              # Usually 2x rank
    "target_modules": "auto",          # Model-specific modules
}
```

## 📊 Supported Model Sizes

The system automatically adapts to different model sizes:

| Model Size | Category | LoRA Rank | Memory Usage | Batch Size |
|------------|----------|-----------|--------------|------------|
| 1B-7B      | Small    | 16-32     | 8-14 GB      | 4-8        |
| 7B-30B     | Medium   | 32-64     | 14-60 GB     | 2-4        |
| 30B-70B    | Large    | 64-128    | 60-140 GB    | 1-2        |
| 70B+       | XL       | 128+      | 140+ GB      | 1          |

## 📁 Data Formats

### JSONL Format (Recommended)
```jsonl
{"input": "Question or instruction", "output": "Expected response"}
{"input": "Another question", "output": {"structured": "response"}}
```

### JSON Format
```json
[
  {
    "input": "Question or instruction",
    "output": "Expected response"
  },
  {
    "input": "Another question", 
    "output": {"structured": "response"}
  }
]
```

## 🎨 System Prompts

Customize system prompts in `system_prompt.json`:

```json
{
  "system_prompts": {
    "product_extraction": {
      "role": "system",
      "content": "You are an expert product extraction system..."
    },
    "custom_task": {
      "role": "system", 
      "content": "Your custom system prompt here..."
    }
  },
  "active_prompt": "product_extraction"
}
```

## 💾 Model Export

Models are automatically exported in multiple formats:

- **SafeTensors**: Secure model format
- **GGUF**: Optimized for inference (Unsloth models only)
- **PyTorch**: Standard PyTorch format

```
outputs/
├── finetuned-model/
│   ├── pytorch_model.bin
│   ├── config.json
│   ├── tokenizer.json
│   └── merged_model/          # LoRA adapters merged
└── gguf/
    └── model-q4_k_m.gguf      # Quantized for deployment
```

## 📈 Monitoring

### TensorBoard
```bash
tensorboard --logdir=./logs
```

### Weights & Biases (Optional)
```python
LOGGING_CONFIG = {
    "use_wandb": True,
    "wandb_project": "my-finetuning",
}
```

### Console Output
Real-time monitoring of:
- GPU memory usage
- Training progress
- Performance metrics
- Hardware utilization

## 🔧 Advanced Usage

### Custom Training Loop
```python
from main import IntelligentFineTuningPipeline

# Create pipeline
pipeline = IntelligentFineTuningPipeline()

# Load model
pipeline.load_model_and_tokenizer()

# Setup LoRA
pipeline.setup_lora()

# Custom dataset processing
pipeline.load_and_prepare_dataset()

# Train with monitoring
pipeline.train()

# Export models
pipeline.save_model()
```

### Configuration Overrides
```python
custom_config = {
    "training": {
        "num_epochs": 10,
        "learning_rate": 1e-4,
    },
    "lora": {
        "r": 64,
        "lora_alpha": 128,
    },
    "hardware": {
        "gpu_memory_fraction": 0.90,
    }
}

pipeline = IntelligentFineTuningPipeline(config_override=custom_config)
```

## 🐛 Troubleshooting

### Out of Memory Errors
- Reduce `gpu_memory_fraction` in config
- Lower `batch_size` or let system auto-calculate
- Enable gradient checkpointing (default: enabled)

### Model Loading Issues
- Check model name spelling
- Verify internet connection for downloads
- For local models, ensure path exists

### Training Slow?
- Enable mixed precision (default: auto-detected)
- Use Unsloth models for 2x speedup
- Increase dataloader workers (auto-optimized)

### Import Errors
```bash
pip install -r requirements.txt
# or individually:
pip install torch transformers datasets unsloth trl peft accelerate bitsandbytes psutil
```

## 📋 Requirements

- Python 3.8+
- CUDA 11.8+ (for GPU training)
- 16GB+ RAM recommended
- NVIDIA GPU with 8GB+ VRAM recommended

## 🎯 Use Cases

- **Product Information Extraction**
- **Code Generation and Documentation**
- **Question Answering Systems**
- **Content Summarization**
- **Custom Domain Adaptation**
- **Instruction Following Tasks**

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and enhancement requests.

---

**Happy Fine-tuning! 🚀**
