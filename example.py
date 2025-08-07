"""
Optimized Example Usage of Intelligent Fine-Tuning Pipeline
========================================================
This script demonstrates different usage patterns for the intelligent
fine-tuning system with clean, efficient examples.
"""

from main import IntelligentFineTuningPipeline

def example_basic_usage():
    """Basic usage with default settings - fully automated"""
    print("=" * 60)
    print("🚀 EXAMPLE 1: Basic Usage (Fully Automated)")
    print("=" * 60)
    
    # Create pipeline with intelligent defaults
    pipeline = IntelligentFineTuningPipeline()
    
    # Run complete pipeline - one command does everything
    pipeline.run_full_pipeline()
    
    print("✅ Basic example completed!")

def example_custom_config():
    """Usage with custom configuration overrides"""
    print("=" * 60) 
    print("⚙️ EXAMPLE 2: Custom Configuration")
    print("=" * 60)
    
    # Custom configuration for specific needs
    custom_config = {
        "training": {
            "num_epochs": 2,           # Faster training
            "learning_rate": 1e-4,     # Lower learning rate
        },
        "lora": {
            "r": 32,                   # Smaller LoRA rank
            "lora_alpha": 64,          # Proportional alpha
        },
        "data": {
            "max_samples": 50,         # Limit for quick testing
            "validation_split": 0.2,   # 20% validation
        },
        "hardware": {
            "gpu_memory_fraction": 0.85, # Use 85% GPU memory
        }
    }
    
    # Create pipeline with custom settings
    pipeline = IntelligentFineTuningPipeline(config_override=custom_config)
    
    # Run with custom configuration
    pipeline.run_full_pipeline()
    
    print("✅ Custom configuration example completed!")

def example_step_by_step():
    """Step-by-step usage for maximum control"""
    print("=" * 60)
    print("🔧 EXAMPLE 3: Step-by-Step Control")
    print("=" * 60)
    
    # Create pipeline
    pipeline = IntelligentFineTuningPipeline()
    
    # Execute each step individually with custom control
    steps = [
        ("Loading model and tokenizer", pipeline.load_model_and_tokenizer),
        ("Setting up LoRA adapters", pipeline.setup_lora),
        ("Loading and preparing dataset", pipeline.load_and_prepare_dataset),
        ("Setting up intelligent trainer", pipeline.setup_trainer),
        ("Training model", pipeline.train),
        ("Saving model", pipeline.save_model),
    ]
    
    # Run each step with progress tracking
    for i, (description, method) in enumerate(steps, 1):
        print(f"\n📋 Step {i}/6: {description}...")
        try:
            method()
            print(f"✅ Step {i} completed successfully!")
        except Exception as e:
            print(f"❌ Step {i} failed: {e}")
            raise
    
    # Test with multiple examples
    print(f"\n📋 Step 7/7: Testing model...")
    test_inputs = [
        "Extract product info: <div><h2>Sony PS5</h2><span>$499</span><span>gaming</span></div>",
        "Extract product info: <div><h2>Nintendo Switch</h2><span>$299</span><span>portable</span></div>",
        "Extract product info: <div><h2>Steam Deck</h2><span>$399</span><span>handheld</span></div>"
    ]
    pipeline.test_model(test_inputs)
    
    print("✅ Step-by-step example completed!")

def example_inference_only():
    """Example of loading a trained model for inference only"""
    print("=" * 60)
    print("🧪 EXAMPLE 4: Inference Only")
    print("=" * 60)
    
    # This example assumes you have a trained model
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import os
        
        model_path = "./outputs/finetuned-model"
        
        if os.path.exists(model_path):
            print(f"📦 Loading trained model from {model_path}...")
            
            # Load model and tokenizer
            model = AutoModelForCausalLM.from_pretrained(model_path)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            # Test inference
            test_input = "Extract product info: <div><h2>iPhone 15</h2><span>$999</span></div>"
            inputs = tokenizer(test_input, return_tensors="pt")
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f"🎯 Model response:\n{response}")
            
        else:
            print("⚠️ No trained model found. Run training examples first.")
            
    except ImportError as e:
        print(f"⚠️ Required libraries not installed: {e}")
        print("💡 Install with: pip install -r requirements.txt")
    except Exception as e:
        print(f"❌ Inference example failed: {e}")

# Command line interface
if __name__ == "__main__":
    import sys
    
    examples = {
        "basic": ("Basic automated training", example_basic_usage),
        "custom": ("Custom configuration", example_custom_config), 
        "step": ("Step-by-step control", example_step_by_step),
        "inference": ("Inference only", example_inference_only),
    }
    
    # Show available examples
    if len(sys.argv) < 2 or sys.argv[1] not in examples:
        print("🚀 Intelligent Fine-Tuning Examples")
        print("=" * 40)
        print("Available examples:")
        for key, (description, _) in examples.items():
            print(f"  {key:<10} - {description}")
        print(f"\nUsage: python example.py [{'|'.join(examples.keys())}]")
        sys.exit(1)
    
    # Run selected example
    example_type = sys.argv[1]
    description, example_func = examples[example_type]
    
    print(f"🎯 Running: {description}")
    
    try:
        example_func()
        print(f"\n🎉 {description} completed successfully!")
        
    except KeyboardInterrupt:
        print(f"\n⏹️ {description} interrupted by user")
        
    except Exception as e:
        print(f"\n❌ {description} failed: {e}")
        print("💡 Troubleshooting:")
        print("  • Check that all dependencies are installed: pip install -r requirements.txt")
        print("  • Verify that config.py and load.py are in the same directory")
        print("  • Ensure training data files exist (training.jsonl)")
        print("  • Check GPU memory if using CUDA")
        sys.exit(1)
