
from dataclasses import dataclass
from typing import Optional

@dataclass
class CompanyConfig:
    """
    Configuration for Company Training Pipeline.
    
    This configuration is designed for enterprise usage, balancing performance and resource constraints.
    Parameters are tuned for standard single-GPU setups (like T4 or A100) typical in cloud environments.
    """
    # Model Selection: Defaulting to Llama-3 8B. unsloth/llama-3-8b is pre-quantized 
    # to 4-bit for memory efficiency without significant accuracy loss.
    model_name: str = "unsloth/llama-3-8b"
    
    # Input Processing: 
    # Max Sequence Length handles long context windows. Reduce if OOM errors occur.
    max_seq_length: int = 2048
    # dtype: None = auto-detect. For strict enterprise reproducibility, set 'float16' or 'bfloat16'.
    dtype: Optional[str] = None
    load_in_4bit: bool = True  # Critical for fitting >7B models on consumer GPUs (<24GB VRAM)
    
    # LoRA (Low-Rank Adaptation) Configuration:
    # 'r' controls the rank of the adapter. Higher = more parameters to train, potentially better performance but slower.
    # 16 is a balanced starting point for instruction tuning.
    r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0 # 0.0 is standard. Set to 0.05-0.1 if overfitting is observed on small datasets.
    bias: str = "none"
    use_gradient_checkpointing: str = "unsloth" # Optimized checkpointing to save VRAM.
    random_state: int = 3407 # Fixed seed for reproducibility across runs.
    use_rslora: bool = False
    loftq_config: Optional[str] = None
    
    # Training Configuration:
    dataset_path: str = "data/company_data.jsonl"
    output_dir: str = "company_outputs"
    
    # Batch Size: Adjust based on GPU VRAM. 
    # Effective Batch Size = per_device_train_batch_size * gradient_accumulation_steps * num_gpus
    per_device_train_batch_size: int = 2 
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    
    # Training Steps:
    # warmpup_steps prevent learning rate shock at the start of training.
    warmup_steps: int = 5
    max_steps: int = 400
    learning_rate: float = 2e-4
    optim: str = "adamw_8bit" # 8-bit AdamW saves significant VRAM compared to standard AdamW.
    weight_decay: float = 0.01
    lr_scheduler_type: str = "linear"
    seed: int = 3407
    
    # Reporting & Logging:
    # Use 'wandb' for enterprise tracking if configured, otherwise 'tensorboard' is local.
    report_to: str = "tensorboard"
    logging_steps: int = 1
    
    # Export Options:
    save_merged: bool = True  # Automatically save merged model (vLLM/TGI ready)
    save_gguf: bool = False   # Convert to GGUF for Ollama/llama.cpp
    quantization_method: str = "q4_k_m" # q4_k_m is recommended balanced option. use q8_0 for higher precision.
