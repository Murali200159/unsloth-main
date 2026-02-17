
import os
import logging
from unsloth import FastLanguageModel

logger = logging.getLogger(__name__)

class ModelExporter:
    """
    Handles model export in various formats (LoRA Adapters, Merged Model, GGUF).
    """
    def __init__(self, model, tokenizer, output_dir: str):
        self.model = model
        self.tokenizer = tokenizer
        self.output_dir = output_dir

    def save_pretrained_merged(self, save_method: str = "merged_16bit"):
        """
        Save the model with LoRA adapters merged into the base weights.
        
        Args:
            save_method: 'merged_16bit', 'merged_4bit', or 'lora'.
                         'merged_16bit' is standard for inference servers (vLLM, TGI).
        """
        save_path = os.path.join(self.output_dir, "model")
        logger.info(f"Saving merged model to {save_path} using {save_method}...")
        
        self.model.save_pretrained_merged(save_path, self.tokenizer, save_method=save_method)
        logger.info(f"Model saved successfully to {save_path}")

    def save_lora_adapters(self):
        """
        Save only the LoRA adapters and tokenizer.
        This is the most storage-efficient way to save a fine-tuned model (<100MB).
        Load later using FastLanguageModel.from_pretrained(model_name, adapter_name=save_path).
        """
        # Saving to a subdirectory to keep outputs organized
        save_path = os.path.join(self.output_dir, "lora_adapters")
        if not os.path.exists(save_path):
            os.makedirs(save_path)
            
        logger.info(f"Saving LoRA adapters to {save_path}...")
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        logger.info(f"LoRA adapters saved successfully to {save_path}")

    def save_gguf(self, quantization_method: str = "q4_k_m"):
        """
        Save the model in GGUF format for use with llama.cpp or Ollama.
        
        Args:
            quantization_method: 'q4_k_m' (balanced), 'q8_0' (high quality), 'f16' (full precision).
        """
        save_path = os.path.join(self.output_dir, "gguf_model")
        logger.info(f"Saving GGUF model to {save_path} with quantization {quantization_method}...")
        # Note: This requires llama.cpp to be installed/compiled in the environment if not using pre-built wheels
        self.model.save_pretrained_gguf(save_path, self.tokenizer, quantization_method=quantization_method)
        logger.info(f"GGUF model saved successfully to {save_path}")
