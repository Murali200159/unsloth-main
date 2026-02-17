
import logging
from trl import SFTTrainer, SFTConfig
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.models.loader_utils import prepare_device_map
from .config import CompanyConfig
from .data_loader import CompanyDataLoader
from .exporter import ModelExporter

logger = logging.getLogger(__name__)

class TrainingPipeline:
    """
    Orchestrates the entire training lifecycle: Setup -> Load Data -> Train -> Save.
    Designed to be modular and easy to extend for different company use cases.
    """
    def __init__(self, config: CompanyConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.dataset = None

    def setup(self):
        """
        Initialize model and tokenizer using Unsloth FastLanguageModel.
        
        Enterprise Note: 
        - Loads 4-bit quantized model for memory efficiency.
        - Initializes LoRA adapters for parameter-efficient fine-tuning.
        """
        logger.info(f"Loading model: {self.config.model_name}")
        
        # Auto-detect device map (GPU/CPU)
        device_map, distributed = prepare_device_map()
        
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name = self.config.model_name,
            max_seq_length = self.config.max_seq_length,
            dtype = self.config.dtype,
            load_in_4bit = self.config.load_in_4bit,
            device_map = device_map,
        )

        # Add LoRA adapters - this freezes the main model weights and adds small trainable adapters
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r = self.config.r,
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_alpha = self.config.lora_alpha,
            lora_dropout = self.config.lora_dropout,
            bias = self.config.bias,
            use_gradient_checkpointing = self.config.use_gradient_checkpointing,
            random_state = self.config.random_state,
            use_rslora = self.config.use_rslora,
            loftq_config = self.config.loftq_config,
        )
        logger.info("Model and LoRA adapters initialized.")

    def load_data(self):
        """
        Load dataset using CompanyDataLoader.
        Ensures data is formatted correctly for the instruction tuning task.
        """
        loader = CompanyDataLoader(self.config, self.tokenizer)
        self.dataset = loader.load_data()

    def train(self):
        """
        Run the training loop using Hugging Face TRL (Transformer Reinforcement Learning) library.
        """
        logger.info("Starting training...")
        
        # SFTConfig: Configuration for Supervised Fine-Tuning
        training_args = SFTConfig(
            per_device_train_batch_size = self.config.per_device_train_batch_size,
            per_device_eval_batch_size = self.config.per_device_eval_batch_size,
            gradient_accumulation_steps = self.config.gradient_accumulation_steps,
            warmup_steps = self.config.warmup_steps,
            max_steps = self.config.max_steps,
            learning_rate = self.config.learning_rate,
            fp16 = not is_bfloat16_supported(),
            bf16 = is_bfloat16_supported(),
            logging_steps = self.config.logging_steps,
            optim = self.config.optim,
            weight_decay = self.config.weight_decay,
            lr_scheduler_type = self.config.lr_scheduler_type,
            seed = self.config.seed,
            output_dir = self.config.output_dir,
            report_to = self.config.report_to,
            max_length = self.config.max_seq_length,
            dataset_num_proc = 2,
            packing = False, # Set to True if you want to pack multiple short sequences into one for efficiency
        )

        trainer = SFTTrainer(
            model = self.model,
            processing_class = self.tokenizer,
            train_dataset = self.dataset,
            args = training_args,
        )

        trainer.train()
        logger.info("Training completed.")

    def save(self):
        """
        Export the model using ModelExporter.
        Handles adapters, merged model, and GGUF conversion based on configuration.
        """
        exporter = ModelExporter(self.model, self.tokenizer, self.config.output_dir)
        
        # Always save LoRA adapters as the base artifact
        exporter.save_lora_adapters()
        
        # Save merged model (vLLM / TGI ready)
        if self.config.save_merged:
            logger.info("Merging and saving full model...")
            exporter.save_pretrained_merged(save_method="merged_16bit")
            
        # Convert to GGUF (Ollama ready)
        if self.config.save_gguf:
            logger.info(f"Converting to GGUF using {self.config.quantization_method}...")
            exporter.save_gguf(quantization_method=self.config.quantization_method)
