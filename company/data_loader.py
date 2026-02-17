
import os
import logging
from datasets import load_dataset
from .config import CompanyConfig

logger = logging.getLogger(__name__)

class CompanyDataLoader:
    def __init__(self, config: CompanyConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer

    def load_data(self):
        """
        Load company specific dataset. 
        Implements specific formatting for company data.
        """
        logger.info(f"Loading dataset from {self.config.dataset_path}")
        
        # Check if file exists, if not use a demo dataset
        if not os.path.exists(self.config.dataset_path):
            logger.warning(f"Dataset not found at {self.config.dataset_path}, using demo dataset 'yahma/alpaca-cleaned'")
            dataset = load_dataset("yahma/alpaca-cleaned", split="train")
        else:
            extension = self.config.dataset_path.split(".")[-1]
            if extension in ["json", "jsonl"]:
                dataset = load_dataset("json", data_files=self.config.dataset_path, split="train")
            else:
                dataset = load_dataset(self.config.dataset_path, split="train")

        # Define company prompt template
        company_prompt = """Below is an internal company request. Write a response that adheres to company policy.

### Request:
{}

### Response:
{}"""
        
        EOS_TOKEN = self.tokenizer.eos_token

        def formatting_prompts_func(examples):
            # Adapt this based on actual company data columns
            # Assuming 'instruction' and 'output' columns exist for now
            instructions = examples.get("instruction", examples.get("input", []))
            outputs = examples.get("output", [])
            texts = []
            for instruction, output in zip(instructions, outputs):
                text = company_prompt.format(instruction, output) + EOS_TOKEN
                texts.append(text)
            return {"text": texts}

        dataset = dataset.map(formatting_prompts_func, batched = True)
        logger.info("Dataset loaded and formatted.")
        return dataset
