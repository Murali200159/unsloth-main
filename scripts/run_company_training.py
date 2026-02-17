
import os
import sys
import argparse

# Ensure we can import the company package if running from scripts directory
# and not installed yet, though pip install -e . is recommended.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from company.config import CompanyConfig
from company.training_pipeline import TrainingPipeline

def main():
    parser = argparse.ArgumentParser(description="Run Company Training Pipeline")
    parser.add_argument("--max_steps", type=int, default=60, help="Maximum number of training steps")
    parser.add_argument("--dataset_path", type=str, default="../data/company_data.jsonl", help="Path to company dataset")
    parser.add_argument("--output_dir", type=str, default="../company_outputs", help="Output directory")
    parser.add_argument("--model_name", type=str, default="unsloth/llama-3-8b", help="Model name")
    
    parser.add_argument("--save_merged", action="store_true", help="Save merged model (vLLM/TGI ready)")
    parser.add_argument("--no_merge", dest="save_merged", action="store_false", help="Do not save merged model")
    parser.add_argument("--save_gguf", action="store_true", help="Convert to GGUF (Ollama ready)")
    parser.add_argument("--quantization", type=str, default="q4_k_m", help="GGUF quantization method")
    parser.set_defaults(save_merged=True) # Default to True
    
    args = parser.parse_args()
    
    # Resolve paths relative to where script is run if they are relative
    # If running from root, ../data might be wrong if we are in root.
    # But this script is in scripts/.
    # Let's just pass them as is, assuming user follows instructions or provides absolute paths.
    # However, providing sensible defaults for running from root is good.
    
    # If running via `python scripts/run_company_training.py` from root:
    # default dataset_path="../data/..." would look for data outside root. 
    # Let's adjust default to be relative to the project root if possible or just expect arguments.
    
    # Actually, if installed via pip install -e ., one can run this from anywhere.
    # Let's keep defaults simple and assume user provides paths or runs from root.
    # If running from root: data is in data/company_data.jsonl.
    
    dataset_path = args.dataset_path
    if dataset_path.startswith("../") and os.path.exists("data/company_data.jsonl"):
         # Fix default if running from root
         dataset_path = "data/company_data.jsonl"
         
    output_dir = args.output_dir
    if output_dir.startswith("../") and not output_dir.startswith("/"):
         # Fix default if running from root
         output_dir = "company_outputs"

    print(f"Running training with dataset: {dataset_path}")
    print(f"Output directory: {output_dir}")

    config = CompanyConfig(
        max_steps=args.max_steps,
        dataset_path=dataset_path,
        output_dir=output_dir,
        model_name=args.model_name,
        save_merged=args.save_merged,
        save_gguf=args.save_gguf,
        quantization_method=args.quantization
    )
    
    pipeline = TrainingPipeline(config)
    pipeline.setup()
    pipeline.load_data()
    pipeline.train()
    pipeline.save()

if __name__ == "__main__":
    main()
