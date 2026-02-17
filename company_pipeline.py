
import logging
from company.config import CompanyConfig
from company.training_pipeline import TrainingPipeline

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Company Training Pipeline")
    parser.add_argument("--max_steps", type=int, default=400, help="Maximum number of training steps")
    parser.add_argument("--dataset_path", type=str, default="data/company_data.jsonl", help="Path to company dataset")
    parser.add_argument("--output_dir", type=str, default="company_outputs", help="Output directory")
    parser.add_argument("--model_name", type=str, default="unsloth/llama-3-8b", help="Model name")
    parser.add_argument("--save_merged", action="store_true", help="Save merged model (vLLM/TGI ready)")
    parser.add_argument("--no_merge", dest="save_merged", action="store_false", help="Do not save merged model")
    parser.add_argument("--save_gguf", action="store_true", help="Convert to GGUF (Ollama ready)")
    parser.add_argument("--quantization", type=str, default="q4_k_m", help="GGUF quantization method (e.g., q4_k_m, q8_0, f16)")
    parser.set_defaults(save_merged=True) # Default to saving merged per user request "automatic"
    
    args = parser.parse_args()
    
    config = CompanyConfig(
        max_steps=args.max_steps,
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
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
