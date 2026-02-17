
# Company Training Pipeline

This directory contains the custom company training pipeline organized into the `company` package.

## Usage

To train the model with company data, run:

```bash
python company_pipeline.py --dataset_path data/company_data.jsonl --max_steps 400
```

## Structure

The custom logic is located in the `company/` directory:

- `company/config.py`: Configuration class with default parameters.
- `company/data_loader.py`: Handles loading and formatting the company dataset.
- `company/training_pipeline.py`: Orchestrates the training process using Unsloth.
- `company/exporter.py`: Handles saving the model (merged, LoRA only, or GGUF).

## Configuration

You can configure the pipeline using the following command line arguments:

- `--model_name`: Name of the model to load (default: "unsloth/llama-3-8b")
- `--dataset_path`: Path to the dataset file (default: "data/company_data.jsonl")
- `--output_dir`: Directory to save the model (default: "company_outputs")
- `--max_steps`: Maximum training steps (default: 400)
- `--save_merged`: Save merged model (default: True). Use `--no_merge` to disable.
- `--save_gguf`: Convert to GGUF format for Ollama (default: False).
- `--quantization`: GGUF quantization method (default: "q4_k_m").

## Data Format

The dataset should be a JSONL file where each line is a JSON object with at least the following fields:

- `instruction`: The input instruction/request.
- `output`: The desired company-compliant response.

Example:
```json
{"instruction": "What is the policy on X?", "output": "The policy on X is Y."}
```
