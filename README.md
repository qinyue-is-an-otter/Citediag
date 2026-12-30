# Citediagnos

Evaluation code and released artifacts for **CiteDx**, a taxonomy-guided benchmark for fine-grained scientific citation verification.

The pipeline reads citation contexts and evidence from TSV files, prompts one or more LLMs, and saves each model's predicted category and reasoning.

## Repository layout

```text
Citediagnos/
├── main.py             # Config-driven evaluation pipeline
├── Models.py           # API and local-model backends, response parsing
├── Analysis.py         # Result Analysis (simple mode)
├── Retrieval.py        # Retrieve top-5 paragraphs
├── config.json         # Models and evaluation jobs
├── Prompts.json        # Prompt components
├── Datasets/
│   ├── Jasper_retrieved.tsv
│   └── Rag_ready.tsv
└── Outputs/
    ├── Golden_no_thinking.tsv
    ├── Golden_thinking.tsv
    ├── Retrieved_results.tsv
    └── Fig/
        ├── fig_rag_vs_golden.png
        └── Rag/
            ├── Deepseek-pro.png
            ├── GPT-6.1-sol.png
            └── Qwen-4-35b.png
```

The TSV files are experiment inputs and saved predictions, the PNG files are result figures. Data files are distributed as-is.

## Requirements

- Python 3.10 or newer
- Packages: `pandas`, `tqdm`, `json5`, `torch`, `transformers`, `accelerate`, `anthropic`, `openai`, `bitsandbytes`
- API keys required for hosted models: `CLAUDE_API`, `DEEPSEEK_API`, `QWEN_API`, `GPT_API`
- A CUDA-capable environment for local Hugging Face models

The Qwen provider needs an OpenAI-compatible endpoint. Replace the placeholder base URL in `Models.py` with your endpoint.

## Quick start

From this directory:

```bash
pip install pandas tqdm json5 torch transformers accelerate anthropic openai bitsandbytes

export CLAUDE_API="..."
export DEEPSEEK_API="..."
export QWEN_API="..."
export GPT_API="..."

python main.py --config config.json
```


### Before the first run

**Check paths in `config.json`.** The checked-in job uses `Dataset/` and `Output/`, make sure you have these two folders, or modify them in `config.json`. **Check the `instruct_key`.** `build_system_prompt` always prepends `Basic_instruction`; including `Basic_instruction` again in `instruct_key` duplicates that text. Remove it from the key if that is not intended.

## Configuration

`config.json` defines:

- `models`: optional additions or overrides for the built-in model registry;
- `defaults`: shared values such as `reason`, `batch_size`, and `max_new_tokens`;
- `jobs`: one entry per input/output run, with:
  - `method`: a key in the model registry, or `all`;
  - `input_file` / `output_file`: TSV paths;
  - `instruct_key`: `+`-joined prompt component names from `Prompts.json`;
  - optional overrides for decoding/parsing options.

The checked-in configuration is an example for a single Qwen-4-35B job.

## What the pipeline does

1. Loads and validates the config and merges custom model definitions with the built-in registry.
2. Reads the input TSV and skips rows whose `Retrieved_top5` field is empty (`[]`).
3. Builds messages from the citation context and `Retrieved_top5` (the code contains a comment marking where to switch to the `Evidence` column).
4. Calls the selected API or local backend.
5. When structured output is requested, parses JSON fields `Prediction` and `Reason`; invalid JSON falls back to storing the raw response as the prediction.
6. Writes the TSV with `<method>_prediction` and, when enabled, `<method>_reasoning` columns, appends raw responses to a JSON log, and prints scores.

For the **golden-evidence setting**, update `build_messages` to use `Evidence` and adjust the empty-evidence filter accordingly. The retrieval setting uses `Retrieved_top5` and the `Rag_ready` / `Jasper_retrieved` inputs.

## Outputs

- `Outputs/Golden_no_thinking.tsv` and `Outputs/Golden_thinking.tsv`: saved golden-evidence predictions.
- `Outputs/Retrieved_results.tsv`: saved retrieval-augmented predictions.
- `Outputs/Fig/`: figures for the retrieval-augmented results.

Raw response logs are written by default to `Output/Json/<method>.json`; `config.json` can override this path per job.
