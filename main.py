"""Evaluation pipeline driven by a JSON config file.

Usage
-----
    python main.py                       # uses ./config.json
    python main.py --config config.json  # custom path

Config schema
-------------
{
  "prompts_file": "Prompts.json",       // optional, default "Prompts.json"
  "continue_on_error": false,           // optional, default false
  "defaults": {                         // optional, applied to every job
    "reason": true,
    "batch_size": 8,
    "max_new_tokens": 2048
  },
  "models": {                           // optional, merges with code defaults
    "MyModel": {"type": "local", "name": "...", "loader": "multimodal"}
  },
  "jobs": [
    {
      "method":       "Claude-sonnet",  // required
      "input_file":   "in.tsv",         // required
      "output_file":  "out.tsv",        // required
      "instruct_key": "A+B+C",          // required; '+'-joined Prompts.json keys
      "batch_size":   1,                // optional, overrides defaults
      "max_new_tokens": 4096,           // optional, overrides defaults
      "reason":       true,             // optional, overrides defaults
      "json_file":    "Output/Json/x.json"  // optional, default per-method
    }
  ]
}
"""
import argparse
import json
import os
from functools import lru_cache
from typing import Dict, Optional

import pandas as pd
from tqdm import tqdm

from Analysis import get_performance
from Models import get_backend, parse_structured_response


# ---------------------------------------------------------------------------
# Built-in model registry (config.models can override / extend it)
# ---------------------------------------------------------------------------
DEFAULT_MODEL_REGISTRY: Dict[str, dict] = {
    # ---- API models ----
    "Claude-sonnet": {"type": "Claude",   "name": "claude-sonnet-5-5"},
    "Deepseek-pro": {"type": "Deepseek", "name": "deepseek-v4-pro"},
    "Qwen-3.6":      {"type": "Qwen",     "name": "qwen3.6-plus"},
    "Qwen-4-35b":   {"type": "Qwen",      "name": "qwen4-35b-a3b"},
    "GPT-6.1-sol":   {"type": "GPT",      "name": "gpt-6.1-sol"},

    # ---- Local models ----
    "Qwen-3.8-27b":   {"type": "local", "name": "Qwen/Qwen3.8-27B", "loader": "multimodal"},
    "Qwen-3.6-35b":  {"type": "local", "name": "Qwen/Qwen3.6-35B-A3B", "loader": "multimodal"},
    "Qwen3-32b":     {"type": "local", "name": "Qwen/Qwen3-32B", "loader": "causal"},
}


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _load_prompts(path: str) -> dict:
    """Read Prompts.json once per (path) per process."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_system_prompt(instruct_key: str, prompts_file: str) -> str:
    """Compose the system prompt from 'A+B+C' segments."""
    prompts = _load_prompts(prompts_file)
    parts = [prompts[k] for k in instruct_key.split("+")]
    return f'{prompts["Basic_instruction"]}\n' + " ".join(parts)


def build_user_prompt(citation_context: str, evidence: str) -> str:
    return (
        f"The citation context is: {citation_context},\n"
        f"The evidence is: {evidence}."
    )


def build_messages(row, instruct_key: str, prompts_file: str) -> list:
    return [
        {"role": "system",
         "content": build_system_prompt(instruct_key, prompts_file)},
        {"role": "user",
         # Here alter between row["Evidence"] and row["Retrieved_top5"] if you want to test with retrieved evidence instead of gold evidence
         "content": build_user_prompt(row["Citation_context"], row["Retrieved_top5"])}, 
    ]


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------
def run_evaluation(
    method: str,
    df: pd.DataFrame,
    instruct_key: str,
    json_file: str,
    model_registry: Dict[str, dict],
    *,
    prompts_file: str = "Prompts.json",
    reason: bool = True,
    batch_size: int = 8,
    max_new_tokens: int = 2048,
) -> pd.DataFrame:
    """Run one model over every row of `df` and attach prediction / reasoning."""
    entry = model_registry[method]
    backend = get_backend(
        entry["type"], entry["name"],
        loader=entry.get("loader"),
        chat_template_kwargs=entry.get("chat_template_kwargs"),
    )

    # 1. Build every message-list up front.
    messages_list = [
        build_messages(df.loc[i], instruct_key, prompts_file) for i in df.index
    ]

    # 2. Generate. Local backends batch internally; API backends go one by one.
    responses = list(tqdm(
        backend.generate(messages_list, batch_size=batch_size,
                         max_new_tokens=max_new_tokens),
        total=len(messages_list),
        desc=f"{method} ({entry['name']})",
    ))

    # 3. Parse. `None` means "no structured output" — the raw content itself
    #    is the prediction, and reasoning is left unset.
    predictions, reasonings, raws = [], [], []
    for content in responses:
        parsed = parse_structured_response(content, reason)
        if parsed is None:
            pred, reasoning = content, None
        else:
            pred, reasoning = parsed
        predictions.append(pred)
        reasonings.append(reasoning)
        raws.append(content)

    # 4. Attach.
    df[f"{method}_prediction"] = predictions
    if reason:
        df[f"{method}_reasoning"] = reasonings  # NaN marks parse failures

    # 5. Dump raw responses once.
    os.makedirs(os.path.dirname(json_file) or ".", exist_ok=True)
    with open(json_file, "a", encoding="utf-8") as f:
        for raw in raws:
            f.write(f"\n{raw},\n")

    return df


# ---------------------------------------------------------------------------
# Per-model analysis
# ---------------------------------------------------------------------------
def analyze_result(method: str, df: pd.DataFrame, instruct_key: str):
    simple = "Simplest_output" in instruct_key
    f1, detailed_f1 = get_performance(df, method, simple)
    print(
        f"{instruct_key}\t{method}:\n"
        f"F1 score: {f1}\n"
        f"F1 score for each category:\n{detailed_f1}\n"
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_all(
    method: str,
    input_file: str,
    output_file: str,
    instruct_key: str,
    model_registry: Dict[str, dict],
    *,
    prompts_file: str = "Prompts.json",
    reason: bool = True,
    batch_size: int = 8,
    max_new_tokens: int = 2048,
    json_file: Optional[str] = None,
):
    """
    Run `method` (or every registered model if method == "all") on `input_file`.

    Per-model errors are logged and the loop continues — one API hiccup
    no longer kills the whole job.
    """
    input_df = pd.read_csv(input_file, sep="\t", encoding="utf-8")
    input_df = input_df[input_df["Retrieved_top5"] != "[]"]  # skip rows with no evidence
    print(len(input_df.index))
    methods = list(model_registry) if method == "all" else [method]

    last_df = input_df
    for m in methods:
        # A single explicit `json_file` only applies when running one model;
        # in "all" mode each model gets its own output file.
        jf = (json_file if (json_file and method != "all")
              else f"Output/Json/{m}.json")
        try:
            last_df = run_evaluation(
                m, last_df, instruct_key, jf, model_registry,
                prompts_file=prompts_file,
                reason=reason,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
            )
            analyze_result(m, last_df, instruct_key)
        except Exception as e:
            print(f"[error] {m}: {type(e).__name__}: {e}")
            last_df.to_csv(output_file, sep="\t", encoding="utf-8", index=False)
            return last_df  # return whatever we have so far

    last_df.to_csv(output_file, sep="\t", encoding="utf-8", index=False)
    return last_df


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------
DEFAULT_CONFIG_PATH = "config.json"


def load_config(path: str) -> dict:
    """Load and sanity-check the top-level config."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Config file must contain a JSON object.")
    return cfg


def resolve_registry(cfg: dict) -> Dict[str, dict]:
    """Merge code defaults with `cfg.models` (config wins on name collision)."""
    registry = dict(DEFAULT_MODEL_REGISTRY)
    registry.update(cfg.get("models", {}))
    return registry


def resolve_job(job: dict, defaults: dict, registry: Dict[str, dict]) -> dict:
    """
    Merge one job with global defaults and validate required fields.

    Precedence: job value > defaults value.
    """
    required = ["method", "input_file", "output_file", "instruct_key"]
    missing = [k for k in required if k not in job]
    if missing:
        raise ValueError(f"Job missing required field(s): {missing}")

    resolved = {**defaults, **job}

    if resolved["method"] != "all" and resolved["method"] not in registry:
        raise ValueError(
            f"Unknown method '{resolved['method']}'. "
            f"Available: {list(registry) + ['all']}"
        )
    if not os.path.isfile(resolved["input_file"]):
        raise FileNotFoundError(f"Input file not found: {resolved['input_file']}")

    return resolved


def run_jobs(cfg: dict):
    """Execute every job in `cfg.jobs` sequentially."""
    registry = resolve_registry(cfg)

    defaults = {
        "prompts_file": cfg.get("prompts_file", "Prompts.json"),
        "reason": True,
        "batch_size": 4,
        "max_new_tokens": 2048,
    }
    defaults.update(cfg.get("defaults", {}))

    jobs = cfg.get("jobs", [])
    if not jobs:
        print("[warn] No jobs defined in config; nothing to do.")
        return

    continue_on_error = bool(cfg.get("continue_on_error", True))

    for idx, job in enumerate(jobs, 1):
        print(f"\n===== Job {idx}/{len(jobs)} =====")
        try:
            r = resolve_job(job, defaults, registry)
            print(f"  method={r['method']}")
            print(f"  input ={r['input_file']}")
            print(f"  output={r['output_file']}")
            print(f"  prompt={r['instruct_key']}")

            run_all(
                method=r["method"],
                input_file=r["input_file"],
                output_file=r["output_file"],
                instruct_key=r["instruct_key"],
                model_registry=registry,
                prompts_file=r["prompts_file"],
                reason=r["reason"],
                batch_size=r["batch_size"],
                max_new_tokens=r["max_new_tokens"],
                json_file=r.get("json_file"),
            )
        except Exception as e:
            print(f"[error] Job {idx}: {type(e).__name__}: {e}")
            if not continue_on_error:
                raise


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Run citation-evaluation jobs from a JSON config."
    )
    parser.add_argument(
        "--config", default=DEFAULT_CONFIG_PATH,
        help=f"Path to config JSON (default: {DEFAULT_CONFIG_PATH})",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_jobs(cfg)


if __name__ == "__main__":
    main()