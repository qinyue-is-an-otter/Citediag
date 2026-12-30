"""Model backends with a unified `generate(messages_list)` interface.
"""
# import json
import json5
import os
from typing import Iterator, List, Dict

import anthropic
import torch
from openai import OpenAI
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

int8_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_skip_modules=["visual_encoder"],
)

import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# API clients
# ---------------------------------------------------------------------------
_CLIENTS: Dict[str, object] = {}


def get_client(provider: str):
    """
    Return a cached API client for the given provider.

    Lazy + cached so that importing `Models` doesn't fail when an API key is
    missing and so repeated calls share the same client object.
    """
    if provider in _CLIENTS:
        return _CLIENTS[provider]

    if provider == "Claude":
        client = anthropic.Anthropic(api_key=os.getenv("CLAUDE_API"))
    elif provider == "Deepseek":
        client = OpenAI(api_key=os.getenv("DEEPSEEK_API"),
                        base_url="https://api.deepseek.com")
    elif provider == "Qwen":
        client = OpenAI(
            api_key=os.getenv("QWEN_API"),
            base_url="Use your dedicated url",)
    elif provider == "GPT":
        client = OpenAI(api_key=os.getenv("GPT_API"))
    else:
        raise ValueError(f"Unknown API provider: {provider}")

    _CLIENTS[provider] = client
    return client

# ---------------------------------------------------------------------------
# Loader registry (For local transformer models)
# ---------------------------------------------------------------------------
LOADER_REGISTRY = {
    "causal": AutoModelForCausalLM,
    "multimodal": AutoModelForMultimodalLM,
    }
AUTO_LOAD_ORDER = ["causal", "multimodal"]

# ---------------------------------------------------------------------------
# Backend interface
# ---------------------------------------------------------------------------
class ModelBackend:
    """
    Abstract interface: `generate(messages_list, **kw) -> Iterator[str]`.

    * One message-list per input item, in the same order as the dataset.
    * Yields exactly len(messages_list) strings, in that order.
    """

    def generate(self, messages_list: List[list], **kwargs) -> Iterator[str]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Local HF backend (batch-capable)
# ---------------------------------------------------------------------------
class LocalBackend(ModelBackend):
    """
    Local HuggingFace backend (text-only + multimodal).

    * Text-only  : AutoTokenizer + AutoModelForCausalLM / ...TextToText
    * Multimodal : AutoProcessor  + AutoModelForMultimodalLM

    `loader` must be None (try AUTO_LOAD_ORDER in sequence) or one of the
    names in AUTO_LOAD_ORDER; anything else raises ValueError immediately.
    """

    def __init__(self, model_name, loader=None,
                 chat_template_kwargs=None, **model_kwargs):
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.processor = None
        self.tokenizer = None
        self.model, self.loader_name = self._load_model(
            model_name, loader, **model_kwargs
        )
        self.model.eval()
        if self.tokenizer is not None and self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = next(self.model.parameters()).device
        self.quantization_config = int8_config

    # ------------------------------------------------------------------
    def _load_model(self, model_name, loader, **model_kwargs):
        """Return (model, loader_name); also sets self.processor/tokenizer."""
        if loader is not None and loader not in AUTO_LOAD_ORDER:
            raise ValueError(
                f"Unknown loader '{loader}'. Must be None or one of "
                f"{AUTO_LOAD_ORDER}."
            )
        candidates = [loader] if loader else AUTO_LOAD_ORDER

        errors = []
        for name in candidates:
            try:
                if name == "multimodal":
                    self.processor = AutoProcessor.from_pretrained(model_name)
                    self.tokenizer = getattr(self.processor, "tokenizer", None)
                    model = AutoModelForMultimodalLM.from_pretrained(
                        model_name, 
                        device_map="auto", 
                        quantization_config=int8_config, 
                        torch_dtype=torch.float16,
                        **model_kwargs
                    )
                else:
                    self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                    model = LOADER_REGISTRY[name].from_pretrained(
                        model_name, 
                        device_map="auto", 
                        quantization_config=int8_config, 
                        torch_dtype=torch.float16,
                        **model_kwargs
                    )
                print(f"[LocalBackend] {model_name} loaded with '{name}'")
                return model, name
            except Exception as e:
                # Reset partial state so the next attempt starts clean.
                self.processor = self.tokenizer = None
                errors.append(f"{name}: {type(e).__name__}")

        raise RuntimeError(
            f"Could not load {model_name}. Tried: {errors}. "
            f"Please specify `loader` explicitly."
        )

    def _format_and_tokenize(self, messages_list: list):
        """Render + tokenize a batch of conversations in one call."""
        backend = self.processor or self.tokenizer
        return backend.apply_chat_template(
            messages_list,
            add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt",
            padding=True, truncation=True,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": True,  # on by default
                },
            },
            reasoning_effort="low",
            **self.chat_template_kwargs,
        )
    @staticmethod
    def _strip_thinking(text: str) -> str:
        """
        Drop any ' thinking...' prefix and return only the final answer.

        Qwen has used both '' and '</think>' as the closing marker
        across versions, so we check both. If neither is present, the text is
        returned unchanged (nothing to strip).
        """

        if "</think>" in text:
            return text.split("</think>", 1)[1].strip()
        return text.strip()
    @torch.no_grad()
    def generate(self, messages_list: List[list], batch_size: int = 8,
                 max_new_tokens: int = 2048) -> Iterator[str]:
        
        """Batched generation; decode only the newly generated tokens."""
        backend = self.processor or self.tokenizer
        backend.padding_side = "left"  # required for batched decoder-only gen

        for start in range(0, len(messages_list), batch_size):
            batch = messages_list[start:start + batch_size]
            inputs = self._format_and_tokenize(batch).to(self.device)
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            )
            input_len = inputs["input_ids"].shape[1]
            for out in outputs:
                text = backend.decode(out[input_len:], skip_special_tokens=True)
                yield self._strip_thinking(text)

# ---------------------------------------------------------------------------
# Claude backend
# ---------------------------------------------------------------------------
class ClaudeBackend(ModelBackend):
    """Anthropic Claude. Currently runs one request at a time (no batch)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.client = get_client("Claude")

    def generate(self, messages_list: List[list], batch_size: int = 1,
                 max_new_tokens: int = 4096, **_) -> Iterator[str]:
        for msgs in messages_list:
            # Anthropic's API separates `system` from `messages`. Split the
            # incoming chat history accordingly (keep last user message).
            system_msg = ""
            user_parts = []
            for m in msgs:
                if m["role"] == "system":
                    system_msg = m["content"]
                elif m["role"] == "user":
                    user_parts.append(m["content"])

            response = self.client.messages.create(
                model=self.model_name,
                system=system_msg,
                messages=[{"role": "user",
                           "content": "\n".join(user_parts)}],
                max_tokens=max_new_tokens,
            )
            yield response.content[0].text


# ---------------------------------------------------------------------------
# OpenAI-compatible backend (Deepseek, Qwen, GPT)
# ---------------------------------------------------------------------------
class OpenAIBackend(ModelBackend):
    def __init__(self, provider: str, model_name: str):
        self.model_name = model_name
        self.client = get_client(provider)

    def generate(self, messages_list: List[list], batch_size: int = 1,
                 max_new_tokens: int = 2048, **_) -> Iterator[str]:
        for msgs in messages_list:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=msgs,
                # max_tokens=max_new_tokens,
                reasoning_effort="medium",
                # extra_body={
                #     "chat_template_kwargs": {
                #         "enable_thinking": True,  # on by default
                #     },
                # },
            )
            yield response.choices[0].message.content


# ---------------------------------------------------------------------------
# Factory (cached per (type, model_name))
# ---------------------------------------------------------------------------
_BACKENDS: Dict[tuple, ModelBackend] = {}


def get_backend(backend_type: str, model_name: str, **kwargs) -> ModelBackend:
    """
    Return a cached backend instance for `(backend_type, model_name)`.

    So long-running experiments do NOT reload the model between calls.
    """
    key = (backend_type, model_name)
    if key in _BACKENDS:
        return _BACKENDS[key]

    if backend_type == "local":
        backend = LocalBackend(model_name, **kwargs)
    elif backend_type == "Claude":
        backend = ClaudeBackend(model_name)
    elif backend_type in {"Deepseek", "Qwen", "GPT"}:
        backend = OpenAIBackend(backend_type, model_name)
    else:
        raise ValueError(f"Unknown backend_type: {backend_type}")

    _BACKENDS[key] = backend
    return backend


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------
def parse_structured_response(content: str, expect_reasoning: bool) -> tuple[str, str] | None:
    """
    Parse a model response into (prediction, reasoning).

    Returns
    -------
    None
        No structured output is available. This covers three cases:
          * `expect_reasoning=False`      -> parsing was not requested.
          * JSON parsing failed           -> cannot extract fields.
          * JSON parsed but no usable keys -> shape is not as expected.
        In all three cases the caller should fall back to `content`
        itself as the prediction (raw text preserved untouched).

    (prediction, reasoning) : tuple[str, str]
        Structured output was successfully extracted. The caller can
        use both fields directly.

    Behaviour
    ---------
    1. `expect_reasoning=False`  -> return None (raw content is the answer).
    2. JSON parse fails          -> return None.
    3. `Prediction`/`Reason` ok  -> return (pred, reason).
    4. Fall back to first 2 keys -> return (v0, v1).
    5. Fewer than 2 keys         -> return None.
    """
    # 1. No reasoning requested: nothing to parse.
    if not expect_reasoning:
        return None

    # 2. Parse the JSON. If it's not valid JSON, keep the raw text.
    try:
        obj = json5.loads(content)
    except Exception:
        return None

    # 3. Canonical keys.
    if "Prediction" in obj and "Reason" in obj:
        return str(obj["Prediction"]), str(obj["Reason"])

    # 4. Fall back to the first two keys (for models that rename them).
    try:
        keys = list(obj.keys())
        if len(keys) >= 2:
            return str(obj[keys[0]]), str(obj[keys[1]])
    except Exception:
        pass

    # 5. Parsed but no usable fields.
    return None