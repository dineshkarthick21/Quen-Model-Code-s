"""
Production-ready Qwen inference script using AirLLM with 4-bit quantization.

Prerequisites:
    pip install airllm bitsandbytes torch transformers accelerate
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import torch

try:
    from airllm import AutoModel
except ImportError as exc:
    raise SystemExit(
        "Error: 'airllm' is not installed. Install it with:\n"
        "  pip install airllm bitsandbytes"
    ) from exc


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH = Path(__file__).resolve().parent / "models" / "Qwen3-0.6B"
MAX_INPUT_LENGTH = 2048
MAX_NEW_TOKENS = 200

SYSTEM_PROMPT = "You are Qwen, a helpful, concise, and accurate AI assistant."
USER_QUESTION = "Explain how layer-by-layer inference helps run large LLMs on limited VRAM."

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Environment & Path Validation
# ---------------------------------------------------------------------------
def validate_environment(model_path: Path) -> None:
    """Verify CUDA availability and that the local model directory is valid."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. AirLLM 4-bit quantization (`compression='4bit'`) "
            "and CUDA inference require an NVIDIA GPU with a CUDA-enabled PyTorch build."
        )

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    logger.info("CUDA device detected: %s (%.1f GB VRAM)", gpu_name, vram_gb)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Local model path does not exist: {model_path}\n"
            "Update MODEL_PATH to point to your downloaded Qwen model directory."
        )

    if not model_path.is_dir():
        raise NotADirectoryError(
            f"Expected a directory for MODEL_PATH, got a file: {model_path}"
        )

    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(
            f"Missing 'config.json' in {model_path}. "
            "Ensure the directory contains a complete Hugging Face Qwen checkpoint."
        )


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------
def load_airllm_model(model_path: Path) -> Any:
    """
    Load the local Qwen model with AirLLM and 4-bit weight compression.

    What happens on the FIRST run (Layer Splitting & Compression):
    --------------------------------------------------------------
    1. AirLLM inspects the original model checkpoints (e.g., safetensors/bin shards)
       and splits the weights into individual layer files (embeddings, each
       transformer block, norm, and lm_head).
    2. Because `compression='4bit'` is enabled, each layer's weights are compressed
       to 4-bit precision (via bitsandbytes) as they are prepared and saved to disk
       (typically in a `splitted_model` cache subfolder alongside the checkpoint).
    3. This first-run preprocessing takes significantly longer than normal loading
       and requires extra free disk space for the split layer shards.
    4. On all SUBSEQUENT runs, AirLLM detects the cached split layers and skips
       splitting. During inference, it streams only one compressed layer at a time
       from disk into GPU VRAM, keeping memory usage minimal.
    """
    logger.info("Loading model from '%s' with 4-bit compression...", model_path)
    logger.info(
        "Note: On the first run, AirLLM will split and compress the model into "
        "per-layer shards on disk. This is a one-time step and may take several minutes."
    )

    try:
        model = AutoModel.from_pretrained(
            str(model_path),
            compression="4bit",
        )
    except ImportError as exc:
        raise RuntimeError(
            "4-bit compression requires 'bitsandbytes'. "
            "Install it with: pip install bitsandbytes"
        ) from exc

    logger.info("Model initialized and ready for inference.")
    return model


# ---------------------------------------------------------------------------
# Chat Formatting & Inference
# ---------------------------------------------------------------------------
def generate_reply(
    model: Any,
    system_prompt: str,
    user_question: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    max_input_length: int = MAX_INPUT_LENGTH,
) -> str:
    """Format a Qwen chat prompt, run CUDA inference, and decode only new tokens."""
    tokenizer = model.tokenizer
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_question},
    ]

    # Apply Qwen's native chat template (e.g., <|im_start|> / <|im_end|> markers)
    # and append the assistant generation prompt.
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        [formatted_prompt],
        return_tensors="pt",
        return_attention_mask=False,
        truncation=True,
        max_length=max_input_length,
    )
    input_ids = inputs["input_ids"].to("cuda")
    input_length = input_ids.shape[1]

    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    logger.info(
        "Running inference on CUDA (prompt tokens: %d, max_new_tokens: %d)...",
        input_length,
        max_new_tokens,
    )

    with torch.inference_mode():
        generation_output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            return_dict_in_generate=True,
            pad_token_id=pad_token_id,
        )

    # Extract full sequence tensor whether return_dict_in_generate returns a
    # GenerateOutput object or a raw tensor, then slice off the prompt tokens.
    sequences = getattr(generation_output, "sequences", generation_output)
    new_token_ids = sequences[0, input_length:]

    return tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    try:
        validate_environment(MODEL_PATH)
        model = load_airllm_model(MODEL_PATH)
        reply = generate_reply(
            model=model,
            system_prompt=SYSTEM_PROMPT,
            user_question=USER_QUESTION,
            max_new_tokens=MAX_NEW_TOKENS,
        )
    except torch.cuda.OutOfMemoryError:
        logger.error(
            "CUDA out of memory during inference. Try reducing MAX_INPUT_LENGTH "
            "or MAX_NEW_TOKENS."
        )
        return 1
    except (FileNotFoundError, NotADirectoryError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        return 130
    except Exception:
        logger.exception("Unexpected error during AirLLM inference.")
        return 1

    print("\n--- Qwen Response ---")
    print(reply)
    print("---------------------\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
