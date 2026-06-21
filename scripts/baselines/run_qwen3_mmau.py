#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Qwen3-Omni Multi-GPU Inference Script for Audio MCQ Tasks

Usage Examples:
  # Automatic multi-GPU distribution (recommended for large models)
  python run_inference.py --device auto --lang hi
  
  # Specific GPUs (e.g., use GPU 0 and 1)
  python run_inference.py --device cuda:0,1 --lang hi
  
  # Single GPU
  python run_inference.py --device cuda:0 --lang hi
  
  # CPU only
  python run_inference.py --device cpu --lang hi

Note: Requires transformers with Qwen3 support. Install with:
  pip install git+https://github.com/huggingface/transformers.git
"""

import argparse
import json
import logging
import os
import re
import sys
import warnings
import difflib
import random
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple

import torch
import torchaudio
from tqdm import tqdm

# Import Qwen3 Omni specific classes
try:
    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
    QWEN3_AVAILABLE = True
except ImportError:
    # Fallback to Qwen2.5 if Qwen3 not available
    try:
        from transformers import Qwen2_5OmniForConditionalGeneration as Qwen3OmniMoeForConditionalGeneration
        from transformers import AutoProcessor as Qwen3OmniMoeProcessor
        QWEN3_AVAILABLE = False
        print("⚠️ Qwen3OmniMoe not available, using Qwen2.5Omni as fallback")
    except ImportError:
        from transformers import AutoProcessor, AutoModelForCausalLM
        QWEN3_AVAILABLE = False
        print("⚠️ Neither Qwen3 nor Qwen2.5 Omni available, using generic AutoModel")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO_ROOT = os.environ.get("MTP1_ROOT", str(REPO_ROOT))
DEFAULT_DATA_ROOT = os.environ.get("MTP1_DATA_ROOT", "")
DEFAULT_MMAU_ROOT = os.environ.get(
    "MMAU_ROOT",
    os.path.join(DEFAULT_DATA_ROOT, "MMAU") if DEFAULT_DATA_ROOT else "",
)
DEFAULT_MMAU_JSON = os.environ.get("MMAU_JSON", "")
DEFAULT_OUTPUT = os.path.join(DEFAULT_REPO_ROOT, "outputs", "qwen3_mmau_predictions.json")


# ----------------------------- Logging --------------------------------------
def setup_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity <= 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(
        level=level,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S',
    )


# ----------------------------- Path helpers ---------------------------------
def resolve_audio_path(root: str, rel: str) -> str:
    if rel.startswith("./test-audios/") or rel.startswith("./test-mini-audios/"):
        return os.path.join(root, rel[2:])  # strip leading "./"
    return os.path.join(root, rel) if not os.path.isabs(rel) else rel


# ----------------------------- MCQ helpers ----------------------------------
def build_prompt_with_labels(question: str, choices: List[str]) -> Tuple[str, Dict[str, str]]:
    """
    Returns the user text content (+ A./B./C... list) and {letter->choice} map.
    Handles dynamic instructions for any number of choices.
    """
    labeled_lines = []
    label_map = {}
    for i, c in enumerate(choices):
        label = chr(65 + i)  # A, B, C...
        labeled_lines.append(f"{label}. {c}")
        label_map[label] = c
    # Dynamic instruction for letter range
    if len(choices) == 2:
        letter_range = "A or B"
    elif len(choices) <= 5:
        last_label = chr(64 + len(choices))
        letter_range = f"A-{last_label}"
    else:
        last_label = chr(64 + len(choices))
        letter_range = f"A-{last_label}"
    text = (
        f"Question: {question}\n\n"
        "Choices:\n" + "\n".join(labeled_lines) + "\n\n"
        f"Answer ONLY with the single LETTER ({letter_range}). Do not add words."
    )
    return text, label_map


def extract_text_from_model_ids(token_ids, processor, input_length=None) -> str:
    try:
        # Handle different output formats from Qwen2.5-Omni
        if hasattr(token_ids, 'sequences'):
            # If it's a GenerateOutput object with sequences
            sequences = token_ids.sequences
        elif isinstance(token_ids, torch.Tensor):
            sequences = token_ids
        elif isinstance(token_ids, (list, tuple)) and len(token_ids) > 0:
            # If it's a list/tuple, take the first element
            sequences = token_ids[0] if isinstance(token_ids[0], torch.Tensor) else torch.tensor(token_ids[0])
        else:
            # If it's already a list or other format
            sequences = token_ids
        
        # Ensure sequences is a tensor
        if not isinstance(sequences, torch.Tensor):
            sequences = torch.tensor(sequences)
        
        # If we have input length, extract only the new generated tokens
        if input_length is not None and sequences.size(-1) > input_length:
            sequences = sequences[:, input_length:]
        
        # Decode the sequences
        decoded = processor.batch_decode(
            sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return decoded[0].strip() if decoded else ""
    
    except Exception as e:
        logging.error(f"Error decoding tokens: {e}")
        return ""


def normalize_prediction_text(text: str) -> str:
    t = text.replace("Assistant:", "").replace("Answer:", "").strip()
    if "The answer is" in t:
        t = t.split("The answer is")[-1].strip()
    return t.strip('.,!?"\' ')


def extract_answer_letter(raw: str, label_map: Dict[str, str]) -> str:
    """Extract a single capital letter corresponding to a choice. Falls back to heuristics."""
    if not raw:
        return ""
    raw_clean = raw.strip()
    allowed = set(label_map.keys())

    # First: strict single-letter matches
    matches = re.findall(r"\b([A-Z])\b", raw_clean)
    for m in matches:
        if m in allowed:
            return m

    # Next: any capital seen
    m2 = re.search(r"([A-Z])", raw_clean)
    if m2 and m2.group(1) in allowed:
        return m2.group(1)

    # Next: if model copied a choice string
    lowered = raw_clean.lower()
    for label, choice in label_map.items():
        if choice.lower() in lowered:
            return label

    # Last: fuzzy to nearest choice
    best = max(label_map.items(), key=lambda kv: difflib.SequenceMatcher(None, lowered, kv[1].lower()).ratio())[0]
    return best


def map_letter_to_choice(letter: str, label_map: Dict[str, str]) -> str:
    return label_map.get(letter, next(iter(label_map.values())) if label_map else "")


# ----------------------------- Lang helper ----------------------------------
def pick_field(sample: Dict, base: str, lang: str):
    """Return localized field when available, falling back to English."""
    if lang == "hi":
        hi_key = f"{base}_hi"
        if hi_key in sample and sample[hi_key] not in (None, ""):
            return sample[hi_key]
    return sample.get(base)


# ----------------------------- Audio helper ---------------------------------
def extract_audio_from_conversations(conversations):
    """Extract audio paths from conversation format (audio-only)."""
    audios = []
    for msg in conversations:
        if "content" not in msg:
            continue
        content = msg["content"]
        if not isinstance(content, list):
            continue
            
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "audio":
                if "path" in item:
                    audios.append(item["path"])
                elif "audio" in item:
                    audios.append(item["audio"])
    
    return audios if audios else None


# ----------------------------- Main -----------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Run Qwen2.5-Omni on MMAU-style JSON and save predictions.json")
    parser.add_argument("--model-id", default="Qwen/Qwen3-Omni-30B-A3B-Instruct", help="HF model id")
    parser.add_argument("--device", default="auto", help="Device allocation: 'auto' for automatic multi-GPU, 'cuda:0' for single GPU, 'cuda:0,1' for specific GPUs")
    parser.add_argument("--mmau-root", default=DEFAULT_MMAU_ROOT, help="Path to MMAU root with audio")
    parser.add_argument("--data-file", default=DEFAULT_MMAU_JSON, help="Path to MMAU-like JSON (mini/test/custom)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSON path")
    parser.add_argument("--print-first", type=int, default=3, help="Print first N examples for sanity")
    parser.add_argument("--verbosity", type=int, default=1, help="0=warn, 1=info, 2=debug")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens to generate")
    parser.add_argument("--lang", choices=["en", "hi"], default="en", help="Use *_hi fields if present when lang=hi")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for reproducibility")
    args = parser.parse_args()

    if not args.mmau_root:
        parser.error("Provide --mmau-root or set MMAU_ROOT / MTP1_DATA_ROOT.")
    if not args.data_file:
        parser.error("Provide --data-file or set MMAU_JSON.")

    setup_logging(args.verbosity)
    warnings.filterwarnings("ignore", message=r"The attention mask is not set")

    # Set seed for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logging.info(f"Set random seed to {args.seed}")

    # Load Qwen Omni model for audio processing and text generation
    logging.info(f"Loading processor/model: {args.model_id}")
    
    # Use the appropriate processor and model class
    processor = Qwen3OmniMoeProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    
    # Handle device mapping for multi-GPU support
    # Note: CUDA_VISIBLE_DEVICES was already set before imports if needed
    if args.device == "auto":
        # Automatic multi-GPU distribution
        device_map = "auto"
        logging.info("Using automatic device mapping across all available GPUs")
    elif "," in args.device:
        # Multi-GPU: CUDA_VISIBLE_DEVICES was set before imports, so use auto
        device_map = "auto"
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "not set")
        logging.info(f"Using multi-GPU with CUDA_VISIBLE_DEVICES={visible_devices}, device_map=auto")
    else:
        # Single GPU or CPU
        device_map = None
        logging.info(f"Using single device: {args.device}")
    
    # Load the model with appropriate device mapping
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype="auto",
        device_map=device_map,
        trust_remote_code=True,
    )
    
    # Only move to device if using single device mode (not auto or multi-GPU)
    if device_map is None and args.device not in ["auto", "cuda"]:
        model.to(args.device)
        logging.info(f"Model moved to {args.device}")
    
    model.eval()
    
    # Log model device allocation
    if hasattr(model, 'hf_device_map'):
        logging.info(f"Model device map: {model.hf_device_map}")

    # Load dataset JSON
    logging.info(f"Loading dataset file: {args.data_file}")
    with open(args.data_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    logging.info(f"Loaded {len(dataset)} samples")

    predictions = []
    processed = skipped = 0

    with torch.inference_mode():
        for sample in tqdm(dataset, total=len(dataset)):
            try:
                # Resolve audio
                audio_rel = sample.get("audio_id") or sample.get("audio_path") or ""
                audio_path = resolve_audio_path(args.mmau_root, audio_rel)
                if not os.path.exists(audio_path):
                    logging.warning(f"Missing audio: {audio_path}")
                    skipped += 1
                    continue

                # Select localized fields
                question = (pick_field(sample, "question", args.lang) or "").strip()
                choices = pick_field(sample, "choices", args.lang) or []
                if not isinstance(choices, list) or len(choices) == 0:
                    skipped += 1
                    continue
                choices = [str(c) for c in choices]

                # Build labeled text + map
                prompt_text, label_map = build_prompt_with_labels(question, choices)
                
                # Add MCQ instruction to the prompt
                mcq_instruction = "Please analyze the audio and select the single best answer choice from the options below. Answer with ONLY the letter (A, B, C, etc.).\n\n"
                prompt_text = mcq_instruction + prompt_text

                # Build chat in the format Qwen2.5-Omni expects
                # (system + user with {"type": "audio"} and {"type": "text"} blocks)
                conversations = [
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "path": audio_path},
                            {"type": "text", "text": prompt_text},
                        ],
                    },
                ]

                # Tokenize & pack for the model using Qwen3 Omni format
                try:
                    # Prepare conversation in Qwen3 format
                    text = processor.apply_chat_template(
                        conversations,
                        add_generation_prompt=True,
                        tokenize=False
                    )
                    
                    # Extract audio paths from conversations
                    audio_paths = extract_audio_from_conversations(conversations)
                    
                    # Load audio waveforms - Qwen processor expects raw numpy arrays
                    # NOT dicts with "array"/"sampling_rate" keys
                    audio_tensors = []
                    if audio_paths:
                        for audio_path in audio_paths:
                            waveform, sample_rate = torchaudio.load(audio_path)
                            
                            # Handle stereo/multi-channel audio: convert to mono by averaging channels
                            if waveform.shape[0] > 1:
                                waveform = waveform.mean(dim=0, keepdim=True)
                            
                            # Squeeze to 1D array and ensure it's contiguous
                            audio_array = waveform.squeeze(0).numpy()
                            
                            # Ensure correct dtype (float32) to match model precision
                            if audio_array.dtype != np.float32:
                                audio_array = audio_array.astype(np.float32)
                            
                            audio_tensors.append(audio_array)
                    
                    # Debug: log audio tensor info for first few samples
                    if processed < 2 and audio_tensors:
                        logging.info(f"Audio tensors: {len(audio_tensors)} arrays, first shape: {audio_tensors[0].shape}, dtype: {audio_tensors[0].dtype}")
                    
                    # Process inputs with the processor (audio-only)
                    # Pass list of numpy arrays directly, not dicts
                    inputs = processor(
                        text=text,
                        audio=audio_tensors if audio_tensors else None,
                        return_tensors="pt",
                        padding=True,
                    )
                    
                    # Debug: log keys and shapes for first few samples
                    if processed < 2:
                        shapes_info = {k: getattr(v, 'shape', 'N/A') for k, v in inputs.items()}
                        logging.info(f"Inputs keys/shapes: {shapes_info}")
                    
                    # Convert audio inputs to match model dtype (BFloat16 if model uses it)
                    # Check model's dtype and convert audio-related inputs to match
                    model_dtype = next(model.parameters()).dtype
                    if processed < 2:
                        logging.info(f"Model dtype: {model_dtype}")
                    
                    # Convert audio feature inputs to model dtype
                    for key in list(inputs.keys()):
                        if 'audio' in key.lower() or 'feature' in key.lower():
                            if hasattr(inputs[key], 'dtype') and inputs[key].dtype == torch.float32:
                                if model_dtype == torch.bfloat16:
                                    inputs[key] = inputs[key].to(torch.bfloat16)
                                elif model_dtype == torch.float16:
                                    inputs[key] = inputs[key].to(torch.float16)
                    
                    # Move inputs to appropriate device
                    # For multi-GPU (device_map="auto"), tensors will be moved automatically
                    # For single GPU, move to the model's device
                    if hasattr(model, 'hf_device_map'):
                        # Multi-GPU mode - inputs stay on CPU or first device, model handles distribution
                        target_device = list(model.hf_device_map.values())[0] if model.hf_device_map else 'cuda:0'
                    else:
                        # Single device mode
                        target_device = next(model.parameters()).device
                    
                    inputs = {k: (v.to(target_device) if hasattr(v, "to") and v is not None else v) 
                             for k, v in inputs.items() if v is not None}

                    # Generate text response from multimodal input
                    input_length = inputs['input_ids'].size(-1) if 'input_ids' in inputs else None
                    gen_output = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=processor.tokenizer.eos_token_id,
                        return_dict_in_generate=False,  # Return plain tensor instead of output object
                    )
                    
                    # Extract generated token IDs from output
                    # Model may return GenerateDecoderOnlyOutput despite return_dict_in_generate=False
                    if hasattr(gen_output, 'sequences'):
                        # GenerateDecoderOnlyOutput or GenerateOutput object (most common)
                        generated_ids = gen_output.sequences
                    elif isinstance(gen_output, torch.Tensor):
                        # Direct tensor output
                        generated_ids = gen_output
                    elif isinstance(gen_output, (tuple, list)) and len(gen_output) > 0:
                        # Tuple/list output - take first element
                        if isinstance(gen_output[0], torch.Tensor):
                            generated_ids = gen_output[0]
                        elif hasattr(gen_output[0], 'sequences'):
                            generated_ids = gen_output[0].sequences
                        else:
                            raise ValueError(f"Unexpected tuple element type: {type(gen_output[0])}")
                    else:
                        # Last resort fallback
                        raise ValueError(f"Unexpected generate output type: {type(gen_output)}")
                    
                    # Ensure it's a tensor
                    if not isinstance(generated_ids, torch.Tensor):
                        raise TypeError(f"generated_ids should be tensor, got {type(generated_ids)}, original output: {type(gen_output)}")
                    
                    # Move to CPU if needed
                    if generated_ids.device.type != 'cpu':
                        generated_ids = generated_ids.cpu()
                    
                    # Extract only new tokens (skip input prompt)
                    if input_length is not None and generated_ids.dim() >= 2 and generated_ids.size(-1) > input_length:
                        generated_ids = generated_ids[:, input_length:]
                    
                    # Decode to text using tokenizer directly (more reliable)
                    raw_text = processor.tokenizer.batch_decode(
                        generated_ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False
                    )[0].strip()
                    
                except Exception as gen_error:
                    logging.error(f"Generation error for sample {sample.get('id', 'NA')}: {gen_error}")
                    raw_text = ""
                norm = normalize_prediction_text(raw_text)
                letter = extract_answer_letter(norm, label_map)
                mapped = map_letter_to_choice(letter, label_map)

                # Ground-truth (localized if available)
                gt_answer = pick_field(sample, "answer", args.lang)
                predictions.append({
                    "id": sample.get("id"),
                    "question": question,
                    "answer": gt_answer if gt_answer is not None else sample.get("answer", ""),
                    "model_output": mapped,
                    "model_output_letter": letter,
                    "raw_output": raw_text,
                    "task": sample.get("task", sample.get("modality", "unknown")),
                    "difficulty": sample.get("difficulty", sample.get("level", "unknown")),
                    "category": sample.get("category", "unknown"),
                    "choices": choices,
                    "lang": args.lang,
                    **({"sub-category": sample["sub-category"]} if "sub-category" in sample else {})
                })
                processed += 1

                if processed <= args.print_first:
                    logging.info(
                        f"\nQ: {question}\nChoices: {choices}\nLetter: {letter} -> {mapped}\n"
                        f"GT: {gt_answer if gt_answer is not None else sample.get('answer','')}\nRaw: {raw_text}\n"
                    )

            except Exception as e:
                logging.error(f"Error processing sample {sample.get('id', 'NA')}: {e}")
                skipped += 1

    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    logging.info(f"Inference complete. Processed={processed}, Skipped={skipped}")
    print(f"Saved {len(predictions)} predictions to {out_path}")


if __name__ == "__main__":
    # CRITICAL: Set CUDA_VISIBLE_DEVICES before any CUDA operations
    # Parse device argument early to restrict GPU visibility
    parser_early = argparse.ArgumentParser(add_help=False)
    parser_early.add_argument("--device", default="auto")
    args_early, _ = parser_early.parse_known_args()
    
    if "," in args_early.device and args_early.device != "auto":
        # Extract GPU IDs from cuda:2,3 format
        gpu_ids = args_early.device.replace("cuda:", "").replace(" ", "").split(",")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
        print(f"🔧 Set CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
        print(f"   GPUs {gpu_ids} will appear as cuda:0, cuda:1, ... to PyTorch")
    
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user", file=sys.stderr)
        sys.exit(1)
