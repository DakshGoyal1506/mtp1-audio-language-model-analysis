import argparse
import json
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import List, Dict, Tuple

import torch
import librosa
from tqdm import tqdm
import re

from transformers import AutoConfig, AutoProcessor, AutoModelForCausalLM
import transformers
import huggingface_hub

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO_ROOT = os.environ.get("MTP1_ROOT", str(REPO_ROOT))
DEFAULT_DATA_ROOT = os.environ.get("MTP1_DATA_ROOT", "")
DEFAULT_MMAU_ROOT = os.environ.get(
    "MMAU_ROOT",
    os.path.join(DEFAULT_DATA_ROOT, "MMAU") if DEFAULT_DATA_ROOT else "",
)
DEFAULT_MMAU_JSON = os.environ.get("MMAU_JSON", "")
DEFAULT_OUTPUT = os.path.join(DEFAULT_REPO_ROOT, "outputs", "audio_flamingo_mmau_predictions.json")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity <= 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(
        level=level,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S',
    )

# ---------------------------------------------------------------------------
# Path + dataset helpers
# ---------------------------------------------------------------------------

def resolve_audio_path(mmar_root: str, rel: str) -> str:
    # Handle both full and mini test folders
    if rel.startswith("./test-audios/") or rel.startswith("./test-mini-audios/"):
        return os.path.join(mmar_root, rel[2:])  # strip leading ./
    return os.path.join(mmar_root, rel) if not os.path.isabs(rel) else rel

def pick_field(sample: Dict, base: str, lang: str):
    """Return localized field when available, falling back to English."""
    if lang == "hi":
        hi_key = f"{base}_hi"
        if hi_key in sample and sample[hi_key] not in (None, ""):
            return sample[hi_key]
    return sample.get(base)

# ---------------------------------------------------------------------------
# Choice-label helpers (keep your letter-only contract)
# ---------------------------------------------------------------------------

def build_letter_map(choices: List[str]) -> Tuple[str, Dict[str, str], str]:
    """Return (prompt_text, label_map, letter_range_str)."""
    labeled = []
    label_map = {}
    for i, c in enumerate(choices):
        label = chr(65 + i)  # A, B, C, ...
        labeled.append(f"{label}. {c}")
        label_map[label] = c

    if len(choices) == 2:
        letter_range = "A or B"
    else:
        last_label = chr(64 + len(choices))
        letter_range = f"A-{last_label}"

    prompt_text = (
        "Question: {}\n\nChoices:\n{}\n\n"
        "Answer with the LETTER only ({}). Do not add words or explanations."
    ).format("{QUESTION}", "\n".join(labeled), letter_range)

    return prompt_text, label_map, letter_range

def extract_answer_letter(raw: str, label_map: Dict[str, str]) -> str:
    """Extract a single capital letter corresponding to a choice. Falls back to heuristics."""
    if not raw:
        return ""
    raw_clean = raw.strip()
    allowed = set(label_map.keys())

    # Exact letter in word boundaries
    matches = re.findall(r"\b([A-Z])\b", raw_clean)
    for m in matches:
        if m in allowed:
            return m

    # Any capital letter
    for m in re.findall(r"([A-Z])", raw_clean):
        if m in allowed:
            return m

    # Lowercase letter
    for m in re.findall(r"\b([a-z])\b", raw_clean):
        if m.upper() in allowed:
            return m.upper()

    # If nothing else, default to 'A'
    return min(allowed) if allowed else "A"

def map_letter_to_choice(letter: str, label_map: Dict[str, str]) -> str:
    if letter in label_map:
        return label_map[letter]
    return label_map[min(label_map.keys())] if label_map else ""

# ---------------------------------------------------------------------------
# AF3 (Qwen2-Audio) chat+processor helpers
# ---------------------------------------------------------------------------

def build_qwen2audio_conversation(audio_array, sr: int, text_instruction: str):
    """
    Qwen2-Audio chat format:
      [{"role": "user", "content": [{"type":"audio", "audio": <np.ndarray>,"sampling_rate":sr},
                                    {"type":"text","text": "..."}]}]
    See HF docs for Qwen2-Audio usage. 
    """
    return [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio_array, "sampling_rate": sr},
                {"type": "text", "text": text_instruction},
            ],
        }
    ]

def check_transformers_version():
    """Check if transformers version supports the required model types."""
    try:
        import transformers
        import huggingface_hub
        tf_version = transformers.__version__
        hub_version = huggingface_hub.__version__
        logging.info(f"Transformers={tf_version}, HF Hub={hub_version}")
        
        # Parse version to check if it's recent enough
        major, minor = map(int, tf_version.split('.')[:2])
        if major < 4 or (major == 4 and minor < 35):
            logging.warning(f"Transformers version {tf_version} may not support all model types.")
            logging.warning("Consider upgrading: pip install --upgrade transformers")
    except Exception as e:
        logging.warning(f"Could not check transformers version: {e}")

def main():
    parser = argparse.ArgumentParser(description="Run NVIDIA Audio Flamingo 3 on MMAU and save predictions.json")
    parser.add_argument("--model-id", default="nvidia/audio-flamingo-3", help="HF model id")
    parser.add_argument("--device", default="cuda", help="Device string, e.g., cuda | cuda:0 | cpu")
    parser.add_argument("--mmau-root", default=DEFAULT_MMAU_ROOT, help="Path to local MMAU root with audio")
    parser.add_argument("--data-file", default=DEFAULT_MMAU_JSON, help="Path to MMAU json (test or mini)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSON path")
    parser.add_argument("--print-first", type=int, default=3, help="Print first N examples for sanity")
    parser.add_argument("--verbosity", type=int, default=1, help="0=warn, 1=info, 2=debug")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Max new tokens to generate")
    parser.add_argument("--lang", choices=["en", "hi"], default="en", help="Use *_hi localized fields if present")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto", help="Inference dtype")
    args = parser.parse_args()

    if not args.mmau_root:
        parser.error("Provide --mmau-root or set MMAU_ROOT / MTP1_DATA_ROOT.")
    if not args.data_file:
        parser.error("Provide --data-file or set MMAU_JSON.")

    setup_logging(args.verbosity)
    warnings.filterwarnings("ignore", message=r"The attention mask is not set")
    
    # Check transformers version
    check_transformers_version()

    # ------------------ Model & processor ------------------
    logging.info(f"Loading AF3 model: {args.model_id}")

    # Pick dtype
    if args.dtype == "bf16":
        torch_dtype = torch.bfloat16
    elif args.dtype == "fp16":
        torch_dtype = torch.float16
    else:
        torch_dtype = (
            torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else (torch.float16 if torch.cuda.is_available() else torch.float32)
        )

    try:
        # 1) Load config FIRST with remote code and revision=main
        config = AutoConfig.from_pretrained(
            args.model_id,
            trust_remote_code=True,
            revision="main",
        )

        # 2) Processor (can be a custom Processor class in the repo)
        processor = AutoProcessor.from_pretrained(
            args.model_id,
            trust_remote_code=True,
            revision="main",
        )

        # 3) Model (remote code)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            config=config,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            revision="main",
        )

        logging.info(f"Resolved classes -> config: {config.__class__.__name__}, "
                     f"processor: {processor.__class__.__name__}, "
                     f"model: {model.__class__.__name__}")

    except Exception as e:
        error_msg = str(e)
        if "llava_llama" in error_msg or "model type" in error_msg.lower():
            logging.error(f"Model type 'llava_llama' not recognized: {e}")
            logging.info("This is likely due to an outdated transformers version.")
            logging.info("Solutions:")
            logging.info("1. Update transformers: pip install --upgrade transformers")
            logging.info("2. Install from source: pip install git+https://github.com/huggingface/transformers.git")
            logging.info("3. Or try with a different model that's supported by your transformers version")
            sys.exit(1)
        else:
            logging.error(f"Failed to load model with AutoConfig approach: {e}")
            logging.info("Trying fallback approach without explicit config...")
            
            # Fallback: try loading without explicit config, also with revision=main
            try:
                processor = AutoProcessor.from_pretrained(
                    args.model_id,
                    trust_remote_code=True,
                    revision="main",
                )
                model = AutoModelForCausalLM.from_pretrained(
                    args.model_id,
                    torch_dtype=torch_dtype,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                    revision="main",
                )
            except Exception as e2:
                logging.error(f"Fallback also failed: {e2}")
                logging.info("Please try updating transformers: pip install --upgrade transformers")
                logging.info("Or install from source: pip install git+https://github.com/huggingface/transformers.git")
                sys.exit(1)

    model.to(args.device)
    model.eval()

    # Derive target sampling rate from the processor if present (fallback 16k)
    target_sr = getattr(getattr(processor, "feature_extractor", None), "sampling_rate", 16000)

    # ------------------ Data ------------------
    logging.info(f"Loading MMAU dataset metadata from local file: {args.data_file}")
    with open(args.data_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    logging.info(f"Loaded {len(dataset)} samples from MMAU metadata")

    predictions = []
    processed = skipped = 0
    choice_count_stats: Dict[int, int] = {}

    with torch.inference_mode():
        for sample in tqdm(dataset, total=len(dataset)):
            try:
                audio_rel = sample.get("audio_id") or sample.get("audio_path") or ""
                audio_path = resolve_audio_path(args.mmau_root, audio_rel)
                if not os.path.exists(audio_path):
                    logging.warning(f"Missing audio: {audio_path}")
                    skipped += 1
                    continue

                # Localized fields
                question = (pick_field(sample, "question", args.lang) or "").strip()
                choices = pick_field(sample, "choices", args.lang) or []
                if not isinstance(choices, list) or len(choices) == 0:
                    logging.warning(f"No valid choices for sample {sample.get('id', 'NA')}")
                    skipped += 1
                    continue
                gt_answer = pick_field(sample, "answer", args.lang)

                # Stats
                num_choices = len(choices)
                choice_count_stats[num_choices] = choice_count_stats.get(num_choices, 0) + 1
                if processed < 5:
                    logging.info(f"Sample {sample.get('id','NA')}: {num_choices} choices")
                elif processed == 5:
                    logging.info("(Choice count logging disabled for remaining samples)")

                # Letter-mapped prompt text
                prompt_text, label_map, _ = build_letter_map([str(c) for c in choices])
                prompt_text = prompt_text.replace("{QUESTION}", question)

                # Load audio -> numpy (float32), resampled to processor SR
                audio_array, sr = librosa.load(audio_path, sr=target_sr)

                # Build a single-turn conversation with audio + text instruction
                conversation = build_qwen2audio_conversation(audio_array, target_sr, prompt_text)

                # Turn conversation into model inputs
                # 1) get chat template string
                text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

                # 2) prepare tensors (pairs 'text' + 'audios')
                inputs = processor(
                    text=[text],
                    audios=[audio_array],
                    return_tensors="pt",
                    padding=True
                )

                # Move to device
                inputs = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}

                # Generate
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=0.0
                )
                # Slice off the prompt tokens
                gen_ids = gen_ids[:, inputs["input_ids"].size(1):]
                raw = processor.batch_decode(
                    gen_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                )[0].strip()

                letter = extract_answer_letter(raw, label_map)
                mapped = map_letter_to_choice(letter, label_map)

                predictions.append({
                    "id": sample.get("id"),
                    "question": question,
                    "answer": gt_answer if gt_answer is not None else sample.get("answer", ""),
                    "model_output": mapped,
                    "model_output_letter": letter,
                    "raw_output": raw,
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
                        f"Q: {question}\nChoices: {choices}\nLetter: {letter} -> {mapped}\nGT: {gt_answer if gt_answer is not None else sample.get('answer','')}\nRaw: {raw}\n"
                    )

            except Exception as e:
                logging.error(f"Error processing sample {sample.get('id', 'NA')}: {e}")
                skipped += 1

    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    logging.info(f"Inference complete. Processed={processed}, Skipped={skipped}")

    if choice_count_stats:
        logging.info("Choice count distribution:")
        for count, freq in sorted(choice_count_stats.items()):
            logging.info(f"  {count} choices: {freq} questions")

    print(f"Saved {len(predictions)} predictions to {out_path}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user", file=sys.stderr)
        sys.exit(1)
