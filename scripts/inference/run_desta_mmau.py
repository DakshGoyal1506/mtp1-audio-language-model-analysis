import argparse
import json
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import List, Dict, Tuple
import random
import numpy as np

import torch
from datasets import load_dataset
from tqdm import tqdm
import re
import difflib

REPO_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY_ROOT = REPO_ROOT / "third_party" / "desta25_audio"
if THIRD_PARTY_ROOT.is_dir() and str(THIRD_PARTY_ROOT) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_ROOT))

try:
    from desta import DeSTA25AudioModel
except ImportError as exc:
    raise SystemExit(
        "Failed to import DeSTA2.5-Audio. Ensure third_party/desta25_audio/ is present "
        "or install a compatible upstream copy before running this script."
    ) from exc

DEFAULT_REPO_ROOT = os.environ.get("MTP1_ROOT", str(REPO_ROOT))
DEFAULT_DATA_ROOT = os.environ.get("MTP1_DATA_ROOT", "")
DEFAULT_MMAU_ROOT = os.environ.get(
    "MMAU_ROOT",
    os.path.join(DEFAULT_DATA_ROOT, "MMAU") if DEFAULT_DATA_ROOT else "",
)
DEFAULT_MMAU_JSON = os.environ.get("MMAU_JSON", "")
DEFAULT_OUTPUT = os.path.join(DEFAULT_REPO_ROOT, "outputs", "predictions_vad.json")

# ---------------------------------------------------------------------------
# LEGACY IMPLEMENTATION (commented out for reference)
# Previous helper functions before adopting letter-labeled prompt strategy.
# Kept to allow easy rollback or comparison.
#
# def build_messages(audio_path: str, question: str, choices: List[str]) -> List[Dict]:
#     return [
#         {"role": "system", "content": "You are a helpful assistant that analyzes audio content."},
#         {"role": "user", "content": ("<|AUDIO|>\n" f"{question}\n\n" f"Options: {', '.join(choices)}"),
#          "audios": [{"audio": audio_path, "text": None}]},
#     ]
#
# def map_to_choice(text: str, choices: List[str]) -> str:
#     import difflib
#     t = text.lower()
#     for c in choices:
#         if c.lower() in t or t in c.lower():
#             return c
#     return max(choices, key=lambda c: difflib.SequenceMatcher(None, t, c.lower()).ratio())
#
# Legacy inference loop snippet (replaced by letter-based selection):
#                messages = build_messages(audio_path, question, choices)
#                outputs = model.generate(messages=messages, do_sample=False, temperature=0.0, max_new_tokens=16)
#                raw = extract_text_from_outputs(outputs)
#                norm = normalize_prediction_text(raw)
#                mapped = map_to_choice(norm, choices)
# ---------------------------------------------------------------------------


def setup_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity <= 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(
        level=level,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S',
    )


def resolve_audio_path(mmar_root: str, rel: str) -> str:
    # Handle both full and mini test folders
    if rel.startswith("./test-audios/") or rel.startswith("./test-mini-audios/"):
        return os.path.join(mmar_root, rel[2:])  # strip leading ./
    return os.path.join(mmar_root, rel) if not os.path.isabs(rel) else rel


def build_messages(audio_path: str, question: str, choices: List[str]) -> Tuple[List[Dict], Dict[str, str]]:
    """Build chat messages with enumerated (A., B., ...) choices and return label->choice map."""
    labeled = []
    label_map = {}
    for i, c in enumerate(choices):
        label = chr(65 + i)  # A, B, C, D, E, F, G, H, ...
        labeled.append(f"{label}. {c}")
        label_map[label] = c
    
    # Build dynamic instruction based on actual number of choices
    if len(choices) == 2:
        letter_range = "A or B"
    elif len(choices) <= 5:
        last_label = chr(64 + len(choices))  # A=65, so 64+n gives us the nth letter
        letter_range = f"A-{last_label}"
    else:  # Handle cases with more than 5 choices (like the 8-choice question)
        last_label = chr(64 + len(choices))
        letter_range = f"A-{last_label}"
    
    user_content = (
        "<|AUDIO|>\n"
        f"Question: {question}\n\n"
        "Choices:\n" + "\n".join(labeled) + "\n\n"
        f"Answer with the LETTER only ({letter_range}). Do not add words or explanations."
    )
    messages = [
        {"role": "system", "content": "You are a helpful assistant that selects the single best answer choice given an audio clip."},
        {"role": "user", "content": user_content, "audios": [{"audio": audio_path, "text": None}]},
    ]
    return messages, label_map


def extract_text_from_outputs(outputs) -> str:
    if hasattr(outputs, "text"):
        if isinstance(outputs.text, list) and outputs.text:
            return str(outputs.text[0]).strip()
        return str(outputs.text).strip()
    if isinstance(outputs, list) and outputs:
        first = outputs[0]
        if isinstance(first, str):
            return first.strip()
        if hasattr(first, "text"):
            return str(first.text).strip()
    if isinstance(outputs, str):
        return outputs.strip()
    return str(outputs).strip()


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
    
    # First, look for exact letter matches in word boundaries (most reliable)
    matches = re.findall(r"\b([A-Z])\b", raw_clean)
    for m in matches:
        if m in allowed:
            return m
    
    # Then look for any capital letter that's valid for this question
    matches = re.findall(r"([A-Z])", raw_clean)
    for m in matches:
        if m in allowed:
            return m
    
    # Look for lowercase letters and convert to uppercase
    matches = re.findall(r"\b([a-z])\b", raw_clean)
    for m in matches:
        upper_m = m.upper()
        if upper_m in allowed:
            return upper_m
    
    # Content-based matching as fallback
    lowered = raw_clean.lower()
    for label, choice in label_map.items():
        if choice.lower() in lowered:
            return label
    
    # If nothing matches, return the first available letter (A for most cases)
    if allowed:
        return min(allowed)  # This will return 'A' for most cases
    return "A"


def map_letter_to_choice(letter: str, label_map: Dict[str, str]) -> str:
    """Map letter to choice text, with robust fallback."""
    if not label_map:
        return ""
    if letter in label_map:
        return label_map[letter]
    # If letter not found, return the first choice as fallback
    return label_map[min(label_map.keys())]


# ----------------------------- New helpers ---------------------------------

def pick_field(sample: Dict, base: str, lang: str):
    """Return localized field when available, falling back to English."""
    if lang == "hi":
        hi_key = f"{base}_hi"
        if hi_key in sample and sample[hi_key] not in (None, ""):
            return sample[hi_key]
    return sample.get(base)


def main():
    parser = argparse.ArgumentParser(description="Run DeSTA2.5-Audio on MMAU and save predictions.json")
    parser.add_argument("--model-id", default="DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B", help="HF model id")
    parser.add_argument("--device", default="cuda", help="Device string, e.g., cuda | cuda:0 | cpu")
    parser.add_argument("--mmau-root", default=DEFAULT_MMAU_ROOT, help="Path to local MMAU root with audio")
    parser.add_argument("--data-file", default=DEFAULT_MMAU_JSON, help="Path to MMAU json (test or mini)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSON path")
    parser.add_argument("--print-first", type=int, default=3, help="Print first N examples for sanity")
    parser.add_argument("--verbosity", type=int, default=1, help="0=warn, 1=info, 2=debug")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Max new tokens to generate")
    parser.add_argument("--lang", choices=["en", "hi"], default="en", help="Which fields to use from dataset: en (default) or hi (use *_hi fields if present)")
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
    # For additional reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logging.info(f"Set random seed to {args.seed}")

    logging.info(f"Loading model: {args.model_id}")
    model = DeSTA25AudioModel.from_pretrained(args.model_id, torch_dtype=torch.float16)
    model.to(args.device)
    model.eval()

    # -----------------------------------------------------------------------
    # Legacy Hugging Face dataset loading (commented out per user request)
    # logging.info("Loading MMAR dataset metadata from Hugging Face…")
    # dataset = load_dataset("BoJack/MMAR", split="test")
    # logging.info(f"Loaded {len(dataset)} samples from MMAR metadata")
    # -----------------------------------------------------------------------

    logging.info(f"Loading MMAU dataset metadata from local file: {args.data_file}")
    with open(args.data_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    logging.info(f"Loaded {len(dataset)} samples from MMAU metadata")

    predictions = []
    processed = skipped = 0
    choice_count_stats = {}  # Track distribution of choice counts

    with torch.inference_mode():
        for sample in tqdm(dataset, total=len(dataset)):
            try:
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
                    logging.warning(f"No valid choices for sample {sample.get('id', 'NA')}")
                    skipped += 1
                    continue

                # Use localized ground-truth if available
                gt_answer = pick_field(sample, "answer", args.lang)
                
                # Track choice count statistics
                num_choices = len(choices)
                choice_count_stats[num_choices] = choice_count_stats.get(num_choices, 0) + 1
                
                # Log choice count for debugging (only for first few samples)
                if processed < 5:
                    logging.info(f"Sample {sample.get('id', 'NA')}: {num_choices} choices")
                elif processed == 5:
                    logging.info("(Choice count logging disabled for remaining samples)")

                messages, label_map = build_messages(audio_path, question, [str(c) for c in choices])
                outputs = model.generate(messages=messages, do_sample=False, temperature=0.0, max_new_tokens=args.max_new_tokens)

                raw = extract_text_from_outputs(outputs)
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
    
    # Print choice count statistics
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
