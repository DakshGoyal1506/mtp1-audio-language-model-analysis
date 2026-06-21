import argparse
import json
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import List, Dict, Tuple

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
DEFAULT_MMAR_ROOT = os.environ.get(
    "MMAR_ROOT",
    os.path.join(DEFAULT_DATA_ROOT, "MMAR") if DEFAULT_DATA_ROOT else "",
)
DEFAULT_MMAR_JSON = os.environ.get("MMAR_JSON", "")
DEFAULT_OUTPUT = os.path.join(DEFAULT_REPO_ROOT, "outputs", "predictions_mmar.json")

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
    # Handle MMAR dataset audio paths
    if rel.startswith("./audio/"):
        return os.path.join(mmar_root, rel[2:])  # strip leading ./
    return os.path.join(mmar_root, rel) if not os.path.isabs(rel) else rel


def build_messages(audio_path: str, question: str, choices: List[str]) -> Tuple[List[Dict], Dict[str, str]]:
    
    labeled = []
    label_map = {}
    
    for i, c in enumerate(choices):
        label = chr(65 + i)  # A, B, C ...
        labeled.append(f"{label}. {c}")
        label_map[label] = c
    
    last_label = chr(64 + len(choices))
    
    user_content = (
        "<|AUDIO|>\n"
        f"Question: {question}\n\n"
        "Choices:\n" + "\n".join(labeled) + "\n\n"
        f"Answer with the LETTER only (A-{last_label}). Do not add words."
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
    matches = re.findall(r"\b([A-Z])\b", raw_clean)
    for m in matches:
        if m in allowed:
            return m
    m2 = re.search(r"([A-Z])", raw_clean)
    if m2 and m2.group(1) in allowed:
        return m2.group(1)
    lowered = raw_clean.lower()
    for label, choice in label_map.items():
        if choice.lower() in lowered:
            return label
    best = max(label_map.items(), key=lambda kv: difflib.SequenceMatcher(None, lowered, kv[1].lower()).ratio())[0]
    return best


def map_letter_to_choice(letter: str, label_map: Dict[str, str]) -> str:
    return label_map.get(letter, label_map[next(iter(label_map))]) if label_map else ""


def main():
    
    parser = argparse.ArgumentParser(description="Run DeSTA2.5-Audio on MMAR and save predictions.json")
    parser.add_argument("--model-id", default="DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B", help="HF model id")
    parser.add_argument("--device", default="cuda", help="Device string, e.g., cuda | cuda:0 | cpu")
    parser.add_argument("--mmar-root", default=DEFAULT_MMAR_ROOT, help="Path to local MMAR root with audio")
    parser.add_argument("--data-file", default=DEFAULT_MMAR_JSON, help="Path to local MMAR json")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSON path")
    parser.add_argument("--print-first", type=int, default=3, help="Print first N examples for sanity")
    parser.add_argument("--verbosity", type=int, default=1, help="0=warn, 1=info, 2=debug")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Max new tokens to generate")
    args = parser.parse_args()

    if not args.mmar_root:
        parser.error("Provide --mmar-root or set MMAR_ROOT / MTP1_DATA_ROOT.")
    if not args.data_file:
        parser.error("Provide --data-file or set MMAR_JSON.")

    setup_logging(args.verbosity)
    warnings.filterwarnings("ignore", message=r"The attention mask is not set")

    logging.info(f"Loading model: {args.model_id}")
    model = DeSTA25AudioModel.from_pretrained(args.model_id, torch_dtype=torch.float16)
    model.to(args.device)
    model.eval()

    logging.info(f"Loading MMAR dataset metadata from local file: {args.data_file}")
    with open(args.data_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    dataset_len = len(dataset)
    logging.info(f"Loaded {dataset_len} samples from MMAR metadata")

    predictions = []
    processed = skipped = 0

    with torch.inference_mode():
        iterator = tqdm(dataset, total=dataset_len)
        
        for sample in iterator:
            
            try:
                audio_rel = sample.get("audio_path") or sample.get("audio_id") or ""
                audio_path = resolve_audio_path(args.mmar_root, audio_rel)
                
                if not os.path.exists(audio_path):
                    logging.warning(f"Missing audio: {audio_path}")
                    skipped += 1
                    continue

                question = sample.get("question", "").strip()
                choices = sample.get("choices", [])
                
                if not choices:
                    skipped += 1
                    continue

                messages, label_map = build_messages(audio_path, question, choices)
                outputs = model.generate(messages=messages, do_sample=False, temperature=0.0, max_new_tokens=args.max_new_tokens)

                raw = extract_text_from_outputs(outputs)
                letter = extract_answer_letter(raw, label_map)
                mapped = map_letter_to_choice(letter, label_map)

                predictions.append({
                    "id": sample.get("id"),
                    "question": question,
                    "answer": sample.get("answer", ""),
                    "model_prediction": mapped,
                    "model_output_letter": letter,
                    "raw_output": raw,
                    "modality": sample.get("modality", "unknown"),
                    "task": sample.get("task", "unknown"),
                    "difficulty": sample.get("difficulty", sample.get("level", "unknown")),
                    "category": sample.get("category", "unknown"),
                    "choices": choices,
                    "audio_path": audio_rel,
                    **({"sub-category": sample["sub-category"]} if "sub-category" in sample else {})
                })
                processed += 1

                if processed <= args.print_first:
                    logging.info(
                        f"Q: {question}\nChoices: {choices}\nLetter: {letter} -> {mapped}\nGT: {sample.get('answer','')}\nRaw: {raw}\n"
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
    # print(f"Run evaluation with: python evaluation.py --input {out_path}")  # Update path as needed


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user", file=sys.stderr)
        sys.exit(1)
