#!/usr/bin/env python3
"""
Custom DeSTA2.5-Audio inference script built from user-supplied components.
The encoder path and optional Q-Former weights should be supplied through
CLI arguments or environment variables.

This script uses the mel-bins dimension fix for proper Indic Whisper integration.
"""

import argparse
import json
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
from tqdm import tqdm
import re
import difflib

# Prefer the vendored DeSTA2.5-Audio snapshot for reproducibility.
REPO_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY_ROOT = REPO_ROOT / "third_party" / "desta25_audio"
if THIRD_PARTY_ROOT.is_dir() and str(THIRD_PARTY_ROOT) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_ROOT))
try:
    from desta import DeSTA25AudioModel
    from desta.models.modeling_desta25 import DeSTA25Config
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
DEFAULT_WHISPER_WEIGHTS = os.environ.get("WHISPER_WEIGHTS", "")
DEFAULT_QFORMER_WEIGHTS = os.environ.get("QFORMER_WEIGHTS", "")
DEFAULT_OUTPUT = os.path.join(DEFAULT_REPO_ROOT, "outputs", "predictions_custom_desta.json")


def setup_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity <= 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(
        level=level,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S',
    )


def resolve_audio_path(mmar_root: str, rel: str) -> str:
    """Resolve audio file paths for both test and mini test folders"""
    if rel.startswith("./test-audios/") or rel.startswith("./test-mini-audios/"):
        return os.path.join(mmar_root, rel[2:])  # strip leading ./
    return os.path.join(mmar_root, rel) if not os.path.isabs(rel) else rel


def build_messages(audio_path: str, question: str, choices: List[str]) -> Tuple[List[Dict], Dict[str, str]]:
    """Build chat messages with enumerated (A., B., ...) choices and return label->choice map."""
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
    """Extract text from model outputs"""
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


def extract_answer_letter(raw: str, label_map: Dict[str, str]) -> str:
    """Extract a single capital letter corresponding to a choice. Falls back to heuristics."""
    if not raw:
        return ""
    
    raw_clean = raw.strip()
    allowed = set(label_map.keys())
    
    # Try to find isolated capital letters
    matches = re.findall(r"\b([A-Z])\b", raw_clean)
    for m in matches:
        if m in allowed:
            return m
    
    # Try any capital letter
    m2 = re.search(r"([A-Z])", raw_clean)
    if m2 and m2.group(1) in allowed:
        return m2.group(1)
    
    # Fallback: check if choice text appears in output
    lowered = raw_clean.lower()
    for label, choice in label_map.items():
        if choice.lower() in lowered:
            return label
    
    # Last resort: best string match
    best = max(label_map.items(), key=lambda kv: difflib.SequenceMatcher(None, lowered, kv[1].lower()).ratio())[0]
    return best


def map_letter_to_choice(letter: str, label_map: Dict[str, str]) -> str:
    """Map letter back to choice text"""
    return label_map.get(letter, label_map[next(iter(label_map))]) if label_map else ""


def pick_field(sample: Dict, base: str, lang: str):
    """Return localized field when available, falling back to English."""
    if lang == "hi":
        hi_key = f"{base}_hi"
        if hi_key in sample and sample[hi_key] not in (None, ""):
            return sample[hi_key]
    return sample.get(base)


def create_custom_desta_config(
    indic_whisper_path: str,
    qformer_path: Optional[str] = None,
    llm_model_id: str = "meta-llama/Llama-3.1-8B-Instruct",
    force_manual_whisper: bool = False,
    autoconvert_safetensors: bool = True,
    use_vad: bool = False,
    vad_device_preference: str = "cpu"
) -> DeSTA25Config:
    """Create DeSTA25 config with custom local paths"""
    
    config = DeSTA25Config(
        # Core model paths - NOTE: llm_model_id should be a STANDARD HuggingFace model, 
        # NOT a complete DeSTA model like "DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B"
        llm_model_id=llm_model_id,  # Standard HuggingFace LLM (e.g., meta-llama/Llama-3.1-8B-Instruct)
        encoder_model_id="openai/whisper-large-v3",  # Fallback, but we'll use local
        whisper_local_weights=indic_whisper_path,  # Local Indic Whisper
        qformer_local_weights=qformer_path,  # Local Q-Former (if available)
        
        # Whisper loading preferences
        whisper_force_manual_load=force_manual_whisper,
        whisper_autoconvert_to_safetensors=autoconvert_safetensors,
        
        # Inference settings
        use_vad=use_vad,  # Enable/disable VAD for speech detection
        vad_device_preference=vad_device_preference,  # VAD device preference: "auto", "gpu", "cpu"
        
        # Model architecture (matching HuggingFace config)
        connector_mode="qformer_1",
        qformer_num_hidden_layers=6,  # Match HF config
        prompt_size=64,
        
        # Training settings
        use_lora=False,  # Set to True if using LoRA
        
        # Tokens
        audio_locator="<|AUDIO|>",
        placeholder_token="<|reserved_special_token_87|>",
    )
    
    return config


def load_custom_desta_model(
    indic_whisper_path: str,
    qformer_path: Optional[str] = None,
    llm_model_id: str = "meta-llama/Llama-3.1-8B-Instruct",
    device: str = "cuda",
    torch_dtype=torch.float16,
    force_manual_whisper: bool = False,
    use_vad: bool = False,
    vad_device_preference: str = "cpu"
) -> DeSTA25AudioModel:
    """Load custom DeSTA model with local components"""
    
    print("🚀 Creating custom DeSTA2.5-Audio model...")
    print(f"  📁 Indic Whisper: {indic_whisper_path}")
    print(f"  🧠 Q-Former: {qformer_path or 'Initialized fresh'}")
    print(f"  🦙 Llama: {llm_model_id}")
    
    # Create configuration
    config = create_custom_desta_config(
        indic_whisper_path=indic_whisper_path,
        qformer_path=qformer_path,
        llm_model_id=llm_model_id,
        force_manual_whisper=force_manual_whisper,
        use_vad=use_vad,
        vad_device_preference=vad_device_preference,
    )
    
    # Initialize model with custom config
    print("⚙️  Initializing model components...")
    model = DeSTA25AudioModel(config)
    
    # Setup generation utilities (processor, tokenizer, etc.)
    print("🔧 Setting up generation utilities...")
    model._setup_generation()
    
    # Load Q-Former weights if available
    if qformer_path and os.path.exists(qformer_path):
        print(f"📂 Loading Q-Former weights from {qformer_path}")
        try:
            if qformer_path.endswith('.safetensors'):
                from safetensors.torch import load_file
                qformer_state = load_file(qformer_path)
            else:
                qformer_state = torch.load(qformer_path, map_location='cpu')
                
            # Filter for QFormer-specific weights if loading from full model
            qformer_weights = {}
            for key, value in qformer_state.items():
                if 'connector' in key or 'qformer' in key:
                    # Remove potential prefix
                    clean_key = key
                    if key.startswith('perception.connector.'):
                        clean_key = key[len('perception.connector.'):]
                    elif key.startswith('connector.'):
                        clean_key = key[len('connector.'):]
                    qformer_weights[clean_key] = value
            
            if qformer_weights:
                missing, unexpected = model.perception.connector.load_state_dict(qformer_weights, strict=False)
                print(f"✅ Q-Former weights loaded - Missing: {len(missing)}, Unexpected: {len(unexpected)}")
            else:
                print("⚠️  No Q-Former weights found in checkpoint, using fresh initialization")
        except Exception as e:
            print(f"⚠️  Failed to load Q-Former weights: {e}")
            print("   Using fresh Q-Former initialization")
    else:
        print("🔧 Using fresh Q-Former initialization")
    
    # Move to device and set dtype  
    # Note: linter may complain but this works fine at runtime
    model = model.to(torch.device(device))  # type: ignore
    
    # ✅ Dtype alignment is now handled automatically in the model's __init__ method
    # No need for manual conversion here - the model ensures consistency internally
    try:
        # Just verify that dtypes are aligned (for logging purposes)
        llm_dtype = next(model.llm_model.parameters()).dtype
        proj_dtype = next(model.perception.connector.proj.parameters()).dtype
        whisper_dtype = next(model.perception.whisper.parameters()).dtype
        
        print(f"📊 Model dtype verification:")
        print(f"   LLM: {llm_dtype}")
        print(f"   Projection: {proj_dtype} {'✅' if proj_dtype == llm_dtype else '❌'}")
        print(f"   Whisper: {whisper_dtype} (kept in original dtype for stability)")
        
        if proj_dtype == llm_dtype:
            print(f"✅ Model dtypes properly aligned for inference")
        else:
            print(f"⚠️ Dtype mismatch detected - this may cause errors")
        
    except Exception as e:
        print(f"⚠️ Could not verify dtypes: {e}")
        print("   Model should still work if internal alignment succeeded")
    
    model.eval()
    
    # Basic validation
    print("🔍 Model loaded - basic validation...")
    try:
        # Check device and dtype
        model_device = next(model.parameters()).device
        model_dtype = next(model.parameters()).dtype
        print(f"   💾 Model device: {model_device}")
        print(f"   💾 Model dtype: {model_dtype}")
        
        # Check if our mel-bins fix is working
        processor_n_mels = getattr(model.processor.feature_extractor, 'n_mels', 'N/A')
        print(f"   🎵 Processor n_mels: {processor_n_mels}")
        
        if processor_n_mels == 80:
            print("   ✅ Mel-bins fix is working correctly!")
        
    except Exception as e:
        print(f"   ⚠️ Validation warning: {e}")
    
    print("✅ Custom DeSTA model loaded successfully!")
    
    # Quick smoke test to ensure model works
    print("🧪 Running smoke test...")
    try:
        import numpy as np
        dummy_audio = np.random.randn(16000).astype(np.float32)
        test_features = model.processor(dummy_audio, sampling_rate=16000, return_tensors='pt').input_features
        test_features = test_features.to(model.device)
        
        with torch.no_grad():
            # Test just the perception module (safer than full generation)
            audio_features, lengths = model.perception(test_features)
            
        print(f"   ✅ Smoke test passed - output shape: {audio_features.shape}")
        
    except Exception as e:
        print(f"   ⚠️ Smoke test failed: {e}")
        print("   Model may still work for inference, but please check for errors")
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Run custom DeSTA2.5-Audio on MMAU dataset")
    
    # Model paths
    parser.add_argument("--indic-whisper-path", 
                       default=DEFAULT_WHISPER_WEIGHTS,
                       help="Path to local Indic Whisper model")
    parser.add_argument("--qformer-path", 
                       default=DEFAULT_QFORMER_WEIGHTS,
                       help="Path to trained Q-Former weights (optional)")
    parser.add_argument("--llm-model-id", 
                       default="meta-llama/Llama-3.1-8B-Instruct",
                       help="HuggingFace LLM model ID")
    
    # Dataset paths
    parser.add_argument("--mmau-root", 
                       default=DEFAULT_MMAU_ROOT, 
                       help="Path to local MMAU root with audio")
    parser.add_argument("--data-file", 
                       default=DEFAULT_MMAU_JSON, 
                       help="Path to MMAU json (test or mini)")
    parser.add_argument("--output", 
                       default=DEFAULT_OUTPUT, 
                       help="Output JSON path")
    
    # Model settings
    parser.add_argument("--device", default="cuda", help="Device: cuda | cuda:0 | cpu")
    parser.add_argument("--torch-dtype", default="float16", choices=["float16", "bfloat16", "float32"],
                       help="Model dtype for memory efficiency")
    parser.add_argument("--force-manual-whisper", action="store_true",
                       help="Force manual Whisper loading (Strategy 0)")
    parser.add_argument("--vad-device", choices=["auto", "gpu", "cpu"], default="cpu",
                       help="VAD device preference: cpu (recommended, stable), auto (try GPU, fallback CPU), gpu (force GPU)")
    
    # Generation settings
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Generation temperature")
    parser.add_argument("--lang", choices=["en", "hi"], default="en", 
                       help="Dataset language: en (default) or hi")
    
    # Logging
    parser.add_argument("--print-first", type=int, default=3, help="Print first N examples")
    parser.add_argument("--verbosity", type=int, default=1, help="0=warn, 1=info, 2=debug")
    
    args = parser.parse_args()

    if not args.indic_whisper_path:
        parser.error("Provide --indic-whisper-path or set WHISPER_WEIGHTS.")
    if not args.mmau_root:
        parser.error("Provide --mmau-root or set MMAU_ROOT / MTP1_DATA_ROOT.")
    if not args.data_file:
        parser.error("Provide --data-file or set MMAU_JSON.")
    if args.qformer_path == "":
        args.qformer_path = None

    setup_logging(args.verbosity)
    warnings.filterwarnings("ignore", message=r"The attention mask is not set")
    
    # Convert torch dtype string to actual dtype
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.torch_dtype]
    
    # Validate paths
    if not os.path.exists(args.indic_whisper_path):
        print(f"❌ Indic Whisper path not found: {args.indic_whisper_path}")
        sys.exit(1)
    
    if args.qformer_path and not os.path.exists(args.qformer_path):
        print(f"❌ Q-Former path not found: {args.qformer_path}")
        sys.exit(1)
    
    # Load custom model
    model = load_custom_desta_model(
        indic_whisper_path=args.indic_whisper_path,
        qformer_path=args.qformer_path,
        llm_model_id=args.llm_model_id,
        device=args.device,
        torch_dtype=torch_dtype,
        force_manual_whisper=args.force_manual_whisper,
        use_vad=True,  # Enable VAD for speech detection
        vad_device_preference=args.vad_device,
    )
    
    # Load dataset
    logging.info(f"Loading MMAU dataset from: {args.data_file}")
    with open(args.data_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    logging.info(f"Loaded {len(dataset)} samples")
    
    predictions = []
    processed = skipped = 0
    
    print("🎯 Starting inference...")
    
    with torch.inference_mode():
        for sample in tqdm(dataset, desc="Processing samples"):
            try:
                # Get audio path
                audio_rel = sample.get("audio_id") or sample.get("audio_path") or ""
                audio_path = resolve_audio_path(args.mmau_root, audio_rel)
                if not os.path.exists(audio_path):
                    logging.warning(f"Missing audio: {audio_path}")
                    skipped += 1
                    continue

                # Get question and choices (with language preference)
                question = (pick_field(sample, "question", args.lang) or "").strip()
                choices = pick_field(sample, "choices", args.lang) or []
                if not isinstance(choices, list) or len(choices) == 0:
                    skipped += 1
                    continue

                # Get ground truth answer
                gt_answer = pick_field(sample, "answer", args.lang)

                # Build messages and generate
                messages, label_map = build_messages(audio_path, question, [str(c) for c in choices])
                
                try:
                    outputs = model.generate(
                        messages=messages, 
                        do_sample=args.temperature > 0, 
                        temperature=args.temperature, 
                        max_new_tokens=args.max_new_tokens
                    )
                except RuntimeError as e:
                    if "expanded size" in str(e) and "must match the existing size" in str(e):
                        logging.error(f"Tensor dimension mismatch in sample {sample.get('id', 'NA')}: {e}")
                        logging.error(f"This is likely due to audio/text embedding size mismatch.")
                        logging.error(f"Audio path: {audio_path}")
                        logging.error(f"Question length: {len(question)} chars")
                        skipped += 1
                        continue
                    else:
                        raise e
                except AttributeError as e:
                    if "has no attribute 'model'" in str(e):
                        logging.error(f"LLM model structure issue in sample {sample.get('id', 'NA')}: {e}")
                        logging.error(f"This may be due to LLM model type incompatibility.")
                        logging.error(f"Different models have different architectures:")
                        logging.error(f"  - Llama models: use .model.embed_tokens")
                        logging.error(f"  - GPT models: use .transformer.wte")
                        logging.error(f"  - T5 models: use .encoder.embed_tokens")
                        skipped += 1
                        continue
                    else:
                        raise e

                # Extract and map answer
                raw = extract_text_from_outputs(outputs)
                letter = extract_answer_letter(raw, label_map)
                mapped = map_letter_to_choice(letter, label_map)

                # Store prediction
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
                    "model_config": {
                        "indic_whisper": args.indic_whisper_path,
                        "qformer": args.qformer_path or "fresh_init",
                        "llm": args.llm_model_id,
                        "torch_dtype": args.torch_dtype,
                    },
                    **({"sub-category": sample["sub-category"]} if "sub-category" in sample else {})
                })
                processed += 1

                # Print examples for debugging
                if processed <= args.print_first:
                    logging.info(
                        f"Sample {processed}:\n"
                        f"  Q: {question}\n"
                        f"  Choices: {choices}\n"
                        f"  Letter: {letter} -> {mapped}\n"
                        f"  GT: {gt_answer if gt_answer is not None else sample.get('answer','')}\n"
                        f"  Raw: {raw}\n"
                    )

            except Exception as e:
                logging.error(f"Error processing sample {sample.get('id', 'NA')}: {e}")
                skipped += 1

    # Save predictions
    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    logging.info(f"Inference complete. Processed={processed}, Skipped={skipped}")
    print(f"✅ Saved {len(predictions)} predictions to {out_path}")
    
    if len(predictions) > 0:
        print(f"\n📊 Summary:")
        print(f"  Total samples: {len(dataset)}")
        print(f"  Processed: {processed}")
        print(f"  Skipped: {skipped}")
        print(f"  Success rate: {processed/len(dataset)*100:.1f}%")
        
        # Show model configuration used
        sample_config = predictions[0]["model_config"]
        print(f"\n🔧 Model Configuration:")
        print(f"  Indic Whisper: {sample_config['indic_whisper']}")
        print(f"  Q-Former: {sample_config['qformer']}")
        print(f"  LLM: {sample_config['llm']}")
        print(f"  Precision: {sample_config['torch_dtype']}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
