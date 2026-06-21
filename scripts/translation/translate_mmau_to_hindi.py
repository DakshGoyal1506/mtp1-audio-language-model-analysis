#!/usr/bin/env python3
"""
Translate MMAU JSON dataset to Hindi using various translation models.
This script adds Hindi translations with *_hi fields while preserving all original data.
Supports Hunyuan-MT, Sarvam, and other causal LM-based translation models.
"""

import argparse
import json
import os
import re
import time
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_device(device_str: str) -> str:
    """Parse device string and validate."""
    d = device_str.strip().lower()
    if d == "cpu":
        return "cpu"
    if d.startswith("cuda"):
        return d if ":" in d else "cuda:0"
    return "cpu"


def build_translation_model(model_name: str, device: str):
    """Load translation model and tokenizer."""
    print(f"Loading translation model: {model_name}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Load model with specific device mapping
    if device.startswith("cuda"):
        # Extract GPU number from device string (e.g., cuda:2 -> 2)
        gpu_id = int(device.split(':')[1]) if ':' in device else 0
        print(f"Loading model on GPU {gpu_id}")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            device_map={f"": gpu_id},  # Force model to specific GPU
            torch_dtype=torch.float16  # Use half precision to save memory
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.to(device)
    
    print(f"Model loaded on device: {device}")
    return tokenizer, model


def translate_text_generic(
    text: str, 
    tokenizer, 
    model, 
    tgt_lang: str = "Hindi",
    max_new_tokens: int = 512,
    temperature: float = 0.01,
    model_type: str = "hunyuan"
) -> str:
    """Translate a single text using generic translation model."""
    if not text or not text.strip():
        return text
    
    # Different prompt formats for different models
    if model_type.lower() == "hunyuan":
        # Hunyuan format: Direct translation instruction
        messages = [
            {"role": "user", "content": f"Translate the following segment into {tgt_lang}, without additional explanation.\n\n{text.strip()}"}
        ]
    else:
        # Default/Sarvam format: System + user message
        messages = [
            {"role": "system", "content": f"Translate the text below to {tgt_lang}."},
            {"role": "user", "content": text.strip()}
        ]

    # Apply chat template to structure the conversation
    try:
        tokenized_chat = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_tensors="pt"
        )
    except:
        # Fallback for models that don't support the above format
        formatted_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        tokenized_chat = tokenizer([formatted_text], return_tensors="pt")

    # Move to model device
    tokenized_chat = tokenized_chat.to(model.device)

    # Generate the output
    with torch.no_grad():
        outputs = model.generate(
            tokenized_chat,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            num_return_sequences=1,
            pad_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id else tokenizer.pad_token_id
        )
    
    # Decode the full output
    output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the translation part (after the prompt)
    if model_type.lower() == "hunyuan":
        # For Hunyuan, find the translation after the user prompt
        user_content = f"Translate the following segment into {tgt_lang}, without additional explanation.\n\n{text.strip()}"
        if user_content in output_text:
            translation = output_text.split(user_content, 1)[-1].strip()
        else:
            # Fallback: try to extract after input text
            if text.strip() in output_text:
                translation = output_text.split(text.strip(), 1)[-1].strip()
            else:
                translation = output_text.strip()
    else:
        # For other models, extract after the input
        input_text = tokenizer.decode(tokenized_chat[0], skip_special_tokens=True)
        if input_text in output_text:
            translation = output_text.replace(input_text, "").strip()
        else:
            translation = output_text.strip()
    
    return translation


def batch_translate_generic(
    texts: List[str],
    tokenizer,
    model,
    tgt_lang: str = "Hindi",
    max_new_tokens: int = 512,
    temperature: float = 0.01,
    delay: float = 0.1,
    model_type: str = "hunyuan"
) -> List[str]:
    """Translate a batch of texts with optional delay between requests."""
    translations = []
    
    for i, text in enumerate(texts):
        if i > 0 and delay > 0:
            time.sleep(delay)  # Small delay to prevent overwhelming the model
            
        try:
            translation = translate_text_generic(
                text, tokenizer, model, tgt_lang, max_new_tokens, temperature, model_type
            )
            translations.append(translation)
        except Exception as e:
            print(f"Warning: Failed to translate text #{i}: {text[:50]}... Error: {e}")
            translations.append(text)  # Fallback to original text
            
    return translations


def try_map_answer_to_translated(
    ans: Any, choices_en: List[str], choices_hi: List[str]
) -> Any:
    """Map answer from English choices to Hindi choices by index/letter/content match."""
    try:
        if isinstance(ans, str):
            # Check if it's a letter (A, B, C, etc.)
            m = re.fullmatch(r"[A-Za-z]", ans.strip())
            if m:
                return m.group(0).upper()
            
            # Check if answer matches one of the English choices exactly
            for i, c in enumerate(choices_en):
                if str(c).strip().lower() == ans.strip().lower():
                    return choices_hi[i] if i < len(choices_hi) else ans
        
        # Check if it's a numeric index
        if isinstance(ans, int) or (isinstance(ans, str) and ans.strip().isdigit()):
            idx = int(ans)
            # 1-based indexing
            if 1 <= idx <= len(choices_hi):
                return choices_hi[idx - 1]
            # 0-based indexing
            if 0 <= idx < len(choices_hi):
                return choices_hi[idx]
    except Exception:
        pass
    
    return None


def translate_record(
    record: Dict[str, Any],
    tokenizer,
    model,
    tgt_lang: str = "Hindi",
    max_new_tokens: int = 512,
    temperature: float = 0.01,
    model_type: str = "hunyuan"
) -> Dict[str, Any]:
    """Translate a single MMAU record, adding Hindi fields."""
    
    # Create a copy to avoid modifying the original
    rec = record.copy()
    
    question = rec.get("question")
    choices = rec.get("choices")
    answer = rec.get("answer")
    
    # Skip if essential fields are missing
    if not isinstance(question, str) or not isinstance(choices, list) or len(choices) == 0:
        return rec
    
    # Prepare texts to translate
    texts_to_translate = [question] + [str(choice) for choice in choices]
    
    # Check if we need to translate the answer as well
    translate_answer = None
    if isinstance(answer, str):
        # If answer is not a letter/index and not exactly one of the English choices,
        # we will attempt to translate it too
        if not re.fullmatch(r"[A-Za-z]", answer.strip()) and not answer.strip().isdigit():
            if not any(str(c).strip().lower() == answer.strip().lower() for c in choices):
                translate_answer = answer
                texts_to_translate.append(answer)
    
    # Translate all texts
    try:
        translations = batch_translate_generic(
            texts_to_translate,
            tokenizer,
            model,
            tgt_lang=tgt_lang,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            model_type=model_type
        )
        
        # Extract translated components
        question_hi = translations[0]
        choices_hi = translations[1:1 + len(choices)]
        
        # Add Hindi fields
        rec["question_hi"] = question_hi
        rec["choices_hi"] = choices_hi
        
        # Handle answer translation
        mapped_answer = try_map_answer_to_translated(answer, choices, choices_hi)
        if mapped_answer is not None:
            rec["answer_hi"] = mapped_answer
        elif translate_answer is not None and len(translations) > len(choices) + 1:
            rec["answer_hi"] = translations[-1]  # Last translation is the answer
        else:
            rec["answer_hi"] = answer  # Keep original if no mapping found
            
    except Exception as e:
        print(f"Error translating record {rec.get('id', 'unknown')}: {e}")
        # Add empty Hindi fields as fallback
        rec["question_hi"] = question
        rec["choices_hi"] = choices
        rec["answer_hi"] = answer
    
    return rec


def main():
    parser = argparse.ArgumentParser(
        description="Translate MMAU JSON to Hindi using various translation models, adding *_hi fields."
    )
    parser.add_argument("--input", required=True, help="Path to input JSON file")
    parser.add_argument("--output", required=True, help="Path to output JSON file")
    parser.add_argument("--model-name", default="tencent/Hunyuan-MT-7B", help="Translation model name")
    parser.add_argument("--model-type", default="hunyuan", choices=["hunyuan", "sarvam", "generic"], help="Model type for prompt formatting")
    parser.add_argument("--device", default=os.environ.get("TRANSLATION_DEVICE", "cuda"), help="Device to run model on (cpu, cuda, cuda:0, etc.)")
    parser.add_argument("--target-lang", default="Hindi", help="Target language for translation")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Max new tokens for generation")
    parser.add_argument("--temperature", type=float, default=0.01, help="Temperature for generation")
    parser.add_argument("--max-records", type=int, default=0, help="Limit records for testing (0=all)")
    parser.add_argument("--delay", type=float, default=0, help="Delay between translations (seconds)")
    
    args = parser.parse_args()
    
    # Validate device
    device = parse_device(args.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"
    
    # Load model
    try:
        tokenizer, model = build_translation_model(args.model_name, device)
    except Exception as e:
        print(f"Failed to load model {args.model_name}: {e}")
        return 1
    
    # Load input data
    print(f"Loading data from {args.input}")
    try:
        with open(args.input, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Failed to load input file: {e}")
        return 1
        
    if not isinstance(data, list):
        print("Error: Input JSON must be a list of records")
        return 1
    
    print(f"Loaded {len(data)} records")
    
    # Determine how many records to process
    limit = args.max_records if args.max_records and args.max_records > 0 else len(data)
    limit = min(limit, len(data))
    
    print(f"Processing {limit} records")
    
    # Process records
    translated_records = []
    
    for i in range(limit):
        record = data[i]
        
        print(f"Translating record {i+1}/{limit}: {record.get('id', 'unknown')}")
        
        translated_record = translate_record(
            record,
            tokenizer,
            model,
            tgt_lang=args.target_lang,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            model_type=args.model_type
        )
        
        translated_records.append(translated_record)
        
        # Progress update
        if (i + 1) % 10 == 0:
            print(f"Completed {i+1}/{limit} records")
    
    # Add any remaining untranslated records if we limited processing
    if limit < len(data):
        print(f"Adding {len(data) - limit} untranslated records")
        translated_records.extend(data[limit:])
    
    # Save output
    output_dir = os.path.dirname(os.path.abspath(args.output))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    print(f"Saving translated dataset to {args.output}")
    try:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(translated_records, f, ensure_ascii=False, indent=2)
        print(f"Successfully saved {len(translated_records)} records")
    except Exception as e:
        print(f"Failed to save output file: {e}")
        return 1
    
    print("Translation completed successfully!")
    return 0


if __name__ == "__main__":
    exit(main())
