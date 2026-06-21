import argparse
import json
import os
import re
from typing import Any, Dict, List

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor

def parse_device(device_str: str) -> str:
    d = device_str.strip().lower()
    if d == "cpu":
        return "cpu"
    if d.startswith("cuda"):
        return d if ":" in d else "cuda"
    return "cpu"


def pick_dtype(name: str, device: str):
    n = (name or "").lower()
    if device == "cpu":
        return torch.float32
    if n in ("fp16", "float16", "half"):
        return torch.float16
    if n in ("bf16", "bfloat16"):
        return torch.bfloat16
    if n in ("fp32", "float32"):
        return torch.float32
    return None


def build_model(
    model_id: str,
    device: str,
    dtype: str,
    use_flash_attn: bool,
    trust_remote_code: bool,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)

    # Fix pad token issue if pad_token is same as eos_token
    if tokenizer.pad_token is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
        # Use unk_token as pad_token if available, otherwise use eos_token but set it explicitly
        if tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.pad_token = tokenizer.eos_token
        print(f"Set pad_token to: {tokenizer.pad_token} (id: {tokenizer.pad_token_id})")

    # Prefer right padding for encoder-decoder models
    try:
        tokenizer.padding_side = "right"
    except Exception:
        pass

    torch_dtype = pick_dtype(dtype, device)

    # kwargs for from_pretrained (handle API differences across transformers versions)
    load_kwargs = dict(trust_remote_code=trust_remote_code)
    if use_flash_attn:
        # Only some models support this; it's ok if it's ignored
        load_kwargs["attn_implementation"] = "flash_attention_2"

    try:
        if torch_dtype is not None:
            load_kwargs["dtype"] = torch_dtype
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, **load_kwargs)
    except TypeError:
        # Older transformers expect torch_dtype
        load_kwargs.pop("dtype", None)
        if torch_dtype is not None:
            load_kwargs["torch_dtype"] = torch_dtype
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, **load_kwargs)

    model.to(device)
    model.eval()  # important for generation consistency

    ip = IndicProcessor(inference=True)
    return tokenizer, model, ip


def batch_iter(seq: List[str], size: int):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


# -------------------------
# Core translation
# -------------------------

def translate_texts(
    tokenizer,
    model,
    ip: IndicProcessor,
    texts: List[str],
    src_lang: str,
    tgt_lang: str,
    device: str,
    batch_size: int = 8,
    max_length: int = 256,
    num_beams: int = 5,
    use_kv_cache: bool = False,  # default OFF to avoid IndicTrans past_key_values bug
) -> List[str]:
    """
    use_kv_cache=False is the critical change:
    Some IndicTrans2 builds return a cache structure with inner Nones during generation
    which breaks model forward when past_key_values is not fully populated.
    Disabling KV cache avoids that path safely.
    """
    out: List[str] = []
    for chunk in batch_iter(texts, batch_size):
        pre = ip.preprocess_batch(chunk, src_lang=src_lang, tgt_lang=tgt_lang)
        inputs = tokenizer(
            pre,
            truncation=True,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            gen = model.generate(
                **inputs,
                # IMPORTANT: disable cache to avoid past_key_values None-shape bug
                use_cache=use_kv_cache,
                min_length=0,
                max_length=max_length,
                num_beams=max(1, int(num_beams)),
                num_return_sequences=1,
                early_stopping=True,
                # Explicitly set pad_token_id to avoid ambiguity
                pad_token_id=tokenizer.pad_token_id,
            )

        decoded = tokenizer.batch_decode(
            gen, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        post = ip.postprocess_batch(decoded, lang=tgt_lang)
        out.extend([str(x) for x in post])
    return out


def try_map_answer_to_translated(
    ans: Any, choices_en: List[str], choices_hi: List[str]
) -> Any:
    try:
        if isinstance(ans, str):
            m = re.fullmatch(r"[A-Za-z]", ans.strip())
            if m:
                return m.group(0).upper()
            for i, c in enumerate(choices_en):
                if str(c).strip().lower() == ans.strip().lower():
                    return choices_hi[i]
        if isinstance(ans, int) or (isinstance(ans, str) and ans.strip().isdigit()):
            idx = int(ans)
            if 1 <= idx <= len(choices_hi):
                return choices_hi[idx - 1]
            if 0 <= idx < len(choices_hi):
                return choices_hi[idx]
    except Exception:
        pass
    return None


def translate_record(
    tokenizer,
    model,
    ip: IndicProcessor,
    rec: Dict[str, Any],
    device: str,
    batch_size: int,
    max_length: int,
    num_beams: int,
    src_lang: str,
    tgt_lang: str,
    use_kv_cache: bool = False,
) -> Dict[str, Any]:
    q = rec.get("question")
    choices = rec.get("choices")
    ans = rec.get("answer")

    if not isinstance(q, str) or not isinstance(choices, list) or len(choices) == 0:
        return rec

    inputs: List[str] = [q] + [str(c) for c in choices]

    translate_answer = None
    if isinstance(ans, str):
        # If answer is not a letter/index and not exactly one of the English choices,
        # we will attempt to translate it too.
        if not re.fullmatch(r"[A-Za-z]", ans.strip()) and not ans.strip().isdigit():
            if not any(str(c).strip().lower() == ans.strip().lower() for c in choices):
                translate_answer = ans

    if translate_answer is not None:
        inputs.append(translate_answer)

    outputs = translate_texts(
        tokenizer,
        model,
        ip,
        inputs,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        num_beams=num_beams,
        use_kv_cache=use_kv_cache,  # <-- critical
    )

    q_hi = outputs[0]
    choices_hi = outputs[1 : 1 + len(choices)]

    rec["question_hi"] = q_hi
    rec["choices_hi"] = [str(x) for x in choices_hi]

    mapped = try_map_answer_to_translated(ans, choices, rec["choices_hi"])  # by index/letter/choice match
    if mapped is not None:
        rec["answer_hi"] = mapped
    elif translate_answer is not None and len(outputs) == len(inputs):
        rec["answer_hi"] = outputs[-1]
    else:
        rec["answer_hi"] = ans

    return rec


# -------------------------
# CLI
# -------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Translate MMAU JSON to Hindi using IndicTrans2 + Toolkit, adding *_hi fields."
    )
    ap.add_argument("--input", required=True, help="Path to input JSON file")
    ap.add_argument("--output", required=True, help="Path to output JSON file")
    ap.add_argument("--model-id", default="ai4bharat/indictrans2-en-indic-1B", help="HF model id")
    ap.add_argument("--device", default="cuda", help="cpu | cuda | cuda:0 ...")
    ap.add_argument("--dtype", default="fp16", help="fp16|bf16|fp32 (cpu forces fp32)")
    ap.add_argument("--batch-size", type=int, default=8, help="Batch size for generation")
    ap.add_argument("--max-length", type=int, default=256, help="Max generation length")
    ap.add_argument("--num-beams", type=int, default=5, help="Beam size (>=1)")
    ap.add_argument("--max-records", type=int, default=0, help="Limit records for quick runs (0=all)")
    ap.add_argument("--trust-remote-code", action="store_true", default=True, help="Enable trust_remote_code for the model")
    ap.add_argument(
        "--use-flash-attn",
        action="store_true",
        help="Set attn_implementation=flash_attention_2 (requires compatible model/build)",
    )
    ap.add_argument("--src-lang", default="eng_Latn", help="Source language tag for IndicTrans2")
    ap.add_argument("--tgt-lang", default="hin_Deva", help="Target language tag for IndicTrans2")
    ap.add_argument(
        "--use-kv-cache",
        action="store_true",
        default=False,
        help="Enable KV cache in generation. Default OFF to avoid IndicTrans past_key_values issues.",
    )
    args = ap.parse_args()

    device = parse_device(args.device)

    tokenizer, model, ip = build_model(
        model_id=args.model_id,
        device=device,
        dtype=args.dtype,
        use_flash_attn=args.use_flash_attn,
        trust_remote_code=args.trust_remote_code,
    )

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of records")

    out: List[Dict[str, Any]] = []
    limit = args.max_records if args.max_records and args.max_records > 0 else len(data)

    for i, rec in enumerate(data):
        if i >= limit:
            out.extend(data[i:])
            break

        out.append(
            translate_record(
                tokenizer,
                model,
                ip,
                rec,
                device=device,
                batch_size=args.batch_size,
                max_length=args.max_length,
                num_beams=args.num_beams,
                src_lang=args.src_lang,
                tgt_lang=args.tgt_lang,
                use_kv_cache=args.use_kv_cache,  # <-- critical
            )
        )

        if (i + 1) % 10 == 0:
            print(f"Translated {i+1}/{limit}")

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Saved translated dataset with Hindi fields to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
