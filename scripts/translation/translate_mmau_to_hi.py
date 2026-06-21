import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Tuple

# Optional import guard: only needed when running the translator
try:
    import google.generativeai as genai  # type: ignore
except Exception:  # pragma: no cover
    genai = None


# --------------------------- Rate limiting utils ---------------------------
class RateLimiter:
    def __init__(self, rpm: int, tpm: int):
        self.rpm = max(1, int(rpm))
        self.tpm = max(1, int(tpm))
        self.window_start = time.monotonic()
        self.req_in_window = 0
        self.tok_in_window = 0
        self.window_seconds = 60.0

    def _maybe_reset_window(self):
        now = time.monotonic()
        elapsed = now - self.window_start
        if elapsed >= self.window_seconds:
            # Reset the minute window
            self.window_start = now
            self.req_in_window = 0
            self.tok_in_window = 0

    def acquire(self, est_tokens: int = 0):
        # Ensure we don't exceed RPM/TPM in the current minute window
        while True:
            self._maybe_reset_window()
            if self.req_in_window < self.rpm and (self.tok_in_window + est_tokens) <= self.tpm:
                self.req_in_window += 1
                self.tok_in_window += max(0, est_tokens)
                return
            # Need to sleep until the window resets
            now = time.monotonic()
            sleep_for = max(0.0, (self.window_start + self.window_seconds) - now)
            # Add a small jitter to avoid thundering herd
            time.sleep(sleep_for + 0.1)


def estimate_tokens_from_text(text: str) -> int:
    # Rough heuristic: ~4 chars per token
    return max(1, int(len(text) / 4))


def estimate_record_tokens(question: str, choices: List[str], answer: Any, output_tokens: int = 256) -> int:
    # Estimate tokens for prompt + expected output
    payload = {
        "question": question,
        "choices": choices,
        "answer": answer,
    }
    j = json.dumps(payload, ensure_ascii=False)
    base = estimate_tokens_from_text(j)
    # Add instruction/system overhead (~150 tokens)
    overhead = 150
    return base + overhead + int(output_tokens)


# --------------------------------------------------------------------------

def require_genai():
    if genai is None:
        raise RuntimeError(
            "google-generativeai is not installed. Install with: pip install google-generativeai"
        )


def configure_client(api_key: str, model_id: str):
    require_genai()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Set env var GEMINI_API_KEY or pass --api-key.")
    assert genai is not None  # for type checkers
    genai.configure(api_key=api_key)  # type: ignore[attr-defined]
    return genai.GenerativeModel(model_id)  # type: ignore[attr-defined]


def strip_code_fences(text: str) -> str:
    # Remove common markdown code-fence wrappers
    text = text.strip()
    if text.startswith("```"):
        # keep last fenced block if multiple
        blocks = re.findall(r"```[a-zA-Z0-9_-]*\n([\s\S]*?)\n```", text)
        if blocks:
            return blocks[-1].strip()
        return text.replace("```", "").strip()
    return text


def parse_json_strict(text: str) -> Dict[str, Any]:
    text = strip_code_fences(text)
    # Try to extract the first JSON object
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        text = m.group(0)
    return json.loads(text)


SYS_INSTR = (
    "You are a precise, professional EN->HI translator.\n"
    "- Preserve meaning, tone, and technical terms.\n"
    "- Do not transliterate common proper nouns unless widely used in Hindi.\n"
    "- For multiple-choice options, translate each option naturally.\n"
    "- Output JSON ONLY, no extra text.\n"
)


def build_prompt(question: str, choices: List[str], answer: Any) -> str:
    # Instruction to keep answer aligned with the translated choice when possible
    return (
        SYS_INSTR
        + "Translate the following fields from English to Hindi.\n\n"
        + json.dumps(
            {
                "question": question,
                "choices": choices,
                "answer": answer,
            },
            ensure_ascii=False,
        )
        + "\n\nReturn JSON with exactly these keys: question_hi (string), choices_hi (list of strings with same length and order), answer_hi (string or the original non-text indicator if not a string).\n"
        + "Rules for answer_hi: If the original answer exactly matches one of the original choices (case-insensitive), return the corresponding translated choice. If the original answer is a letter like 'A'...'Z' or a number index, keep the same letter/number. Otherwise, translate the answer literally."
    )


def translate_record(model, record: Dict[str, Any], retries: int = 3, delay: float = 1.5) -> Dict[str, Any]:
    q = record.get("question")
    choices = record.get("choices")
    ans = record.get("answer")

    # If any field is missing, just return record unchanged
    if not isinstance(q, str) or not isinstance(choices, list) or len(choices) == 0:
        return record

    # Build prompt and call model
    prompt = build_prompt(q, [str(c) for c in choices], ans)

    for attempt in range(retries):
        try:
            resp = model.generate_content(prompt)
            text = resp.text or ""
            data = parse_json_strict(text)

            question_hi = data.get("question_hi")
            choices_hi = data.get("choices_hi")
            answer_hi = data.get("answer_hi")

            if not isinstance(question_hi, str) or not isinstance(choices_hi, list) or len(choices_hi) != len(choices):
                raise ValueError("Model returned invalid structure for question_hi/choices_hi")

            # Minimal normalization
            record["question_hi"] = question_hi
            record["choices_hi"] = [str(c) for c in choices_hi]
            if answer_hi is not None:
                # Allow letter/number or string; store as-is
                record["answer_hi"] = answer_hi
            else:
                # Fallback: attempt to map
                record["answer_hi"] = try_map_answer_to_translated(ans, choices, record["choices_hi"]) or ans

            return record
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                # On final failure, log to stderr and pass through
                print(f"[translate] Failed to translate record id={record.get('id')} error={e}", file=sys.stderr)
                return record
            time.sleep(delay * (2**attempt))
    return record


def try_map_answer_to_translated(ans: Any, choices_en: List[str], choices_hi: List[str]) -> Any:
    # If answer matches one of choices_en, map to translated version in same index
    try:
        if isinstance(ans, str):
            # Letter mapping A..Z
            m = re.fullmatch(r"[A-Z]", ans.strip())
            if m:
                return ans  # keep letter
            # Find case-insensitive match within choices
            for i, c in enumerate(choices_en):
                if str(c).strip().lower() == ans.strip().lower():
                    return choices_hi[i]
        # If numeric (index)
        if isinstance(ans, int) or (isinstance(ans, str) and ans.strip().isdigit()):
            idx = int(ans)
            # try 1-based first
            if 1 <= idx <= len(choices_hi):
                return choices_hi[idx - 1]
            # try 0-based
            if 0 <= idx < len(choices_hi):
                return choices_hi[idx]
    except Exception:
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description="Translate MMAU JSON to Hindi using Gemini API, adding *_hi fields.")
    parser.add_argument("--input", required=True, help="Path to input JSON file")
    parser.add_argument("--output", required=True, help="Path to output JSON file")
    parser.add_argument(
        "--model-id",
        default=os.environ.get("GEMINI_MODEL_ID", "gemini-1.5-pro"),
        help="Gemini model id (default: gemini-1.5-pro).",
    )
    parser.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY"), help="Gemini API key")
    parser.add_argument("--max-records", type=int, default=0, help="Limit records for a quick run (0 = all)")
    parser.add_argument("--rpm", type=int, default=int(os.environ.get("GEMINI_RPM", 5)), help="Requests per minute throttle (default 5 for Gemini 2.5 Pro)")
    parser.add_argument("--tpm", type=int, default=int(os.environ.get("GEMINI_TPM", 250_000)), help="Tokens per minute throttle (default 250000 for Gemini 2.5 Pro)")
    parser.add_argument("--rpd", type=int, default=int(os.environ.get("GEMINI_RPD", 100)), help="Requests per day limit (used for warnings only)")
    parser.add_argument("--output-tokens", type=int, default=256, help="Estimated output tokens per request for TPM accounting")
    args = parser.parse_args()

    model = configure_client(args.api_key, args.model_id)

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of records")

    total_len = len(data)
    if total_len > args.rpd:
        print(
            f"[warn] Dataset size ({total_len}) exceeds daily request cap ({args.rpd}) for Gemini 2.5 Pro. "
            "You may need to split across days or use a model/tier with higher RPD.",
            file=sys.stderr,
        )

    limiter = RateLimiter(rpm=args.rpm, tpm=args.tpm)

    out: List[Dict[str, Any]] = []

    total = total_len
    limit = args.max_records if args.max_records and args.max_records > 0 else total

    for i, rec in enumerate(data):
        if i >= limit:
            out.extend(data[i:])
            break

        # Skip building a request for incomplete records (no rate cost)
        q = rec.get("question")
        choices = rec.get("choices")
        ans = rec.get("answer")
        if isinstance(q, str) and isinstance(choices, list) and len(choices) > 0:
            est_tokens = estimate_record_tokens(q, [str(c) for c in choices], ans, output_tokens=args.output_tokens)
            limiter.acquire(est_tokens)
            out.append(translate_record(model, rec))
        else:
            out.append(rec)

        if (i + 1) % 10 == 0:
            print(f"Translated {i+1}/{limit}")

    # Save output
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Saved translated dataset with Hindi fields to {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
