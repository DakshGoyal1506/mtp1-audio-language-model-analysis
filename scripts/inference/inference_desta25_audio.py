import argparse
import json
import os
import sys
from pathlib import Path
from tqdm import tqdm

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
DEFAULT_OUTPUT = os.path.join(DEFAULT_REPO_ROOT, "outputs", "inference_desta25_audio.json")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_path", type=str, default=DEFAULT_MMAU_JSON)
    parser.add_argument("--model_id", type=str, default="DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B")
    parser.add_argument("--data_root", type=str, default=DEFAULT_MMAU_ROOT)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_path", "-o", type=str, default=DEFAULT_OUTPUT)

    return parser.parse_args()

def main(args):
    if not args.input_path:
        raise ValueError("Provide --input_path or set MMAU_JSON.")
    if not args.data_root:
        raise ValueError("Provide --data_root or set MMAU_ROOT / MTP1_DATA_ROOT.")

    model = DeSTA25AudioModel.from_pretrained(args.model_id)
    model.to(args.device)
    model.eval()
            

    # load MMAU data
    with open(args.input_path, "r") as f:
        data = json.load(f)

    # inference
    results = []

    for item in tqdm(data):
        audio_path = os.path.join(
            args.data_root,
            item["audio_id"].replace("./", "", 1)
        )
        system_prompt = "Focus on the audio clips and instructions. Put your answer in the format \"The correct answer is: \"___\" \"."
        
        question = f"{item['question']} "
        question += "Choose from the following options: "
        # use "or" for last option
        for i, option in enumerate(item["choices"]):
            question += f"\"{option}\""
            if i == len(item["choices"]) - 2:
                question += " or "
            else:
                question += ", "
        
        question = question.rstrip(", ")
        
        messages = [
            {'role': 'system', 'content': system_prompt}, 
            {"role": "user", 
                "content": f"<|AUDIO|>\n\n{question}",
                "audios": [{"audio": audio_path}]
            }
        ]
        
        outputs = model.generate(messages=messages, max_new_tokens=512, do_sample=False)
        response = outputs.text[0]

        item["messages"] = messages
        item["model_output"] = response
        item["model_prediction"] = response.replace("The correct answer is: ", "").strip()

        results.append(item)

    # save results
    out_path = os.path.abspath(args.output_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    args = parse_args()
    main(args)
