#!/usr/bin/env python3
"""
Extract prompts from DeSTA AQA5M dataset and create prompt pools.
This script parses all audio and speech JSONL files and extracts unique prompts.
"""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import argparse
from tqdm import tqdm

DEFAULT_DATA_ROOT = os.environ.get("MTP1_DATA_ROOT", "")
DEFAULT_REPO_ROOT = os.environ.get("MTP1_ROOT", str(Path(__file__).resolve().parents[2]))
DEFAULT_PROMPT_DATA_DIR = os.path.join(DEFAULT_DATA_ROOT, "DeSTA2Audio", "desta_aqa5m") if DEFAULT_DATA_ROOT else ""
DEFAULT_PROMPT_OUTPUT_DIR = os.environ.get(
    "PROMPT_POOL_OUTPUT",
    os.path.join(DEFAULT_REPO_ROOT, "outputs", "prompt_pools"),
)

def is_audio_dataset(dataset_name):
    """Determine if a dataset is primarily audio (environmental/music) vs speech"""
    dataset_lower = dataset_name.lower()
    
    # Explicitly audio/environmental sound datasets from DeSTA documentation
    audio_datasets = {
        'audioset', 'audiocaps', 'wavcaps', 'clotho', 'vocalsound', 
        'esc50', 'fsd50k', 'nsynth', 'opensinger', 'fma', 'gtzan', 
        'mridangam'
    }
    
    # Speech-based datasets from DeSTA documentation
    speech_datasets = {
        'iemocap', 'dailytalk', 'globe', 'vctk-corpus', 'meld', 'prompttts',
        'expresso', 'accentdb', 'voxceleb1', 'anispeech', 'msp-improv',
        'fair-speech', 'crema-d', 'cafe', 'emovo', 'speech accent archive',
        'emns', 'kespeech', 'esd', 'librispeech-c', 'l2arctic', 
        'commonvoice', 'emov-db', 'libritts-r', 'dusha', 'msp-podcast',
        'alimeeting', 'cszs', 'ntuml2021', 'speech command', 'libricount',
        'voxlingual', 'asvspoof', 'biic-podcast', 'codecfake', 'paraspeechcaps',
        'vctk+musan', 'dynamic-superb-train-noise-reverb', 'thmint-qi'
    }
    
    # Direct matches
    if dataset_lower in audio_datasets:
        return True
    elif dataset_lower in speech_datasets:
        return False
    
    # Partial matching for unknown datasets
    audio_keywords = ['audio', 'sound', 'music', 'song', 'environmental', 'caps', 'clotho']
    speech_keywords = ['speech', 'voice', 'speak', 'talk', 'conversation', 'vctk', 'libri', 'common']
    
    audio_score = sum(1 for keyword in audio_keywords if keyword in dataset_lower)
    speech_score = sum(1 for keyword in speech_keywords if keyword in dataset_lower)
    
    if audio_score > speech_score:
        return True
    elif speech_score > audio_score:
        return False
    
    # Default to speech if uncertain
    return False

def categorize_prompts_by_dataset(prompts, datasets_info):
    """Categorize prompts as audio or speech based on their dataset source"""
    audio_prompts = []
    speech_prompts = []
    
    # If we don't have dataset info, return all as speech (conservative)
    if not datasets_info:
        return prompts, []  # all speech, no audio
    
    print("\nCategorizing datasets:")
    for dataset, count in sorted(datasets_info.items(), key=lambda x: x[1], reverse=True):
        category = "AUDIO" if is_audio_dataset(dataset) else "SPEECH"
        print(f"  {dataset:30} → {category:6} ({count} samples)")
    
    return prompts, []  # For now, return as-is since we process by filename

def parse_jsonl_file(file_path, max_lines=None):
    """Parse a JSONL file and extract prompts"""
    prompts = []
    datasets = defaultdict(int)  # Track which datasets prompts come from
    
    print(f"Processing {file_path.name}...")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(tqdm(f, desc=f"Reading {file_path.name}")):
                if max_lines and line_num >= max_lines:
                    break
                    
                line = line.strip()
                if not line:
                    continue
                    
                try:
                    entry = json.loads(line)
                    
                    # Extract prompt if it exists
                    prompt = entry.get('prompt', '').strip()
                    if prompt:
                        prompts.append(prompt)
                        
                        # Track dataset source
                        dataset = entry.get('dataset', 'unknown')
                        datasets[dataset] += 1
                        
                except json.JSONDecodeError as e:
                    if line_num < 10:  # Only show first 10 errors to avoid spam
                        print(f"Error parsing line {line_num + 1} in {file_path.name}: {e}")
                    continue
                    
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return [], {}
        
    return prompts, dict(datasets)

def extract_all_prompts(data_dir, file_pattern, max_lines_per_file=None):
    """Extract prompts from all files matching the pattern"""
    data_path = Path(data_dir)
    
    if not data_path.exists():
        print(f"Directory {data_dir} does not exist!")
        return [], {}
        
    # Find all matching files
    pattern_files = list(data_path.glob(file_pattern))
    if not pattern_files:
        # Try alternative patterns if first doesn't work
        alt_patterns = ["*.jsonl", f"**/{file_pattern}", f"**/*{file_pattern.split('.')[-2]}*.jsonl"]
        for alt_pattern in alt_patterns:
            pattern_files = list(data_path.glob(alt_pattern))
            if pattern_files:
                print(f"Found files using alternative pattern: {alt_pattern}")
                break
    
    if not pattern_files:
        print(f"No files found matching pattern {file_pattern} in {data_dir}")
        print(f"Available files in directory:")
        for f in data_path.glob("*"):
            if f.is_file():
                print(f"  - {f.name}")
        return [], {}
        
    print(f"Found {len(pattern_files)} files matching pattern {file_pattern}")
    for f in sorted(pattern_files):
        print(f"  - {f.name}")
    
    all_prompts = []
    all_datasets = defaultdict(int)
    
    for file_path in sorted(pattern_files):
        prompts, datasets = parse_jsonl_file(file_path, max_lines_per_file)
        all_prompts.extend(prompts)
        
        # Merge dataset counts
        for dataset, count in datasets.items():
            all_datasets[dataset] += count
            
        print(f"  → {len(prompts)} prompts found")
    
    return all_prompts, dict(all_datasets)

def analyze_prompts(prompts, title="Prompts"):
    """Analyze and display prompt statistics"""
    if not prompts:
        print(f"No {title.lower()} found!")
        return {}
    
    print(f"\n=== {title} Analysis ===")
    print(f"Total prompts: {len(prompts)}")
    
    # Count unique prompts
    prompt_counter = Counter(prompts)
    unique_prompts = len(prompt_counter)
    
    print(f"Unique prompts: {unique_prompts}")
    print(f"Average length: {sum(len(p) for p in prompts) / len(prompts):.1f} characters")
    
    # Show most common prompts
    print(f"\nTop 10 most common prompts:")
    for i, (prompt, count) in enumerate(prompt_counter.most_common(10)):
        preview = prompt[:100] + "..." if len(prompt) > 100 else prompt
        print(f"  {i+1:2d}. ({count:4d}x) {preview}")
    
    # Language analysis (basic)
    languages = defaultdict(int)
    for prompt in prompts:
        if any(ord(char) > 127 for char in prompt):  # Contains non-ASCII
            # Try to detect language by common patterns
            if any(char in '中文汉字' for char in prompt):
                languages['Chinese'] += 1
            elif any(char in 'áéíóúñü' for char in prompt):
                languages['Spanish'] += 1
            elif any(char in 'àéèùç' for char in prompt):
                languages['French'] += 1
            elif any(char in 'ß' for char in prompt):
                languages['German'] += 1
            elif any(char in 'अआइई' for char in prompt):
                languages['Hindi'] += 1
            elif any(char in 'ابتث' for char in prompt):
                languages['Arabic'] += 1
            else:
                languages['Other_Non_English'] += 1
        else:
            languages['English'] += 1
    
    print(f"\nLanguage distribution:")
    for lang, count in sorted(languages.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / len(prompts)) * 100
        print(f"  {lang}: {count} ({percentage:.1f}%)")
    
    return dict(prompt_counter)

def save_prompt_pool(prompts, output_file, title="Prompts"):
    """Save unique prompts to a file"""
    if not prompts:
        print(f"No {title.lower()} to save!")
        return
        
    # Get unique prompts, preserving order of first occurrence
    seen = set()
    unique_prompts = []
    for prompt in prompts:
        if prompt not in seen:
            seen.add(prompt)
            unique_prompts.append(prompt)
    
    # Sort by length and then alphabetically for consistency
    unique_prompts.sort(key=lambda x: (len(x), x.lower()))
    
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save as JSONL for easy loading
    with open(output_path, 'w', encoding='utf-8') as f:
        for prompt in unique_prompts:
            entry = {
                "prompt": prompt,
                "length": len(prompt),
                "word_count": len(prompt.split())
            }
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    # Also save as plain text for easy viewing
    txt_path = output_path.with_suffix('.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"# {title} Pool ({len(unique_prompts)} unique prompts)\n\n")
        for i, prompt in enumerate(unique_prompts, 1):
            f.write(f"{i:4d}. {prompt}\n")
    
    print(f"✓ Saved {len(unique_prompts)} unique prompts to:")
    print(f"  - {output_path} (JSONL format)")
    print(f"  - {txt_path} (Text format)")

def main():
    parser = argparse.ArgumentParser(description="Extract prompts from DeSTA AQA5M dataset")
    parser.add_argument("data_dir", nargs="?", default=DEFAULT_PROMPT_DATA_DIR,
                       help="Directory containing JSONL files")
    parser.add_argument("--output-dir", default=DEFAULT_PROMPT_OUTPUT_DIR,
                       help="Output directory for prompt pool files")
    parser.add_argument("--max-lines", type=int, default=None,
                       help="Maximum lines to process per file (for testing)")
    parser.add_argument("--sample", action="store_true",
                       help="Process only first 1000 lines per file for quick testing")
    
    args = parser.parse_args()

    if not args.data_dir:
        parser.error("Provide data_dir or set MTP1_DATA_ROOT.")
    
    if args.sample:
        args.max_lines = 1000
        print("🔬 Sample mode: Processing first 1000 lines per file")
    
    print(f"📂 Data directory: {args.data_dir}")
    print(f"📁 Output directory: {args.output_dir}")
    
    # Extract audio prompts
    print("\n" + "="*60)
    print("🎵 EXTRACTING AUDIO PROMPTS")
    print("="*60)
    
    audio_prompts, audio_datasets = extract_all_prompts(
        args.data_dir, "audio.*.jsonl", args.max_lines
    )
    
    if audio_datasets:
        print(f"\nAudio dataset sources:")
        for dataset, count in sorted(audio_datasets.items(), key=lambda x: x[1], reverse=True):
            print(f"  {dataset}: {count} samples")
    
    audio_prompt_counter = analyze_prompts(audio_prompts, "Audio Prompts")
    
    # Extract speech prompts  
    print("\n" + "="*60)
    print("🗣️  EXTRACTING SPEECH PROMPTS")
    print("="*60)
    
    speech_prompts, speech_datasets = extract_all_prompts(
        args.data_dir, "speech.*.jsonl", args.max_lines
    )
    
    if speech_datasets:
        print(f"\nSpeech dataset sources:")
        for dataset, count in sorted(speech_datasets.items(), key=lambda x: x[1], reverse=True):
            print(f"  {dataset}: {count} samples")
    
    speech_prompt_counter = analyze_prompts(speech_prompts, "Speech Prompts")
    
    # Save prompt pools
    print("\n" + "="*60)
    print("💾 SAVING PROMPT POOLS")
    print("="*60)
    
    output_dir = Path(args.output_dir)
    
    save_prompt_pool(
        audio_prompts, 
        output_dir / "audio_prompts.jsonl",
        "Audio Prompts"
    )
    
    save_prompt_pool(
        speech_prompts,
        output_dir / "speech_prompts.jsonl", 
        "Speech Prompts"
    )
    
    # Create combined analysis
    print(f"\n📊 Combined Analysis:")
    all_prompts = audio_prompts + speech_prompts
    if all_prompts:
        combined_counter = Counter(all_prompts)
        unique_combined = len(combined_counter)
        
        print(f"Total prompts (audio + speech): {len(all_prompts)}")
        print(f"Unique prompts (combined): {unique_combined}")
        
        # Find overlapping prompts
        audio_set = set(audio_prompts)
        speech_set = set(speech_prompts)
        overlap = audio_set & speech_set
        
        if overlap:
            print(f"Overlapping prompts: {len(overlap)}")
            print("Sample overlapping prompts:")
            for i, prompt in enumerate(sorted(overlap)[:5]):
                preview = prompt[:80] + "..." if len(prompt) > 80 else prompt
                print(f"  {i+1}. {preview}")
        else:
            print("No overlapping prompts between audio and speech")
        
        # Save combined unique prompts
        save_prompt_pool(
            all_prompts,
            output_dir / "combined_prompts.jsonl",
            "Combined Prompts"
        )
    
    print(f"\n✅ Prompt extraction completed!")
    print(f"📁 Results saved in: {output_dir}")

if __name__ == "__main__":
    main()
