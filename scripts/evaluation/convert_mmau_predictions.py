#!/usr/bin/env python3
"""
Convert predictions file to match evaluation script format
"""
import json
import argparse

def convert_predictions(input_file, output_file, mmau_test_file):
    """Convert predictions to evaluation format"""
    
    # Load existing predictions
    with open(input_file, 'r', encoding='utf-8') as f:
        predictions = json.load(f)
    
    # Load original MMAU test data to get missing fields
    with open(mmau_test_file, 'r', encoding='utf-8') as f:
        mmau_data = json.load(f)
    
    # Create lookup dictionary for original data
    mmau_lookup = {item['id']: item for item in mmau_data}
    
    # Convert each prediction
    converted_predictions = []
    for pred in predictions:
        # Get original data for this sample
        original = mmau_lookup.get(pred['id'], {})
        
        converted_pred = {
            "id": pred["id"],
            "question": pred["question"],
            "answer": pred["answer"],
            "model_prediction": pred.get("model_output", ""),  # Convert field name
            "task": original.get("task", "unknown"),  # Get from original data
            "difficulty": original.get("difficulty", "unknown"),  # Get from original data
            "category": pred["category"],
            "choices": pred["choices"]
        }
        
        # Add sub-category if present
        if "sub-category" in pred:
            converted_pred["sub-category"] = pred["sub-category"]
        elif "sub-category" in original:
            converted_pred["sub-category"] = original["sub-category"]
            
        converted_predictions.append(converted_pred)
    
    # Save converted predictions
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(converted_predictions, f, indent=2, ensure_ascii=False)
    
    print(f"Converted {len(converted_predictions)} predictions")
    print(f"Saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Convert predictions to evaluation format")
    parser.add_argument("--input", required=True, help="Input predictions JSON file")
    parser.add_argument("--output", required=True, help="Output converted JSON file") 
    parser.add_argument("--mmau-test", required=True, help="Original MMAU test JSON file")
    
    args = parser.parse_args()
    
    convert_predictions(args.input, args.output, args.mmau_test)

if __name__ == "__main__":
    main()
