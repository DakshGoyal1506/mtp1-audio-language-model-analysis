#!/usr/bin/env python3
"""
Conversion script to fix existing predictions_MMAR.json file by:
1. Changing 'model_output' to 'model_prediction' 
2. Adding missing 'modality' field from MMAR-meta.json
3. Ensuring all other required fields are present
"""

import argparse
import json
import logging
import sys
from typing import Dict, Any


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S',
    )


def load_metadata(meta_file: str) -> Dict[str, Dict[str, Any]]:
    """Load MMAR metadata and create ID-based lookup dictionary."""
    logging.info(f"Loading metadata from: {meta_file}")
    
    with open(meta_file, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    # Create lookup dictionary by ID
    meta_dict = {}
    for item in metadata:
        if 'id' in item:
            meta_dict[item['id']] = item
    
    logging.info(f"Loaded metadata for {len(meta_dict)} samples")
    return meta_dict


def convert_predictions(predictions_file: str, metadata_dict: Dict[str, Dict[str, Any]], output_file: str):
    """Convert predictions file to match evaluation script expectations."""
    logging.info(f"Loading predictions from: {predictions_file}")
    
    with open(predictions_file, 'r', encoding='utf-8') as f:
        predictions = json.load(f)
    
    logging.info(f"Converting {len(predictions)} predictions")
    
    converted = []
    missing_meta_count = 0
    
    for pred in predictions:
        # Create new prediction dict
        new_pred = {}
        
        # Get ID for metadata lookup
        sample_id = pred.get('id', '')
        
        # Copy basic fields
        new_pred['id'] = sample_id
        new_pred['question'] = pred.get('question', '')
        new_pred['answer'] = pred.get('answer', '')
        new_pred['choices'] = pred.get('choices', [])
        new_pred['audio_path'] = pred.get('audio_path', '')
        
        # Convert model_output to model_prediction
        new_pred['model_prediction'] = pred.get('model_output', pred.get('model_prediction', ''))
        
        # Keep additional model output info
        if 'model_output_letter' in pred:
            new_pred['model_output_letter'] = pred['model_output_letter']
        if 'raw_output' in pred:
            new_pred['raw_output'] = pred['raw_output']
        
        # Try to get metadata for this sample
        if sample_id in metadata_dict:
            meta = metadata_dict[sample_id]
            
            # Add/override fields from metadata
            new_pred['modality'] = meta.get('modality', 'unknown')
            new_pred['category'] = meta.get('category', 'unknown')
            new_pred['sub-category'] = meta.get('sub-category', '')
            
            # Copy other metadata fields if not already present
            for field in ['task', 'difficulty', 'language', 'source']:
                if field in meta:
                    new_pred[field] = meta[field]
                elif field in pred:
                    new_pred[field] = pred[field]
        else:
            missing_meta_count += 1
            logging.warning(f"No metadata found for ID: {sample_id}")
            
            # Use existing values or defaults
            new_pred['modality'] = pred.get('modality', 'unknown')
            new_pred['category'] = pred.get('category', 'unknown')
            new_pred['sub-category'] = pred.get('sub-category', '')
            
            # Copy other fields from prediction
            for field in ['task', 'difficulty']:
                if field in pred:
                    new_pred[field] = pred[field]
        
        converted.append(new_pred)
    
    # Save converted predictions
    logging.info(f"Saving converted predictions to: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(converted, f, indent=2, ensure_ascii=False)
    
    logging.info(f"Conversion complete! Processed {len(converted)} predictions")
    if missing_meta_count > 0:
        logging.warning(f"Missing metadata for {missing_meta_count} samples")


def main():
    parser = argparse.ArgumentParser(description="Convert predictions file to match evaluation script format")
    parser.add_argument("--predictions", required=True, help="Path to predictions_MMAR.json file")
    parser.add_argument("--metadata", required=True, help="Path to MMAR-meta.json file")
    parser.add_argument("--output", default="predictions_MMAR_converted.json", help="Output file path")
    
    args = parser.parse_args()
    
    setup_logging()
    
    try:
        # Load metadata
        metadata_dict = load_metadata(args.metadata)
        
        # Convert predictions
        convert_predictions(args.predictions, metadata_dict, args.output)
        
        print(f"\nConversion successful!")
        print(f"Converted file saved as: {args.output}")
        print(f"You can now run evaluation with:")
        print(f"python scripts/evaluation/mmar_official_evaluation.py --input {args.output}")
        
    except Exception as e:
        logging.error(f"Conversion failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
