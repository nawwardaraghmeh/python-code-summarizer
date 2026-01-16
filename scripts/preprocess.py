import json
import re
import os
import argparse

def clean_text(text):
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text

def prepare_tiny_data(input_file, output_dir, limit=50000):
    # ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    processed_data = []
    if not os.path.exists(input_file):
        print(f"Error: Input file {input_file} not found.")
        return

    with open(input_file, 'r') as f:
        for i, line in enumerate(f):
            if i >= limit: break
            try:
                item = json.loads(line)
                code = item.get('code')
                summary = item.get('summary')
                
                if code and summary:
                    processed_data.append({
                        "code": clean_text(str(code)), 
                        "summary": clean_text(str(summary))
                    })
            except json.JSONDecodeError:
                continue
            
    output_file = os.path.join(output_dir, 'tiny_train.json')
    with open(output_file, 'w') as f:
        json.dump(processed_data, f, indent=4)
    print(f"Saved {len(processed_data)} pairs to {output_file}")

if __name__ == "__main__":
    # get current script directory to find data folder
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DEFAULT_DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), 'data')

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, help="Path to raw jsonl file")
    parser.add_argument("--output", type=str, default=DEFAULT_DATA_DIR, help="Directory to save processed data")
    args = parser.parse_args()
    
    if args.input:
        prepare_tiny_data(args.input, args.output)
    else:
        print("Usage: python preprocess.py --input path/to/raw_data.jsonl")