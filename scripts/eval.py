import sys
import os
import torch
import json
import subprocess
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# detect the project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from scripts.inference import predict 

def run_eval():
    val_file_path = os.path.join(PROJECT_ROOT, 'data', 'tiny_val.json')
    
    if not os.path.exists(val_file_path):
        print(f"Error: Could not find {val_file_path}")
        return

    # json loading
    with open(val_file_path, 'r', encoding='utf-8') as f:
        val_data = json.load(f)
    
    print(f"Successfully loaded {len(val_data)} validation samples.")
    
    bleu_scores = []
    rouge1_scores = []
    rougeL_scores = []
    
    # initialize ROUGE scorer
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    
    # test on first 500 samples for efficiency
    eval_limit = 500
    active_data = val_data[:eval_limit]
        
    chencherry = SmoothingFunction()
    
    for i, item in enumerate(active_data):
        reference_str = item['summary']
        reference_tokens = reference_str.split()
        
        # generate prediction using our trained model
        candidate_str = predict(item['code'], beam_size=3)
        candidate_tokens = candidate_str.split()
        
        # 1. calculate BLEU-4 score
        b_score = sentence_bleu([reference_tokens], candidate_tokens, smoothing_function=chencherry.method1)
        bleu_scores.append(b_score)

        # 2. calculate ROUGE scores
        r_scores = scorer.score(reference_str, candidate_str)
        rouge1_scores.append(r_scores['rouge1'].fmeasure)
        rougeL_scores.append(r_scores['rougeL'].fmeasure)

    # averages
    avg_bleu = (sum(bleu_scores) / len(bleu_scores)) * 100
    avg_rouge1 = (sum(rouge1_scores) / len(rouge1_scores)) * 100
    avg_rougeL = (sum(rougeL_scores) / len(rougeL_scores)) * 100
    
    print(f"Average BLEU Score:  {avg_bleu:.2f}")
    print(f"Average ROUGE-1:    {avg_rouge1:.2f}")
    print(f"Average ROUGE-L:    {avg_rougeL:.2f}")

if __name__ == "__main__":
    run_eval()