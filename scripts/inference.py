import sys
import os
import torch
import json

# detect the project root dynamically 
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from models.summarizer import Encoder, Decoder

_MODEL_CACHE = None

def load_resources():
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vocab_path = os.path.join(PROJECT_ROOT, 'data', 'vocab.json')
    checkpoint_path = os.path.join(PROJECT_ROOT, 'checkpoints', 'baseline.pt')

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    # load Vocab
    with open(vocab_path, 'r') as f:
        word2idx = json.load(f)
    idx2word = {v: k for k, v in word2idx.items()}

    # load Weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    vocab_size = checkpoint['vocab_size']

    # initialize and load model
    encoder = Encoder(vocab_size, 256, 512).to(device)
    decoder = Decoder(vocab_size, 256, 512).to(device)
    encoder.load_state_dict(checkpoint['encoder_state'])
    decoder.load_state_dict(checkpoint['decoder_state'])
    
    encoder.eval()
    decoder.eval()

    _MODEL_CACHE = (encoder, decoder, word2idx, idx2word, device)
    return _MODEL_CACHE

def predict(code_snippet, beam_size=3, max_len=20):
    try:
        encoder, decoder, word2idx, idx2word, device = load_resources()
    except Exception as e:
        return f"Error loading resources: {e}"

    # parameters for better text quality
    alpha = 0.6  # prevent very short summaries
    
    # preprocess input
    tokens = code_snippet.lower().split()
    input_indices = [word2idx.get(t, word2idx.get("<UNK>", 3)) for t in tokens]
    input_tensor = torch.LongTensor(input_indices).unsqueeze(0).to(device)
    
    with torch.no_grad():
        encoder_outputs, hidden = encoder(input_tensor)
        start_idx = word2idx.get("<SOS>", 1)
        start_token = torch.tensor([start_idx]).to(device)
        
        # beams store: (last_token_tensor, cumulative_score, hidden_state, word_list)
        beams = [(start_token, 0.0, hidden, [])]
        
        for _ in range(max_len):
            new_beams = []
            for token, score, h, words in beams:
                # if a beam finished, keep it as is
                if words and words[-1] == "<EOS>":
                    new_beams.append((token, score, h, words))
                    continue
                
                output, next_h = decoder(token, h, encoder_outputs)
                log_probs = torch.log_softmax(output, dim=1)
                
                # get slightly more candidates to filter out repetitions
                topk_probs, topk_idx = log_probs.topk(beam_size + 3)
                
                added_to_beam = 0
                for i in range(topk_idx.size(1)):
                    if added_to_beam >= beam_size:
                        break
                        
                    next_idx = topk_idx[0][i].item()
                    next_token = topk_idx[0][i].view(1)
                    next_word = idx2word.get(next_idx, "<UNK>")

                    if words and next_word == words[-1]:
                        continue # skip immediate repetitions
                        
                    # prevent beam search from always favoring the shortest possible sentence
                    lp = ((5 + len(words) + 1)**alpha) / ((5 + 1)**alpha)
                    next_score = score + (topk_probs[0][i].item() / lp)
                    
                    new_beams.append((next_token, next_score, next_h, words + [next_word]))
                    added_to_beam += 1
            
            # sort by score and prune to beam_size
            beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_size]
            
            # if all beams reached <EOS>, stop early
            if all(b[3] and b[3][-1] == "<EOS>" for b in beams):
                break
                
    # select the best beam
    best_words = beams[0][3]
    final_output = [w for w in best_words if w not in ["<EOS>", "<SOS>", "<PAD>"]]
    
    return " ".join(final_output)