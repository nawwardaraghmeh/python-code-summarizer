import collections
import json
import os

class SimpleTokenizer:
    def __init__(self, max_vocab_size=30000):
        self.max_vocab_size = max_vocab_size
        # special tokens > padding, start of sequence, end of sequence, unknown
        self.word2idx = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.idx2word = {i: w for w, i in self.word2idx.items()}

    def build_vocab(self, data_path, save_path):
        with open(data_path, 'r') as f:
            data = json.load(f)
        
        all_tokens = []
        for item in data:
            # treat code as plain text
            all_tokens.extend(item['code'].split())
            all_tokens.extend(item['summary'].split())
            
        # keep top tokens to handle "vocab explosion"
        counts = collections.Counter(all_tokens)
        most_common = counts.most_common(self.max_vocab_size - 4)
        
        for word, _ in most_common:
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word
        
        with open(os.path.join(save_path, 'vocab.json'), 'w') as f:
            json.dump(self.word2idx, f)
        print(f"Vocabulary of size {len(self.word2idx)} saved to {save_path}")