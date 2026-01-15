import torch
import torch.nn as nn
import torch.optim as optim
import json
import os
import sys
import random

PROJECT_ROOT = '/content/drive/MyDrive/python_summarizer'
sys.path.append(PROJECT_ROOT)

from models.summarizer import Encoder, Decoder

EPOCHS = 20
BATCH_SIZE = 32
LR = 0.0005
MAX_LEN = 50 
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINT_PATH = f'{PROJECT_ROOT}/checkpoints/baseline.pt'

def tokenize_and_pad(text, vocab, max_len):
    tokens = text.lower().split()
    ids = [vocab.get("<SOS>", 1)]
    ids += [vocab.get(t, vocab.get("<UNK>", 0)) for t in tokens]
    ids = ids[:max_len-1]
    ids.append(vocab.get("<EOS>", 2))
    ids += [vocab.get("<PAD>", 3)] * (max_len - len(ids))
    return ids

def train():
    # 1. ensure checkpoint directory exists
    os.makedirs(f'{PROJECT_ROOT}/checkpoints', exist_ok=True)

    # 2. load data and vocab
    with open(f'{PROJECT_ROOT}/data/tiny_train.json', 'r') as f:
        raw_data = json.load(f)
    with open(f'{PROJECT_ROOT}/data/vocab.json', 'r') as f:
        vocab = json.load(f)

    # 3. initialize models
    encoder = Encoder(len(vocab), 256, 512).to(DEVICE)
    decoder = Decoder(len(vocab), 256, 512).to(DEVICE)
    
    optimizer = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.get("<PAD>", 3))

    # 4. resume Logic
    start_epoch = 0
    history = {"loss": []}

    if os.path.exists(CHECKPOINT_PATH):
        print(f"--- Found existing checkpoint at {CHECKPOINT_PATH} ---")
        try:
            checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
            
            # check: does the vocab size match the saved model?
            if checkpoint['vocab_size'] == len(vocab):
                encoder.load_state_dict(checkpoint['encoder_state'])
                decoder.load_state_dict(checkpoint['decoder_state'])
                optimizer.load_state_dict(checkpoint['optimizer_state'])
                start_epoch = checkpoint['epoch'] + 1
                history = checkpoint.get('history', {"loss": []})
                print(f"Successfully loaded. Resuming from Epoch {start_epoch + 1}")
            else:
                print("Vocab size mismatch! Starting from scratch to avoid errors.")
        except Exception as e:
            print(f"Error loading checkpoint: {e}. Starting from scratch.")

    print(f"Starting Attention Training on {DEVICE}...")

    # 5. training Loop
    for epoch in range(start_epoch, EPOCHS):
        encoder.train()
        decoder.train()
        epoch_loss = 0
        
        random.shuffle(raw_data)

        for i in range(0, len(raw_data), BATCH_SIZE):
            batch_data = raw_data[i:i+BATCH_SIZE]
            if len(batch_data) < BATCH_SIZE: continue

            src = torch.LongTensor([tokenize_and_pad(d['code'], vocab, MAX_LEN) for d in batch_data]).to(DEVICE)
            trg = torch.LongTensor([tokenize_and_pad(d['summary'], vocab, MAX_LEN) for d in batch_data]).to(DEVICE)

            optimizer.zero_grad()
            
            encoder_outputs, hidden = encoder(src)
            batch_loss = 0
            input_token = trg[:, 0] 
            
            for t in range(1, MAX_LEN):
                output, hidden = decoder(input_token, hidden, encoder_outputs)
                loss = criterion(output, trg[:, t])
                batch_loss += loss
                input_token = trg[:, t] 

            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decoder.parameters()), 1.0)
            optimizer.step()
            
            epoch_loss += batch_loss.item()

        avg_loss = epoch_loss / (len(raw_data) / BATCH_SIZE)
        history["loss"].append(avg_loss)
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

        # 6. save Checkpoint after every epoch
        checkpoint = {
            'epoch': epoch,
            'encoder_state': encoder.state_dict(),
            'decoder_state': decoder.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'vocab_size': len(vocab),
            'history': history
        }
        torch.save(checkpoint, CHECKPOINT_PATH)
        
        # save readable history for plotting
        with open(f'{PROJECT_ROOT}/data/training_history.json', 'w') as f:
            json.dump(history, f)

    print("\n--- TRAINING COMPLETE ---")
    print(f"Final training loss: {history['loss'][-1]:.4f}")

if __name__ == "__main__":
    train()