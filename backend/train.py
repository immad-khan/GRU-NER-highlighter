import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
from model import GRUNERModel

# ─── TAG MAP ───────────────────────────────────────────
TAG2IDX = {
    'O': 0,
    'B-PER': 1, 'I-PER': 2,
    'B-LOC': 3, 'I-LOC': 4,
    'B-ORG': 5, 'I-ORG': 6,
    'PAD': 7
}
IDX2TAG = {v: k for k, v in TAG2IDX.items()}

# ─── SAMPLE TRAINING DATA ──────────────────────────────
TRAIN_DATA = [
    ("Barack Obama was born in Hawaii", 
     ["B-PER", "I-PER", "O", "O", "O", "B-LOC"]),
    
    ("Google is headquartered in California",
     ["B-ORG", "O", "O", "O", "B-LOC"]),
    
    ("Elon Musk founded SpaceX in America",
     ["B-PER", "I-PER", "O", "B-ORG", "O", "B-LOC"]),
    
    ("Apple Inc is based in Cupertino",
     ["B-ORG", "I-ORG", "O", "O", "O", "B-LOC"]),
    
    ("Bill Gates started Microsoft in Seattle",
     ["B-PER", "I-PER", "O", "B-ORG", "O", "B-LOC"]),
    
    ("The United Nations is in New York",
     ["O", "B-ORG", "I-ORG", "O", "O", "B-LOC", "I-LOC"]),
    
    ("Jeff Bezos founded Amazon",
     ["B-PER", "I-PER", "O", "B-ORG"]),
    
    ("Paris is the capital of France",
     ["B-LOC", "O", "O", "O", "O", "B-LOC"]),
    
    ("Mark Zuckerberg created Facebook in Harvard",
     ["B-PER", "I-PER", "O", "B-ORG", "O", "B-LOC"]),
    
    ("NASA launched a rocket from Florida",
     ["B-ORG", "O", "O", "O", "O", "B-LOC"]),
    
    ("London is the capital of England",
     ["B-LOC", "O", "O", "O", "O", "B-LOC"]),
    
    ("Microsoft was founded by Bill Gates",
     ["B-ORG", "O", "O", "O", "B-PER", "I-PER"]),
    
    ("The White House is in Washington",
     ["O", "B-LOC", "I-LOC", "O", "O", "B-LOC"]),
    
    ("Tim Cook is the CEO of Apple",
     ["B-PER", "I-PER", "O", "O", "O", "O", "B-ORG"]),
    
    ("Tokyo is located in Japan",
     ["B-LOC", "O", "O", "O", "B-LOC"]),
]

# ─── BUILD VOCAB ───────────────────────────────────────
def build_vocab(data):
    word2idx = {'<PAD>': 0, '<UNK>': 1}
    for sentence, _ in data:
        for word in sentence.split():
            word = word.lower()
            if word not in word2idx:
                word2idx[word] = len(word2idx)
    return word2idx

# ─── DATASET ───────────────────────────────────────────
class NERDataset(Dataset):
    def __init__(self, data, word2idx, tag2idx, max_len=50):
        self.data = data
        self.word2idx = word2idx
        self.tag2idx = tag2idx
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sentence, tags = self.data[idx]
        words = sentence.split()

        x = [self.word2idx.get(w.lower(), 1) for w in words]
        y = [self.tag2idx.get(t, 0) for t in tags]

        # Pad
        x = x[:self.max_len] + [0] * max(0, self.max_len - len(x))
        y = y[:self.max_len] + [7] * max(0, self.max_len - len(y))

        return torch.tensor(x), torch.tensor(y)

# ─── TRAIN ─────────────────────────────────────────────
def train():
    word2idx = build_vocab(TRAIN_DATA)
    
    VOCAB_SIZE    = len(word2idx)
    EMBEDDING_DIM = 64
    HIDDEN_DIM    = 128
    OUTPUT_DIM    = len(TAG2IDX)
    N_LAYERS      = 2
    DROPOUT       = 0.3
    EPOCHS        = 100
    
    dataset    = NERDataset(TRAIN_DATA, word2idx, TAG2IDX)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    model     = GRUNERModel(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, OUTPUT_DIM, N_LAYERS, DROPOUT)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=7)
    
    print("🚀 Training GRU NER Model...")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for x_batch, y_batch in dataloader:
            optimizer.zero_grad()
            predictions = model(x_batch)
            
            predictions = predictions.view(-1, OUTPUT_DIM)
            y_batch     = y_batch.view(-1)
            
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.4f}")
    
    # Save model and vocab
    torch.save(model.state_dict(), 'ner_model.pth')
    with open('word2idx.pkl', 'wb') as f:
        pickle.dump(word2idx, f)
    with open('idx2tag.pkl', 'wb') as f:
        pickle.dump(IDX2TAG, f)
    
    print("✅ Model saved!")

if __name__ == '__main__':
    train()