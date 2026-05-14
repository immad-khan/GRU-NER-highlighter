from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import pickle
import numpy as np
from model import GRUNERModel
import os

app = Flask(__name__)
CORS(app)

# ─── LOAD MODEL ────────────────────────────────────────
TAG2IDX = {
    'O': 0,
    'B-PER': 1, 'I-PER': 2,
    'B-LOC': 3, 'I-LOC': 4,
    'B-ORG': 5, 'I-ORG': 6,
    'PAD': 7
}
IDX2TAG = {v: k for k, v in TAG2IDX.items()}

def load_model():
    with open('word2idx.pkl', 'rb') as f:
        word2idx = pickle.load(f)
    
    VOCAB_SIZE    = len(word2idx)
    EMBEDDING_DIM = 64
    HIDDEN_DIM    = 128
    OUTPUT_DIM    = len(TAG2IDX)
    N_LAYERS      = 2
    DROPOUT       = 0.3
    
    model = GRUNERModel(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, OUTPUT_DIM, N_LAYERS, DROPOUT)
    model.load_state_dict(torch.load('ner_model.pth', map_location=torch.device('cpu')))
    model.eval()
    
    return model, word2idx

model, word2idx = load_model()

# ─── PREDICT ───────────────────────────────────────────
def predict(text):
    words  = text.split()
    max_len = 50
    
    x = [word2idx.get(w.lower(), 1) for w in words]
    x = x[:max_len] + [0] * max(0, max_len - len(x))
    
    x_tensor = torch.tensor([x])
    
    with torch.no_grad():
        output = model(x_tensor)
        pred_tags = torch.argmax(output, dim=-1)[0].tolist()
    
    results = []
    for i, word in enumerate(words):
        tag = IDX2TAG.get(pred_tags[i], 'O')
        results.append({'word': word, 'tag': tag})
    
    return results

# ─── ROUTES ────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict_route():
    data = request.json
    text = data.get('text', '')
    
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    results = predict(text)
    return jsonify({'results': results})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)