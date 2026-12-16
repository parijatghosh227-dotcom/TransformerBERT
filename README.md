# BERT-style masked language model in NumPy

Embeddings, one transformer encoder block (2 heads, hidden size 64, FFN 256), tied MLM head, AdamW and backpropagation, written in NumPy. Trained on WikiText-2 with a 5,000-word vocabulary.

| Validation (epoch 15) | Value |
|---|---|
| Loss (unigram baseline: 6.163) | 4.788 |
| Top-1 accuracy | 24.8% |
| Top-5 accuracy | 41.8% |

## Run

    pip install -r requirements.txt
    streamlit run app.py

The app needs `best_model_v5000.npz` and `vocab.json` in this folder. The last cell of the notebook creates and downloads them.
