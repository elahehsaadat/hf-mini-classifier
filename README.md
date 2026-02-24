# HF Mini Classifier (DistilBERT)

A tiny example repo that fine-tunes DistilBERT to map messy field names (like metadata keys)
to canonical labels.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt