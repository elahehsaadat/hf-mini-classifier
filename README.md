# Semantic Metadata Classification with DistilBERT

A small proof of concept for normalizing heterogeneous metadata field names into canonical schema labels using a fine-tuned transformer.

## Problem

Scientific and other data sources often describe the same concept using different field names. This project explores supervised text classification as one approach to semantic metadata normalization.

| Input example | Target label |
| --- | --- |
| temp | temperature |
| HR | heart_rate |
| patient id | subject_id |
| date collected | collection_date |

## Implementation

- Pretrained model: `distilbert-base-uncased`.
- Four metadata classes.
- Training set: 16 labeled examples.
- Validation set: 4 labeled examples.
- Three training epochs; dynamic padding and a classification head.
- Inference returns the predicted label and softmax score.

## Getting started

```bash
git clone https://github.com/elahehsaadat/hf-mini-classifier.git
cd hf-mini-classifier
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python predict.py
```

Training downloads the pretrained model and saves the fine-tuned model and tokenizer in `models/mini-distilbert/`. The prediction script demonstrates inference on example field names.

## Repository layout

- `data/train.csv` and `data/val.csv`: labeled metadata examples.
- `train.py`: tokenization, label encoding, training and model export.
- `predict.py`: model loading and inference.
- `requirements.txt`: Python dependencies.

## Evaluation and limitations

The training code defines an accuracy metric, but this repository does not report a measured validation score. The tiny dataset is intended for demonstration, not reliable estimation of generalization performance. Softmax scores should not be interpreted as calibrated probabilities of correctness. This is not a production or clinical classification system.

Possible extensions include a larger independent evaluation set, a string-matching baseline, macro-F1 and per-class metrics, and tests for unfamiliar field names.

## Author

Elaheh Saadat
