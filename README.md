# Mini Transformer Classifier (DistilBERT)

This project demonstrates a simple example of fine-tuning a Transformer model using the Hugging Face Transformers library.

The model learns to normalize messy metadata field names into canonical schema labels.

### Example

| Input          | Prediction      |
| -------------- | --------------- |
| temp           | temperature     |
| HR             | heart_rate      |
| patient id     | subject_id      |
| date collected | collection_date |

---

# Project Structure

```
hf-mini-classifier/

├── data/
│   ├── train.csv
│   └── val.csv
│
├── models/
│   └── mini-distilbert/
│
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

---

# Concepts Demonstrated

This project demonstrates core Transformer and LLM concepts.

## Transformer Model

We use:

```
distilbert-base-uncased
```

DistilBERT is a lightweight Transformer model trained on large text corpora.

---

## Fine-tuning

Instead of training a model from scratch, we fine-tune a pretrained model on a small labeled dataset.

The classifier learns mappings like:

```
temp → temperature
pulse → heart_rate
patient id → subject_id
```

---

## Tokenization

Text is converted into tokens and numerical IDs before being processed by the model.

Example:

```
"heart rate"
```

becomes:

```
["heart", "rate"]
```

then:

```
[2739, 3449]
```

---

## Dataset

Training data format:

```
text,label
temp,temperature
HR,heart_rate
patient id,subject_id
date collected,collection_date
```

---

# Installation

Create a virtual environment:

```
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# Training

Run:

```
python train.py
```

This fine-tunes DistilBERT and saves the model to:

```
models/mini-distilbert/
```

---

# Prediction

Run:

```
python predict.py
```

Example output:

```
'Temp (C)' → temperature (confidence=0.85)
'HR' → heart_rate (confidence=0.92)
'date of collection' → collection_date (confidence=0.88)
```

---

# Why This Project Exists

This project is a minimal working example of:

* Hugging Face Transformers
* Fine-tuning a Transformer model
* Text classification
* Metadata normalization

It is intended as a simple demonstration of practical Transformer usage.

---

# Model

Base model:

```
distilbert-base-uncased
```

Architecture:

```
DistilBERT + classification head
```

---

# Author

Elaheh Saadat
