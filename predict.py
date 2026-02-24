import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "models/mini-distilbert"

def predict(text: str):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()

    inputs = tokenizer(text, return_tensors="pt", truncation=True)

    with torch.no_grad():
        logits = model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1)
        pred_id = int(torch.argmax(probs).item())
        conf = float(probs[pred_id].item())

    # id2label sometimes stored with string keys after saving
    id2label = model.config.id2label
    if isinstance(id2label, dict):
        label = id2label.get(str(pred_id), id2label.get(pred_id))
    else:
        label = id2label[pred_id]

    return label, conf

if __name__ == "__main__":
    tests = ["temp", "Temp (C)", "HR", "pulse", "date of collection", "patient identifier"]
    for t in tests:
        label, conf = predict(t)
        print(f"{t!r} -> {label} (confidence={conf:.3f})")