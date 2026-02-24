import os
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)

MODEL_NAME = "distilbert-base-uncased"
OUT_DIR = "models/mini-distilbert"


def load_csv(path: str) -> Dataset:
    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must contain columns: text,label")
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)
    return Dataset.from_pandas(df)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    correct = (preds == labels).sum()
    return {"accuracy": float(correct) / float(len(labels))}


def main():
    train_ds = load_csv("data/train.csv")
    val_ds = load_csv("data/val.csv")

    # Label mapping
    labels_list = sorted(set(train_ds["label"]))
    label2id = {lab: i for i, lab in enumerate(labels_list)}
    id2label = {i: lab for lab, i in label2id.items()}

    # Create integer labels column called "labels"
    def encode_labels(ex):
        ex["labels"] = label2id[ex["label"]]
        return ex

    train_ds = train_ds.map(encode_labels)
    val_ds = val_ds.map(encode_labels)

    # Remove original string label column (prevents collator issues)
    train_ds = train_ds.remove_columns(["label"])
    val_ds = val_ds.remove_columns(["label"])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        # IMPORTANT: no padding here; collator will pad dynamically per batch
        return tokenizer(batch["text"], truncation=True)

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)

    # Dynamic padding collator (fixes the stack size error)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels_list),
        label2id=label2id,
        id2label=id2label,
    )

    args = TrainingArguments(
        output_dir=OUT_DIR,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        logging_steps=10,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,  # <-- critical fix
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Save model + tokenizer
    os.makedirs(OUT_DIR, exist_ok=True)
    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    with open(os.path.join(OUT_DIR, "labels.txt"), "w") as f:
        for lab in labels_list:
            f.write(lab + "\n")

    print(f"\nSaved to: {OUT_DIR}")
    print("Labels:", labels_list)


if __name__ == "__main__":
    main()