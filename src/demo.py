import os
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
import re
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from IPython.display import display
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

# ==========================================================
# FUNGSI PENGGANTI SCIKIT-LEARN (MURNI NUMPY, TANPA OOP)
# ==========================================================
def stratified_train_test_split(X, y, test_size=0.2, random_state=42):
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y)
    train_idx = []
    test_idx = []

    for cls in np.unique(y_arr):
        cls_idx = np.where(y_arr == cls)[0]
        rng.shuffle(cls_idx)
        n_test = int(round(len(cls_idx) * test_size))
        test_idx.append(cls_idx[:n_test])
        train_idx.append(cls_idx[n_test:])

    train_idx = np.concatenate(train_idx)
    test_idx = np.concatenate(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    X_train = [X[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_train = [y[i] for i in train_idx]
    y_test = [y[i] for i in test_idx]
    return X_train, X_test, y_train, y_test


def confusion_matrix(y_true, y_pred, labels=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    n = len(labels)
    label_to_idx = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[label_to_idx[t], label_to_idx[p]] += 1
    return cm


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def precision_recall_fscore_support(y_true, y_pred, average=None, labels=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    support = cm.sum(axis=1).astype(int)

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) != 0,
    )

    if average == "binary":
        pos_idx = list(labels).index(1) if 1 in labels else -1
        return float(precision[pos_idx]), float(recall[pos_idx]), float(f1[pos_idx]), None
    if average == "macro":
        return float(precision.mean()), float(recall.mean()), float(f1.mean()), None
    if average == "weighted":
        total = support.sum()
        if total == 0:
            return 0.0, 0.0, 0.0, None
        weights = support / total
        return (
            float(np.sum(precision * weights)),
            float(np.sum(recall * weights)),
            float(np.sum(f1 * weights)),
            None,
        )
    return precision, recall, f1, support


def classification_report(y_true, y_pred, target_names=None, labels=None, digits=4):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        if target_names is not None:
            labels = list(range(len(target_names)))
        else:
            labels = np.unique(np.concatenate([y_true, y_pred]))
    if target_names is None:
        target_names = [str(lbl) for lbl in labels]

    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels)
    acc = accuracy_score(y_true, y_pred)
    total_support = int(sup.sum())

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", labels=labels
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", labels=labels
    )

    name_width = max(max(len(name) for name in target_names), len("weighted avg"))
    width = max(name_width, digits)
    headers = ["precision", "recall", "f1-score", "support"]

    lines = []
    lines.append(f"{'':>{width}}  {headers[0]:>9}  {headers[1]:>9}  {headers[2]:>9}  {headers[3]:>9}")
    lines.append("")
    for name, p, r, f, s in zip(target_names, prec, rec, f1, sup):
        lines.append(
            f"{name:>{width}}  {p:>9.{digits}f}  {r:>9.{digits}f}  {f:>9.{digits}f}  {s:>9d}"
        )
    lines.append("")
    lines.append(
        f"{'accuracy':>{width}}  {'':>9}  {'':>9}  {acc:>9.{digits}f}  {total_support:>9d}"
    )
    lines.append(
        f"{'macro avg':>{width}}  {macro_p:>9.{digits}f}  {macro_r:>9.{digits}f}  {macro_f1:>9.{digits}f}  {total_support:>9d}"
    )
    lines.append(
        f"{'weighted avg':>{width}}  {weighted_p:>9.{digits}f}  {weighted_r:>9.{digits}f}  {weighted_f1:>9.{digits}f}  {total_support:>9d}"
    )
    return "\n".join(lines)


def build_dataset(encodings, labels):
    return Dataset.from_dict({**dict(encodings), "labels": labels})


# ==========================================================
# 1. DATA ACQUISITION & DEDUPLICATION (LOKAL)
# ==========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Menjalankan secara lokal menggunakan device: {device}")

DATA_PATH = "ig_comment.csv" if os.path.exists("ig_comment.csv") else os.path.join("src", "ig_comment.csv")
df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates(subset=["Komentar"]).reset_index(drop=True)
df["label"] = df["Kategori"].map({"Non-bullying": 0, "Bullying": 1})

# ==========================================================
# 2. DATA PREPROCESSING (Sesuai Jurnal: Minimal Cleaning)
# ==========================================================
def preprocess_bert(text):
    if not isinstance(text, str):
        return ""
    text = text.strip('"').lower()  # Case folding
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # Hapus URL
    text = re.sub(r"[^a-z0-9\s]", " ", text)  # Hapus karakter non-alfanumerik
    return re.sub(r"\s+", " ", text).strip()

df["clean_text"] = df["Komentar"].apply(preprocess_bert)

# Split 80% Train, 20% Test (Sesuai Jurnal)
X_train, X_test, y_train, y_test = stratified_train_test_split(
    df["clean_text"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
)

# ==========================================================
# 3. TOKENISASI & ENCODING (IndoBERT-base-uncased, Max 128)
# ==========================================================
MODEL_NAME = "indolem/indobert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_encodings = tokenizer(X_train, truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(X_test, truncation=True, padding=True, max_length=128)

train_dataset = build_dataset(train_encodings, y_train)
test_dataset = build_dataset(test_encodings, y_test)

# ==========================================================
# 4. FINE-TUNING & TRAINING (Konfigurasi Tabel 2 Jurnal)
# ==========================================================
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", labels=[0, 1]
    )
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

training_args = TrainingArguments(
    output_dir="./hasil_indobert",
    num_train_epochs=3,                 # Sesuai Tabel 2 Jurnal
    per_device_train_batch_size=16,     # Sesuai Tabel 2 Jurnal
    per_device_eval_batch_size=16,
    learning_rate=5e-5,                 # Sesuai Tabel 2 Jurnal
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_steps=25,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

trainer.train()

# ==========================================================
# 5. EVALUASI & ERROR ANALYSIS (Sesuai Gambar 4 & 5 Jurnal)
# ==========================================================
predictions = trainer.predict(test_dataset)
y_pred = predictions.predictions.argmax(-1)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\n=== CLASSIFICATION REPORT (INDOBERT) ===")
print(classification_report(y_test, y_pred, target_names=["Non-Bullying (0)", "Bullying (1)"], digits=4))
print("Confusion Matrix:\n", cm)

# Error Analysis: Menampilkan False Positive & False Negative
df_eval = pd.DataFrame({"text": X_test, "true_label": y_test, "pred_label": y_pred})
print("\n--- CONTOH FALSE POSITIVE (Non-Bullying terdeteksi Bullying) ---")
display(df_eval[(df_eval["true_label"] == 0) & (df_eval["pred_label"] == 1)].head(10))

print("\n--- CONTOH FALSE NEGATIVE (Bullying gagal terdeteksi) ---")
display(df_eval[(df_eval["true_label"] == 1) & (df_eval["pred_label"] == 0)].head(10))

# Simpan model secara lokal
MODEL_DIR = "./model_indobert_final"
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
print(f"\n[SUKSES] Model IndoBERT berhasil disimpan secara lokal di {MODEL_DIR}")