"""
DEEP LEARNING LAB: AG NEWS MULTI-KERNEL 1D CNN + NUMPY RNN/BPTT

Install:
    python -m pip install numpy matplotlib torch datasets

Run:
    python deep_learning_lab_text_rnn.py

Spoken-digit MFCC input (optional but required for that section):
Place spoken_digits_mfcc.npz beside this file. Required arrays:
 X_train: (N, time_steps, mfcc_features), y_train: (N,) labels 0..9
 X_test:  (M, time_steps, mfcc_features), y_test:  (M,) labels 0..9
Sequences must be padded to equal lengths before saving.
The script deliberately does not invent spoken-digit data if this file is absent.
"""

import os
import random
import re
import numpy as np
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from datasets import load_dataset
except ImportError as exc:
    raise SystemExit(
        "Install dependencies first:\n"
        "python -m pip install numpy matplotlib torch datasets"
    ) from exc

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================================
# PART 1: AG NEWS - MEAN-POOLED BASELINE, MULTI-KERNEL CNN, GATED CNN
# =========================================================================

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
PAD, UNK = "<pad>", "<unk>"


def tokenize(text):
    return re.findall(r"[a-z0-9]+|[^\w\s]", str(text).lower())


def build_vocab(texts, max_vocab=30000, min_freq=2):
    from collections import Counter
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab = {PAD: 0, UNK: 1}
    for word, count in counts.most_common(max_vocab - 2):
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode(text, vocab, max_len=120):
    ids = [vocab.get(w, vocab[UNK]) for w in tokenize(text)[:max_len]]
    return ids if ids else [vocab[UNK]]


class AGNewsDataset(Dataset):
    def __init__(self, rows, vocab):
        self.rows, self.vocab = rows, vocab

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        return torch.tensor(encode(row["text"], self.vocab), dtype=torch.long), int(row["label"])


def collate_news(batch):
    seqs, labels = zip(*batch)
    length = max(len(x) for x in seqs)
    tokens = torch.zeros(len(seqs), length, dtype=torch.long)
    mask = torch.zeros(len(seqs), length, dtype=torch.float32)
    for i, seq in enumerate(seqs):
        tokens[i, :len(seq)] = seq
        mask[i, :len(seq)] = 1.0
    return tokens, mask, torch.tensor(labels, dtype=torch.long)


class MeanPooledEmbeddingBaseline(nn.Module):
    """Word embeddings -> masked mean -> classifier."""
    def __init__(self, vocab_size, embed_dim=96, classes=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.classifier = nn.Linear(embed_dim, classes)

    def forward(self, tokens, mask):
        x = self.embedding(tokens)
        m = mask.unsqueeze(-1)
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.classifier(pooled)


class MultiKernelCNN(nn.Module):
    """
    Parallel 1D convolutions with kernel widths 3, 4, 5.
    Student extension: gated convolution. Each branch computes
    tanh(feature convolution) * sigmoid(gate convolution).
    """
    def __init__(self, vocab_size, embed_dim=96, channels=96,
                 kernels=(3, 4, 5), classes=4, gated=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gated = gated
        self.features = nn.ModuleList([
            nn.Conv1d(embed_dim, channels, k, padding="same") for k in kernels
        ])
        self.gates = nn.ModuleList([
            nn.Conv1d(embed_dim, channels, k, padding="same") for k in kernels
        ]) if gated else None
        self.dropout = nn.Dropout(0.35)
        self.fc = nn.Linear(channels * len(kernels), classes)

    def forward(self, tokens, mask):
        x = self.embedding(tokens).transpose(1, 2)
        pooled = []
        for i, conv in enumerate(self.features):
            z = torch.tanh(conv(x))
            if self.gated:
                z = z * torch.sigmoid(self.gates[i](x))
            z = z.masked_fill(mask.unsqueeze(1) == 0, -1e4)
            pooled.append(z.max(dim=2).values)
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))


def evaluate(model, loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_sum = correct = total = 0
    with torch.no_grad():
        for tokens, mask, labels in loader:
            tokens, mask, labels = tokens.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)
            logits = model(tokens, mask)
            loss_sum += criterion(logits, labels).item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)


def train_news_model(model, train_loader, val_loader, epochs=3, name="model"):
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}

    for epoch in range(epochs):
        model.train()
        loss_sum = total = 0
        for tokens, mask, labels in train_loader:
            tokens, mask, labels = tokens.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(tokens, mask)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            total += len(labels)
        train_loss = loss_sum / max(total, 1)
        val_loss, val_acc = evaluate(model, val_loader)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
        print(f"{name} | epoch {epoch+1}/{epochs} | train loss {train_loss:.4f} "
              f"| val loss {val_loss:.4f} | val accuracy {val_acc:.2f}%")
    return history


def run_ag_news():
    print("\n" + "=" * 70)
    print("AG NEWS: BASELINE vs MULTI-KERNEL CNN vs GATED CNN ABLATION")
    print("=" * 70)
    print("Loading AG News from Hugging Face (internet required on first run)...")
    data = load_dataset("fancyzhx/ag_news")

    # Subsets make the lab feasible on a typical laptop. Increase if desired.
    train_rows = list(data["train"].select(range(min(12000, len(data["train"]))))
                      .shuffle(seed=SEED))
    test_rows = list(data["test"].select(range(min(3000, len(data["test"])))))
    cut = int(0.9 * len(train_rows))
    train_rows, val_rows = train_rows[:cut], train_rows[cut:]

    vocab = build_vocab((r["text"] for r in train_rows))
    print(f"Vocabulary: {len(vocab)} | train: {len(train_rows)} "
          f"| validation: {len(val_rows)} | test: {len(test_rows)}")

    train_loader = DataLoader(AGNewsDataset(train_rows, vocab), batch_size=64,
                              shuffle=True, collate_fn=collate_news)
    val_loader = DataLoader(AGNewsDataset(val_rows, vocab), batch_size=128,
                            shuffle=False, collate_fn=collate_news)
    test_loader = DataLoader(AGNewsDataset(test_rows, vocab), batch_size=128,
                             shuffle=False, collate_fn=collate_news)

    # Ablation isolates the gated-convolution extension:
    # baseline -> plain CNN -> same CNN with gates enabled.
    experiments = [
        ("Mean-pooled embedding baseline",
         MeanPooledEmbeddingBaseline(len(vocab))),
        ("Plain multi-kernel CNN",
         MultiKernelCNN(len(vocab), gated=False)),
        ("Gated multi-kernel CNN (extension)",
         MultiKernelCNN(len(vocab), gated=True)),
    ]

    results, histories = [], {}
    for name, model in experiments:
        print("\nTraining:", name)
        history = train_news_model(model, train_loader, val_loader, epochs=3, name=name)
        test_loss, test_acc = evaluate(model, test_loader)
        histories[name] = history
        results.append((name, test_loss, test_acc))
        print(f"{name} TEST: loss={test_loss:.4f}, accuracy={test_acc:.2f}%")

    print("\\nAG NEWS ABLATION SUMMARY")
    for name, loss, acc in results:
        print(f"{name:42s} test accuracy={acc:6.2f}% | loss={loss:.4f}")

    plt.figure(figsize=(9, 5))
    for name, hist in histories.items():
        plt.plot(range(1, len(hist["val_accuracy"]) + 1),
                 hist["val_accuracy"], marker="o", label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy (%)")
    plt.title("AG News ablation: validation accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ag_news_ablation.png", dpi=150)
    plt.show()

    with open("ag_news_results.txt", "w", encoding="utf-8") as f:
        f.write("Model,Test Loss,Test Accuracy (%)\n")
        for name, loss, acc in results:
            f.write(f"{name},{loss:.5f},{acc:.2f}\n")
    print("Saved ag_news_ablation.png and ag_news_results.txt")


# =========================================================================
# PART 2: NUMPY VANILLA RNN, BPTT AND NUMERICAL GRADIENT CHECK
# =========================================================================

def softmax(x):
    e = np.exp(x - np.max(x, axis=0, keepdims=True))
    return e / np.sum(e, axis=0, keepdims=True)


class NumpyRNN:
    """
    Many-to-one vanilla RNN:
      h_t = tanh(Wxh*x_t + Whh*h_(t-1) + bh)
      y   = softmax(Why*h_T + by)
    """
    def __init__(self, input_size, hidden_size, output_size, seed=42):
        rng = np.random.default_rng(seed)
        self.H = hidden_size
        self.O = output_size
        self.p = {
            "Wxh": rng.normal(0, 0.1, (hidden_size, input_size)),
            "Whh": rng.normal(0, 0.1, (hidden_size, hidden_size)),
            "Why": rng.normal(0, 0.1, (output_size, hidden_size)),
            "bh": np.zeros((hidden_size, 1)),
            "by": np.zeros((output_size, 1)),
        }

    def forward(self, sequence):
        h = np.zeros((self.H, 1))
        states = [h]
        for t in range(len(sequence)):
            x = sequence[t].reshape(-1, 1)
            h = np.tanh(self.p["Wxh"] @ x + self.p["Whh"] @ h + self.p["bh"])
            states.append(h)
        probs = softmax(self.p["Why"] @ h + self.p["by"])
        return probs, (sequence, states)

    def loss_and_grads(self, sequence, target):
        probs, cache = self.forward(sequence)
        sequence, states = cache
        loss = -np.log(probs[int(target), 0] + 1e-12)
        target_vec = np.zeros((self.O, 1))
        target_vec[int(target), 0] = 1.0
        grads = {k: np.zeros_like(v) for k, v in self.p.items()}

        dy = probs - target_vec
        grads["Why"] = dy @ states[-1].T
        grads["by"] = dy
        dh = self.p["Why"].T @ dy

        # Backpropagation Through Time: process time steps in reverse.
        for t in reversed(range(len(sequence))):
            h_t, h_prev = states[t + 1], states[t]
            dz = dh * (1.0 - h_t * h_t)  # tanh derivative
            x_t = sequence[t].reshape(-1, 1)
            grads["Wxh"] += dz @ x_t.T
            grads["Whh"] += dz @ h_prev.T
            grads["bh"] += dz
            dh = self.p["Whh"].T @ dz
        return float(loss), grads, states

    def train(self, X, y, epochs=20, lr=0.01):
        history = []
        for epoch in range(epochs):
            order = np.random.permutation(len(X))
            total_loss = 0.0
            for idx in order:
                loss, grads, _ = self.loss_and_grads(X[idx], y[idx])
                for key in grads:
                    np.clip(grads[key], -5.0, 5.0, out=grads[key])
                    self.p[key] -= lr * grads[key]
                total_loss += loss
            avg = total_loss / max(len(X), 1)
            history.append(avg)
            print(f"RNN epoch {epoch+1:02d}/{epochs} loss={avg:.4f}")
        return history

    def predict(self, sequence):
        probs, _ = self.forward(sequence)
        return int(np.argmax(probs))

    def accuracy(self, X, y):
        pred = np.array([self.predict(x) for x in X])
        return 100.0 * np.mean(pred == np.asarray(y))


def numerical_gradient_check():
    print("\n" + "=" * 70)
    print("NUMERICAL GRADIENT VERIFICATION FOR BPTT")
    print("=" * 70)
    rng = np.random.default_rng(7)
    rnn = NumpyRNN(3, 4, 2, seed=7)
    sequence = rng.normal(size=(3, 3))
    target = 1
    _, analytic, _ = rnn.loss_and_grads(sequence, target)
    eps = 1e-5

    for name in rnn.p:
        param = rnn.p[name]
        numeric = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + eps
            p1, _ = rnn.forward(sequence)
            l1 = -np.log(p1[target, 0] + 1e-12)
            param[idx] = old - eps
            p2, _ = rnn.forward(sequence)
            l2 = -np.log(p2[target, 0] + 1e-12)
            param[idx] = old
            numeric[idx] = (l1 - l2) / (2 * eps)
        rel_error = np.linalg.norm(analytic[name] - numeric) / (
            np.linalg.norm(analytic[name]) + np.linalg.norm(numeric) + 1e-12
        )
        print(f"{name:4s} relative error = {rel_error:.8e}")


def show_hidden_state_evolution():
    rng = np.random.default_rng(10)
    rnn = NumpyRNN(input_size=3, hidden_size=8, output_size=2, seed=10)
    seq = rng.normal(size=(25, 3))
    _, (_, states) = rnn.forward(seq)
    hidden = np.concatenate(states[1:], axis=1)
    plt.figure(figsize=(9, 4))
    plt.imshow(hidden, aspect="auto", origin="lower", cmap="viridis")
    plt.colorbar(label="Hidden activation")
    plt.xlabel("Time step")
    plt.ylabel("Hidden unit")
    plt.title("RNN hidden-state evolution")
    plt.tight_layout()
    plt.savefig("rnn_hidden_states.png", dpi=150)
    plt.show()
    print("Saved rnn_hidden_states.png")


# =========================================================================
# PART 3: SPOKEN DIGIT RECOGNITION FROM PREPARED MFCC SEQUENCES
# =========================================================================

def load_mfcc_file(filename="spoken_digits_mfcc.npz"):
    data = np.load(filename)
    required = ("X_train", "y_train", "X_test", "y_test")
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError("Missing .npz arrays: " + ", ".join(missing))
    X_train = np.asarray(data["X_train"], dtype=np.float64)
    y_train = np.asarray(data["y_train"], dtype=np.int64)
    X_test = np.asarray(data["X_test"], dtype=np.float64)
    y_test = np.asarray(data["y_test"], dtype=np.int64)
    if X_train.ndim != 3 or X_test.ndim != 3:
        raise ValueError("MFCC arrays must have shape (samples, time, features).")
    if X_train.shape[2] != X_test.shape[2]:
        raise ValueError("Train and test MFCC feature counts must match.")
    if not np.all(np.isin(y_train, np.arange(10))) or not np.all(np.isin(y_test, np.arange(10))):
        raise ValueError("Digit labels must be integers 0 through 9.")
    return X_train, y_train, X_test, y_test


def run_spoken_digit_classification():
    print("\n" + "=" * 70)
    print("SPOKEN DIGIT CLASSIFICATION USING PREPARED MFCC + NUMPY RNN")
    print("=" * 70)
    filename = "spoken_digits_mfcc.npz"
    if not os.path.exists(filename):
        print(f"SKIPPED: {filename} not found.")
        print("Place the prepared MFCC .npz file beside this Python script.")
        print("Required keys: X_train, y_train, X_test, y_test.")
        return

    X_train, y_train, X_test, y_test = load_mfcc_file(filename)
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    print("Train MFCC shape:", X_train.shape)
    print("Test MFCC shape :", X_test.shape)

    rnn = NumpyRNN(X_train.shape[2], hidden_size=32, output_size=10, seed=SEED)
    losses = rnn.train(X_train, y_train, epochs=20, lr=0.01)
    print(f"Spoken digit train accuracy: {rnn.accuracy(X_train, y_train):.2f}%")
    print(f"Spoken digit test accuracy : {rnn.accuracy(X_test, y_test):.2f}%")

    plt.figure(figsize=(7, 4))
    plt.plot(losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Mean cross-entropy loss")
    plt.title("Spoken digit RNN training loss")
    plt.tight_layout()
    plt.savefig("spoken_digit_rnn_loss.png", dpi=150)
    plt.show()

    predictions = np.array([rnn.predict(x) for x in X_test])
    cm = np.zeros((10, 10), dtype=int)
    for actual, predicted in zip(y_test, predictions):
        cm[int(actual), int(predicted)] += 1
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar(label="Number of examples")
    plt.xlabel("Predicted digit")
    plt.ylabel("Actual digit")
    plt.xticks(range(10))
    plt.yticks(range(10))
    plt.title("Spoken digit confusion matrix")
    plt.tight_layout()
    plt.savefig("spoken_digit_confusion_matrix.png", dpi=150)
    plt.show()


# =========================================================================
# MAIN
# =========================================================================

def main():
    print("Deep Learning Lab: AG News CNN and NumPy RNN")
    print("PyTorch device:", DEVICE)
    numerical_gradient_check()
    show_hidden_state_evolution()
    run_ag_news()
    run_spoken_digit_classification()
    print("\nLAB PROGRAM FINISHED.")
    print("Check generated PNG and TXT result files in this folder.")


if __name__ == "__main__":
    main()
