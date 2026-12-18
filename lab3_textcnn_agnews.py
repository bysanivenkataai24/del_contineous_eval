#!/usr/bin/env python3
"""
==============================================================================
 LAB PROGRAM 3 (CONTINUOUS EVALUATION)
==============================================================================
 Build a multi-kernel 1D CNN for AG News text classification and compare it
 with a mean-pooled embedding baseline. Student-designed extension implemented:
 CHARACTER-WORD FEATURE FUSION (robustness to spelling errors). The extension's
 contribution is evaluated with an ablation under increasing typo rates.

 INSTALL
     pip install numpy matplotlib torch datasets

 USAGE
     python lab3_textcnn_agnews.py
     python lab3_textcnn_agnews.py --epochs 8 --full

 By default a SMALL SUBSET of the data is used so the program finishes quickly
 on a laptop CPU. Add --full for the complete dataset (GPU recommended).
 Figures / tables are written to the folder  lab_outputs/
==============================================================================
"""
import argparse
import os
import random
import sys
import time
import csv
import re
import warnings
from collections import Counter
import numpy as np
import matplotlib

matplotlib.use("Agg")  # figures are saved to files (works without a display)
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = "lab_outputs"


# ==============================================================================
#  COMMON UTILITIES
# ==============================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def header(title):
    print("\n" + "=" * 78)
    print(f" {title}")
    print("=" * 78)


def save_fig(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    print(f"  [saved figure] {path}")


def print_table(rows, cols):
    """Tiny pretty-printer: rows = list of dicts."""
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols]
    line = " | ".join(c.ljust(w) for c, w in zip(cols, widths))
    print("  " + line)
    print("  " + "-+-".join("-" * w for w in widths))
    for r in rows:
        print("  " + " | ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters()
               if (p.requires_grad or not trainable_only))



# ==============================================================================
#  LAB 3  -  1D CNN TEXT CLASSIFICATION ON AG NEWS  (+ EXTENSION + ABLATION)
# ==============================================================================
AG_CLASSES = ["World", "Sports", "Business", "Sci/Tech"]
TOKEN_RE = re.compile(r"[a-z0-9']+")
CHAR_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789'"


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class TextEncoder:
    """Builds a word vocabulary + char vocabulary; encodes texts into
    word ids (N,L) and per-word character ids (N,L,Wc)."""

    def __init__(self, train_texts, max_vocab=30000, min_freq=2, max_len=64, max_wlen=12):
        counter = Counter(tok for t in train_texts for tok in tokenize(t))
        words = [w for w, c in counter.most_common(max_vocab) if c >= min_freq]
        self.w2i = {w: i + 2 for i, w in enumerate(words)}      # 0=PAD, 1=UNK
        self.c2i = {c: i + 2 for i, c in enumerate(CHAR_ALPHABET)}
        self.vocab_size = len(self.w2i) + 2
        self.char_vocab_size = len(self.c2i) + 2
        self.max_len, self.max_wlen = max_len, max_wlen

    def encode(self, texts):
        N, L, Wc = len(texts), self.max_len, self.max_wlen
        w = np.zeros((N, L), dtype=np.int64)
        c = np.zeros((N, L, Wc), dtype=np.uint8)
        for n, t in enumerate(texts):
            for l, tok in enumerate(tokenize(t)[:L]):
                w[n, l] = self.w2i.get(tok, 1)
                for k, ch in enumerate(tok[:Wc]):
                    c[n, l, k] = self.c2i.get(ch, 1)
        return torch.from_numpy(w), torch.from_numpy(c)


def add_typos(text, rate, rng):
    """Corrupt each word (len>3) with probability `rate`: swap / delete / replace / insert."""
    out = []
    for w in text.split():
        if len(w) > 3 and rng.random() < rate:
            i = rng.randrange(1, len(w) - 1)
            op = rng.choice(["swap", "delete", "replace", "insert"])
            letter = rng.choice("abcdefghijklmnopqrstuvwxyz")
            if op == "swap":
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == "delete":
                w = w[:i] + w[i + 1:]
            elif op == "replace":
                w = w[:i] + letter + w[i + 1:]
            else:
                w = w[:i] + letter + w[i:]
        out.append(w)
    return " ".join(out)


class MeanPoolBaseline(nn.Module):
    """Embedding -> masked mean pooling -> linear. (bag-of-embeddings)"""

    def __init__(self, vocab_size, n_classes, emb_dim=100):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(emb_dim, n_classes)

    def forward(self, w, c=None):
        mask = (w != 0).unsqueeze(-1).float()
        e = self.emb(w) * mask
        mean = e.sum(1) / mask.sum(1).clamp(min=1.0)
        return self.fc(self.drop(mean))


class CharWordEncoder(nn.Module):
    """Character CNN that turns every word's characters into one vector."""

    def __init__(self, char_vocab, char_dim=16, out_dim=32):
        super().__init__()
        self.emb = nn.Embedding(char_vocab, char_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_dim, out_dim, kernel_size=3, padding=1)

    def forward(self, c):                       # c: (B, L, Wc)
        B, L, Wc = c.shape
        e = self.emb(c.reshape(B * L, Wc)).transpose(1, 2)      # (B*L, char_dim, Wc)
        h = F.relu(self.conv(e)).max(dim=2).values              # (B*L, out_dim)
        return h.reshape(B, L, -1)


class MultiKernelTextCNN(nn.Module):
    """
    Kim-style multi-kernel 1-D CNN: parallel convolutions with kernel sizes
    (2,3,4,5) = n-gram detectors -> global max-pool over time -> concat -> linear.

    Extension flags (for the ablation):
      use_word : use word embeddings
      use_char : fuse character-CNN word vectors  (CHARACTER-WORD FEATURE FUSION)
    """

    def __init__(self, vocab_size, char_vocab, n_classes, emb_dim=100, kernel_sizes=(2, 3, 4, 5),
                 n_filters=64, use_word=True, use_char=False, char_out=32, dropout=0.5):
        super().__init__()
        assert use_word or use_char
        self.use_word, self.use_char = use_word, use_char
        in_dim = 0
        if use_word:
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            in_dim += emb_dim
        if use_char:
            self.char_enc = CharWordEncoder(char_vocab, out_dim=char_out)
            in_dim += char_out
        self.convs = nn.ModuleList([nn.Conv1d(in_dim, n_filters, k) for k in kernel_sizes])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(kernel_sizes), n_classes)

    def forward(self, w, c=None):
        feats = []
        if self.use_word:
            feats.append(self.emb(w))
        if self.use_char:
            feats.append(self.char_enc(c.long()))
        x = torch.cat(feats, dim=-1).transpose(1, 2)            # (B, D, L)
        pooled = [F.relu(conv(x)).max(dim=2).values for conv in self.convs]
        return self.fc(self.drop(torch.cat(pooled, dim=1)))


@torch.no_grad()
def eval_text(model, w, c, y, device, bs=512):
    model.eval()
    correct = 0
    for i in range(0, len(w), bs):
        out = model(w[i:i + bs].to(device), c[i:i + bs].to(device))
        correct += (out.argmax(1).cpu() == y[i:i + bs]).sum().item()
    return correct / len(w)


def train_text_model(model, train, device, epochs, lr=2e-3, bs=128, tag=""):
    w, c, y = train
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(w))
        tot, n = 0.0, 0
        for k in range(0, len(w), bs):
            idx = perm[k:k + bs]
            out = model(w[idx].to(device), c[idx].to(device))
            loss = F.cross_entropy(out, y[idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx); n += len(idx)
        print(f"  {tag:<22s} epoch {ep}/{epochs}  train loss {tot / n:.4f}")
    return model


def run_lab3(args, device):
    header("LAB 3: Multi-kernel 1D CNN on AG News + char-word fusion extension + ablation")
    set_seed(args.seed)
    from datasets import load_dataset
    ds = load_dataset("ag_news")
    n_tr, n_te = (len(ds["train"]), len(ds["test"])) if args.full else (30000, 5000)
    tr = ds["train"].shuffle(seed=args.seed).select(range(n_tr))
    te = ds["test"].shuffle(seed=args.seed).select(range(n_te))
    tr_texts, te_texts = list(tr["text"]), list(te["text"])
    ytr, yte = torch.tensor(tr["label"]), torch.tensor(te["label"])
    print(f"  AG News: {len(tr_texts)} train / {len(te_texts)} test, classes {AG_CLASSES}")

    enc = TextEncoder(tr_texts)
    print(f"  word vocab {enc.vocab_size}, char vocab {enc.char_vocab_size}, "
          f"max_len {enc.max_len}, max word length {enc.max_wlen}")
    wtr, ctr = enc.encode(tr_texts)

    # test sets: clean + increasing spelling-error rates
    noise_levels = [0.0, 0.1, 0.2, 0.3]
    test_sets = {}
    for p in noise_levels:
        rng = random.Random(1234)
        texts = te_texts if p == 0 else [add_typos(t, p, rng) for t in te_texts]
        w_, c_ = enc.encode(texts)
        test_sets[p] = (w_, c_, yte)
    print("  Example typo corruption (20%):")
    print("   clean :", te_texts[0][:100])
    print("   noisy :", add_typos(te_texts[0], 0.2, random.Random(1))[:100])

    epochs = args.epochs or 5
    V, CV, K = enc.vocab_size, enc.char_vocab_size, len(AG_CLASSES)
    arms = [
        ("1. Mean-pool baseline",           lambda: MeanPoolBaseline(V, K)),
        ("2. Multi-kernel CNN (word)",      lambda: MultiKernelTextCNN(V, CV, K)),
        ("3. CNN + char-word fusion (EXT)", lambda: MultiKernelTextCNN(V, CV, K, use_char=True)),
        ("4. CNN, char-only (no words)",    lambda: MultiKernelTextCNN(V, CV, K, use_word=False,
                                                                       use_char=True)),
    ]
    results = []
    for name, build in arms:
        set_seed(args.seed)
        model = build()
        n_par = count_params(model)
        train_text_model(model, (wtr, ctr, ytr), device, epochs, tag=name[:22])
        row = {"model": name, "params": f"{n_par:,}"}
        for p in noise_levels:
            acc = eval_text(model, *test_sets[p], device)
            row[f"typo {round(p * 100)}%"] = f"{acc:.3f}"
        results.append(row)

    cols = ["model", "params"] + [f"typo {round(p * 100)}%" for p in noise_levels]
    print("\n  ABLATION (test accuracy; columns = percentage of corrupted words in the TEST set)")
    print_table(results, cols)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "lab3_ablation.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader(); wr.writerows(results)
    plt.figure(figsize=(7, 4.5))
    for r in results:
        plt.plot([round(p * 100) for p in noise_levels],
                 [float(r[f"typo {round(p * 100)}%"]) for p in noise_levels], marker="o",
                 label=r["model"])
    plt.xlabel("% of test words with typos"); plt.ylabel("test accuracy")
    plt.title("Lab 3: robustness to spelling errors"); plt.legend(fontsize=7); plt.grid(alpha=.3)
    save_fig("lab3_ablation_noise.png")

    print("""
  Discussion
   * The multi-kernel CNN captures n-gram patterns (bigrams ... 5-grams) and
     usually beats the mean-pooled baseline, which ignores word order.
   * EXTENSION (character-word fusion): a character CNN gives every word a
     vector built from its letters, so a misspelt word ("econmy") still looks
     similar to the correct one, while a word-only model maps it to <UNK>.
   * Ablation: removing the char branch (arm 2) or the word branch (arm 4)
     shows each component's contribution; the gap between arms 2 and 3 grows
     as the typo rate increases while clean accuracy stays about the same.
    """)



# ==============================================================================
#  MAIN
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="Lab program")
    ap.add_argument("--epochs", type=int, default=None, help="override default epochs")
    ap.add_argument("--full", action="store_true", help="use the full dataset (slow on CPU)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = get_device()
    print(f"Device: {device}")
    run_lab3(args, device)


if __name__ == "__main__":
    main()
