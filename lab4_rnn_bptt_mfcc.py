#!/usr/bin/env python3
"""
==============================================================================
 LAB PROGRAM 4 (CONTINUOUS EVALUATION)
==============================================================================
 Implement a basic RNN and backpropagation through time using NumPy. Verify
 gradients numerically, visualize hidden-state evolution, and classify spoken
 digits using prepared MFCC sequences. (Pure NumPy - no PyTorch needed.)

 INSTALL
     pip install numpy matplotlib        # librosa only if you start from .wav files

 USAGE
     python lab4_rnn_bptt_mfcc.py --mfcc_path digits_mfcc.npz
     python lab4_rnn_bptt_mfcc.py              # synthetic MFCC-like demo data

 By default a SMALL SUBSET of the data is used so the program finishes quickly
 on a laptop CPU. Add --full for the complete dataset (GPU recommended).
 Figures / tables are written to the folder  lab_outputs/
==============================================================================
"""
import argparse
import os
import warnings
import numpy as np
import matplotlib

matplotlib.use("Agg")  # figures are saved to files (works without a display)
import matplotlib.pyplot as plt

OUT_DIR = "lab_outputs"


def set_seed(seed=42):
    np.random.seed(seed)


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


# ==============================================================================
#  LAB 4  -  VANILLA RNN + BPTT IN NUMPY, GRADIENT CHECK, MFCC DIGIT CLASSIFICATION
# ==============================================================================
class VanillaRNN:
    """
    Many-to-one RNN classifier (pure NumPy).
        h_0 = 0
        h_t = tanh(x_t Wxh + h_{t-1} Whh + bh)         t = 1..T
        logits = h_T Why + by ;  p = softmax(logits)
        loss  = - mean_n log p[n, y_n]
    Backpropagation Through Time (BPTT):
        dlogits = (p - onehot) / B
        dWhy = h_T^T dlogits ,  dby = sum dlogits ,  dh_T = dlogits Why^T
        for t = T..1:
            dz  = dh_t * (1 - h_t^2)                   (tanh')
            dWxh += x_t^T dz ; dWhh += h_{t-1}^T dz ; dbh += sum dz
            dh_{t-1} = dz Whh^T
    """

    def __init__(self, n_in, n_hidden, n_out, seed=0, dtype=np.float64):
        rng = np.random.RandomState(seed)
        q, _ = np.linalg.qr(rng.randn(n_hidden, n_hidden))     # orthogonal recurrent init
        self.params = {
            "Wxh": (rng.randn(n_in, n_hidden) / np.sqrt(n_in)).astype(dtype),
            "Whh": q.astype(dtype),
            "bh": np.zeros(n_hidden, dtype),
            "Why": (rng.randn(n_hidden, n_out) / np.sqrt(n_hidden)).astype(dtype),
            "by": np.zeros(n_out, dtype),
        }
        self.n_hidden = n_hidden

    def forward(self, X):
        """X: (B,T,F) -> logits (B,K), hidden states hs (T+1,B,H) with hs[0]=0."""
        P = self.params
        B, T, _ = X.shape
        hs = np.zeros((T + 1, B, self.n_hidden), dtype=X.dtype)
        for t in range(T):
            hs[t + 1] = np.tanh(X[:, t] @ P["Wxh"] + hs[t] @ P["Whh"] + P["bh"])
        return hs[T] @ P["Why"] + P["by"], hs

    @staticmethod
    def softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def loss_and_grads(self, X, y):
        P = self.params
        B, T, _ = X.shape
        logits, hs = self.forward(X)
        probs = self.softmax(logits)
        loss = -np.mean(np.log(probs[np.arange(B), y] + 1e-12))

        g = {k: np.zeros_like(v) for k, v in P.items()}
        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B
        g["Why"] = hs[T].T @ dlogits
        g["by"] = dlogits.sum(axis=0)
        dh = dlogits @ P["Why"].T
        for t in range(T, 0, -1):                              # BPTT
            dz = dh * (1.0 - hs[t] ** 2)
            g["Wxh"] += X[:, t - 1].T @ dz
            g["Whh"] += hs[t - 1].T @ dz
            g["bh"] += dz.sum(axis=0)
            dh = dz @ P["Whh"].T
        return loss, g

    def predict(self, X):
        return self.forward(X)[0].argmax(axis=1)


def clip_gradients(grads, max_norm=5.0):
    total = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
    if total > max_norm:
        for k in grads:
            grads[k] *= max_norm / (total + 1e-12)
    return total


def numerical_gradient_check(eps=1e-5, n_checks=8, seed=0):
    """Compare BPTT gradients with centred finite differences."""
    rng = np.random.RandomState(seed)
    model = VanillaRNN(n_in=3, n_hidden=5, n_out=4, seed=1, dtype=np.float64)
    X = rng.randn(4, 6, 3)
    y = np.array([0, 1, 2, 3])
    _, grads = model.loss_and_grads(X, y)
    print(f"  {'param':<5s} {'analytic':>14s} {'numerical':>14s} {'rel. error':>12s}")
    worst = 0.0
    for name, p in model.params.items():
        flat = p.reshape(-1)
        for j, i in enumerate(rng.choice(flat.size, size=min(n_checks, flat.size), replace=False)):
            old = flat[i]
            flat[i] = old + eps; lp, _ = model.loss_and_grads(X, y)
            flat[i] = old - eps; lm, _ = model.loss_and_grads(X, y)
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[name].reshape(-1)[i]
            rel = abs(ana - num) / max(abs(ana) + abs(num), 1e-12)
            worst = max(worst, rel)
            if j < 2:                                              # print a sample of rows
                print(f"  {name:<5s} {ana:14.6e} {num:14.6e} {rel:12.2e}")
    print(f"\n  Worst relative error over all checked entries: {worst:.2e}")
    assert worst < 1e-6, "Gradient check FAILED - BPTT has a bug"
    print("  GRADIENT CHECK PASSED (relative error < 1e-6)")


# ---- MFCC data -----------------------------------------------------------------
def resample_sequence(seq, T):
    """Linear time-normalisation of (t,F) -> (T,F) so every utterance has T frames."""
    seq = np.asarray(seq, dtype=np.float64)
    t = len(seq)
    pos = np.linspace(0, t - 1, T)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    frac = (pos - lo)[:, None]
    return seq[lo] * (1 - frac) + seq[hi] * frac


def make_synthetic_mfcc(n_per_class=60, n_mfcc=13, seed=0):
    """Stand-in data when no real MFCC file is given: every digit has its own
    smooth multi-coefficient trajectory + noise + random duration."""
    tmpl = np.random.RandomState(123)
    freqs = tmpl.uniform(0.5, 3.0, size=(10, n_mfcc))
    phases = tmpl.uniform(0, 2 * np.pi, size=(10, n_mfcc))
    amps = tmpl.uniform(0.5, 1.5, size=(10, n_mfcc))
    rng = np.random.RandomState(seed)
    seqs, labels = [], []
    for d in range(10):
        for _ in range(n_per_class):
            length = rng.randint(30, 61)
            t = np.linspace(0, 1, length)[:, None]
            s = amps[d] * np.sin(2 * np.pi * freqs[d] * t + phases[d])
            s = s * rng.uniform(0.8, 1.2) + 1.0 * rng.randn(length, n_mfcc)
            seqs.append(s); labels.append(d)
    return seqs, np.array(labels)


def load_mfcc_sequences(path, n_mfcc=13, seed=0):
    """
    Returns (list_of_(t,F)_arrays, labels).
      * path ending in .npz : arrays 'X' (N,T,F) or list of (t,F) arrays, and 'y' (N,)
      * path = folder of .wav files named  <digit>_<speaker>_<n>.wav  (Free Spoken Digit
        Dataset layout) -> MFCCs computed with librosa
      * path None / missing -> synthetic MFCC-like data (so the program always runs)
    """
    if path and os.path.isfile(path) and path.endswith(".npz"):
        d = np.load(path, allow_pickle=True)
        X, y = d["X"], d["y"]
        print(f"  Loaded prepared MFCC sequences from {path}: {len(X)} utterances")
        return [np.asarray(s) for s in X], np.asarray(y).astype(int)
    if path and os.path.isdir(path):
        import librosa
        seqs, labels = [], []
        for fn in sorted(os.listdir(path)):
            if fn.endswith(".wav"):
                sig, sr = librosa.load(os.path.join(path, fn), sr=8000)
                seqs.append(librosa.feature.mfcc(y=sig, sr=sr, n_mfcc=n_mfcc).T)
                labels.append(int(fn.split("_")[0]))
        print(f"  Computed MFCCs for {len(seqs)} wav files in {path}")
        return seqs, np.array(labels)
    print("  No MFCC file given -> using SYNTHETIC MFCC-like digit sequences.")
    print("  (Pass --mfcc_path your_file.npz or a folder of .wav files for real data.)")
    return make_synthetic_mfcc(n_mfcc=n_mfcc, seed=seed)


def run_lab4(args, device=None):
    header("LAB 4: Vanilla RNN + BPTT in NumPy, gradient check, MFCC spoken-digit classification")
    set_seed(args.seed)

    print("\n  [1] Numerical gradient check of BPTT")
    numerical_gradient_check()

    print("\n  [2] Data preparation")
    T = 40
    seqs, labels = load_mfcc_sequences(args.mfcc_path, seed=args.seed)
    X = np.stack([resample_sequence(s, T) for s in seqs])             # (N,T,F)
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(X))
    n_test = max(1, int(0.2 * len(X)))
    te_idx, tr_idx = perm[:n_test], perm[n_test:]
    mu = X[tr_idx].mean(axis=(0, 1), keepdims=True)
    sd = X[tr_idx].std(axis=(0, 1), keepdims=True) + 1e-8
    X = (X - mu) / sd                                                 # standardise per coefficient
    Xtr, ytr, Xte, yte = X[tr_idx], labels[tr_idx], X[te_idx], labels[te_idx]
    n_classes = int(labels.max()) + 1
    print(f"  sequences: {X.shape} (N, T={T} frames, {X.shape[2]} MFCC coefficients); "
          f"train {len(Xtr)}, test {len(Xte)}, classes {n_classes}")

    print("\n  [3] Training the RNN with BPTT (mini-batch Adam, gradient clipping)")
    model = VanillaRNN(X.shape[2], 64, n_classes, seed=args.seed)
    untrained_h = model.forward(Xte[:1])[1][:, 0, :].copy()           # for visualisation
    m = {k: np.zeros_like(v) for k, v in model.params.items()}
    v = {k: np.zeros_like(p) for k, p in model.params.items()}
    lr, b1, b2, step = 5e-3, 0.9, 0.999, 0
    epochs, bs = args.epochs or 60, 32
    log = {"loss": [], "train_acc": [], "test_acc": []}
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(Xtr))
        losses = []
        for k in range(0, len(Xtr), bs):
            idx = order[k:k + bs]
            loss, grads = model.loss_and_grads(Xtr[idx], ytr[idx])
            clip_gradients(grads, 5.0)
            step += 1
            for name in model.params:                                  # Adam update
                m[name] = b1 * m[name] + (1 - b1) * grads[name]
                v[name] = b2 * v[name] + (1 - b2) * grads[name] ** 2
                mh = m[name] / (1 - b1 ** step)
                vh = v[name] / (1 - b2 ** step)
                model.params[name] -= lr * mh / (np.sqrt(vh) + 1e-8)
            losses.append(loss)
        tr_acc = (model.predict(Xtr) == ytr).mean()
        te_acc = (model.predict(Xte) == yte).mean()
        log["loss"].append(np.mean(losses)); log["train_acc"].append(tr_acc)
        log["test_acc"].append(te_acc)
        if ep % max(1, epochs // 12) == 0 or ep == 1:
            print(f"  epoch {ep:3d}/{epochs}  loss {np.mean(losses):.4f}  "
                  f"train acc {tr_acc:.3f}  test acc {te_acc:.3f}")

    pred = model.predict(Xte)
    print(f"\n  FINAL TEST ACCURACY: {(pred == yte).mean():.3f}")
    conf = np.zeros((n_classes, n_classes), dtype=int)
    for t_, p_ in zip(yte, pred):
        conf[t_, p_] += 1
    print("  Confusion matrix (rows = true digit, columns = predicted):")
    print("      " + " ".join(f"{j:3d}" for j in range(n_classes)))
    for i in range(n_classes):
        print(f"   {i:2d} " + " ".join(f"{c:3d}" for c in conf[i]))

    print("\n  [4] Visualisations")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(log["loss"]); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(log["train_acc"], label="train"); ax[1].plot(log["test_acc"], label="test")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    save_fig("lab4_training_curves.png")

    # hidden-state evolution heat-maps (units x time) for four different digits
    digits = [d for d in range(min(n_classes, 10)) if (yte == d).any()][:4]
    fig, axes = plt.subplots(1, len(digits) + 1, figsize=(3.6 * (len(digits) + 1), 3.6))
    axes[0].imshow(untrained_h[1:].T, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    axes[0].set_title(f"UNTRAINED RNN\n(digit {yte[0]})", fontsize=9)
    axes[0].set_xlabel("time step"); axes[0].set_ylabel("hidden unit")
    for ax_, d in zip(axes[1:], digits):
        i = np.where(yte == d)[0][0]
        h = model.forward(Xte[i:i + 1])[1][:, 0, :]
        im = ax_.imshow(h[1:].T, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
        ax_.set_title(f"trained, digit {d}", fontsize=9); ax_.set_xlabel("time step")
    fig.colorbar(im, ax=axes, shrink=0.8, label="h_t")
    save_fig("lab4_hidden_state_heatmaps.png")

    # PCA trajectories of hidden states (2-D) coloured by digit
    H_all = [model.forward(Xte[i:i + 1])[1][1:, 0, :] for i in range(len(Xte))]
    stacked = np.concatenate(H_all)
    mean = stacked.mean(0)
    _, _, Vt = np.linalg.svd(stacked - mean, full_matrices=False)
    cmap = plt.get_cmap("tab10")
    plt.figure(figsize=(6, 5))
    for i, h in enumerate(H_all[:60]):
        z = (h - mean) @ Vt[:2].T
        plt.plot(z[:, 0], z[:, 1], color=cmap(yte[i] % 10), alpha=0.5, lw=1)
        plt.scatter(z[-1, 0], z[-1, 1], color=cmap(yte[i] % 10), s=18)
    plt.title("Hidden-state trajectories (PCA); dots = final state h_T")
    plt.xlabel("PC1"); plt.ylabel("PC2")
    save_fig("lab4_hidden_state_pca.png")
    print("  Observation: untrained hidden states look noisy/similar for every digit; after")
    print("  training, trajectories diverge by class and h_T becomes linearly separable.")



# ==============================================================================
#  MAIN
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="Lab program")
    ap.add_argument("--epochs", type=int, default=None, help="override default epochs")
    ap.add_argument("--full", action="store_true", help="use the full dataset (slow on CPU)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mfcc_path", default=None,
                    help=".npz with X,y  OR folder of <digit>_<speaker>_<n>.wav files")
    args = ap.parse_args()
    device = None
    run_lab4(args)


if __name__ == "__main__":
    main()
