import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def make_synthetic_mfcc(n_per_class=60, n_mfcc=13, seed=0):
    """Fake 'MFCC' sequences: each digit has its own sinusoidal template in
    feature space + noise, variable length. Only for testing the pipeline."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    base = rng.normal(0, 1, (10, n_mfcc))
    freq = rng.uniform(0.05, 0.4, (10, n_mfcc))
    for d in range(10):
        for _ in range(n_per_class):
            T = rng.integers(25, 45)
            t = np.arange(T)[:, None]
            seq = base[d] * np.sin(freq[d] * t + rng.uniform(0, 0.5)) \
                + 0.4 * rng.normal(size=(T, n_mfcc))
            X.append(seq)
            y.append(d)
    return X, np.array(y)


def load_mfcc(path):
    d = np.load(path, allow_pickle=True)
    X, y = list(d["X"]), np.asarray(d["y"]).astype(int)
    if "X_test" in d.files:
        return X, y, list(d["X_test"]), np.asarray(d["y_test"]).astype(int)
    return X, y, None, None


def stratified_split(X, y, test_frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        k = int(len(idx) * test_frac)
        te += list(idx[:k]); tr += list(idx[k:])
    return ([X[i] for i in tr], y[tr], [X[i] for i in te], y[te])


def standardize(train, *others):
    """Per-coefficient mean/std computed on TRAIN frames only."""
    frames = np.concatenate(train, axis=0)
    mu, sd = frames.mean(0), frames.std(0) + 1e-8
    f = lambda S: [(s - mu) / sd for s in S]
    return (f(train),) + tuple(f(o) for o in others)


# ----------------------------------------------------------------------------
# 2. Model
# ----------------------------------------------------------------------------
class VanillaRNN:
    def __init__(self, n_in, n_hid, n_out, seed=0, dtype=np.float64):
        rng = np.random.default_rng(seed)
        self.H = n_hid
        self.params = {
            "Wxh": rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_hid)),
            # orthogonal init for the recurrent matrix helps gradient flow
            "Whh": np.linalg.qr(rng.normal(size=(n_hid, n_hid)))[0],
            "bh": np.zeros(n_hid),
            "Why": rng.normal(0, 1 / np.sqrt(n_hid), (n_hid, n_out)),
            "by": np.zeros(n_out),
        }
        for k in self.params:
            self.params[k] = self.params[k].astype(dtype)

    # ---- forward -----------------------------------------------------------
    def forward(self, x):
        """x: (T, n_in). Returns probs and the hidden-state history (T+1, H)."""
        P = self.params
        T = x.shape[0]
        h = np.zeros((T + 1, self.H), dtype=P["Wxh"].dtype)
        for t in range(T):
            h[t + 1] = np.tanh(x[t] @ P["Wxh"] + h[t] @ P["Whh"] + P["bh"])
        logits = h[T] @ P["Why"] + P["by"]
        logits = logits - logits.max()                 # numerical stability
        e = np.exp(logits)
        return e / e.sum(), h

    def loss(self, x, y):
        p, _ = self.forward(x)
        return -np.log(p[y] + 1e-12)

    # ---- BPTT --------------------------------------------------------------
    def loss_and_grads(self, x, y):
        P = self.params
        T = x.shape[0]
        p, h = self.forward(x)
        loss = -np.log(p[y] + 1e-12)

        g = {k: np.zeros_like(v) for k, v in P.items()}

        dlogits = p.copy()
        dlogits[y] -= 1.0                              # softmax + CE gradient
        g["Why"] = np.outer(h[T], dlogits)
        g["by"] = dlogits
        dh = dlogits @ P["Why"].T                      # dL/dh_T

        for t in range(T - 1, -1, -1):                 # backward through time
            dz = dh * (1.0 - h[t + 1] ** 2)            # through tanh
            g["Wxh"] += np.outer(x[t], dz)
            g["Whh"] += np.outer(h[t], dz)
            g["bh"] += dz
            dh = dz @ P["Whh"].T                       # to h_{t-1}
        return loss, g

    def predict(self, x):
        return int(np.argmax(self.forward(x)[0]))


# ----------------------------------------------------------------------------
# 3. Numerical gradient check
# ----------------------------------------------------------------------------
def gradient_check(model, x, y, eps=1e-5, n_samples_per_param=8, seed=0):
    """Centered finite differences vs analytic BPTT. Spot-checks random entries
    of each parameter (full check is O(#params) forward passes)."""
    rng = np.random.default_rng(seed)
    _, grads = model.loss_and_grads(x, y)
    print(f"{'param':<6}{'max rel err':>14}{'mean rel err':>15}")
    worst = 0.0
    for name, W in model.params.items():
        flat_idx = rng.choice(W.size, size=min(n_samples_per_param, W.size), replace=False)
        errs = []
        for fi in flat_idx:
            idx = np.unravel_index(fi, W.shape)
            old = W[idx]
            W[idx] = old + eps; lp = model.loss(x, y)
            W[idx] = old - eps; lm = model.loss(x, y)
            W[idx] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[name][idx]
            errs.append(abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
        print(f"{name:<6}{max(errs):>14.2e}{np.mean(errs):>15.2e}")
        worst = max(worst, max(errs))
    print("PASS" if worst < 1e-5 else "CHECK YOUR GRADIENTS",
          f"(worst relative error = {worst:.2e}; < 1e-5 is good)")
    return worst


# ----------------------------------------------------------------------------
# 4. Training (Adam + gradient clipping, mini-batches of variable-length seqs)
# ----------------------------------------------------------------------------
class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def clip_global_norm(grads, max_norm=5.0):
    total = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
    if total > max_norm:
        for k in grads:
            grads[k] *= max_norm / (total + 1e-12)
    return total


def evaluate(model, X, y):
    preds = np.array([model.predict(x) for x in X])
    return (preds == y).mean(), preds


def train(model, Xtr, ytr, Xva, yva, epochs=30, batch=16, lr=3e-3, seed=0):
    rng = np.random.default_rng(seed)
    opt = Adam(model.params, lr=lr)
    hist = {"loss": [], "train_acc": [], "val_acc": [], "grad_norm": []}
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(Xtr))
        ep_loss, norms = 0.0, []
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            acc = {k: np.zeros_like(v) for k, v in model.params.items()}
            for i in idx:
                l, g = model.loss_and_grads(Xtr[i], ytr[i])
                ep_loss += l
                for k in acc:
                    acc[k] += g[k] / len(idx)
            norms.append(clip_global_norm(acc))
            opt.step(model.params, acc)
        tr_acc, _ = evaluate(model, Xtr, ytr)
        va_acc, _ = evaluate(model, Xva, yva)
        hist["loss"].append(ep_loss / len(Xtr))
        hist["train_acc"].append(tr_acc)
        hist["val_acc"].append(va_acc)
        hist["grad_norm"].append(np.mean(norms))
        print(f"epoch {ep:3d} | loss {hist['loss'][-1]:.4f} | "
              f"train {tr_acc:.3f} | val {va_acc:.3f} | |g| {hist['grad_norm'][-1]:.2f}")
    return hist


# ----------------------------------------------------------------------------
# 5. Visualisation
# ----------------------------------------------------------------------------
def plot_training(hist, path="training_curves.png"):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(hist["loss"]); ax[0].set_title("Train loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(hist["train_acc"], label="train")
    ax[1].plot(hist["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_hidden_evolution(model, X, y, digits=(0, 3, 7), path="hidden_states.png"):
    """Heatmap of h_t (units x time) for one example of each chosen digit,
    plus a PCA projection of the hidden trajectories of those examples."""
    fig, axes = plt.subplots(1, len(digits) + 1, figsize=(4.2 * (len(digits) + 1), 3.8))
    trajs = []
    for ax, d in zip(axes, digits):
        i = int(np.where(y == d)[0][0])
        p, h = model.forward(X[i])
        ax.imshow(h[1:].T, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_title(f"digit {d} (pred {int(p.argmax())})")
        ax.set_xlabel("time step"); ax.set_ylabel("hidden unit")
        trajs.append((d, h[1:]))
    allh = np.concatenate([t for _, t in trajs], axis=0)
    mu = allh.mean(0)
    _, _, Vt = np.linalg.svd(allh - mu, full_matrices=False)
    for d, h in trajs:
        z = (h - mu) @ Vt[:2].T
        axes[-1].plot(z[:, 0], z[:, 1], "-o", ms=3, label=f"digit {d}")
        axes[-1].annotate("start", z[0], fontsize=7)
    axes[-1].set_title("Hidden trajectory (PCA)"); axes[-1].legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_gradient_flow(model, x, y, path="gradient_flow.png"):
    """||dL/dh_t|| as a function of t: shows vanishing/exploding gradients."""
    P = model.params
    T = x.shape[0]
    p, h = model.forward(x)
    dl = p.copy(); dl[y] -= 1
    dh = dl @ P["Why"].T
    norms = [np.linalg.norm(dh)]
    for t in range(T - 1, 0, -1):
        dz = dh * (1 - h[t + 1] ** 2)
        dh = dz @ P["Whh"].T
        norms.append(np.linalg.norm(dh))
    plt.figure(figsize=(5, 3.5))
    plt.semilogy(range(T, 1, -1), norms[1:] if len(norms) > 1 else norms)
    plt.xlabel("time step t"); plt.ylabel(r"$\|\partial L/\partial h_t\|$")
    plt.title("Gradient norm through time"); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()


def plot_confusion(y_true, y_pred, path="confusion.png"):
    cm = np.zeros((10, 10), int)
    for a, b in zip(y_true, y_pred):
        cm[a, b] += 1
    plt.figure(figsize=(5, 4.5))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar(); plt.xlabel("predicted"); plt.ylabel("true")
    plt.xticks(range(10)); plt.yticks(range(10)); plt.title("Confusion matrix")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# ----------------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    a, _ = ap.parse_known_args()   # ignore Colab/Jupyter "-f kernel.json"

    if a.data:
        X, y, Xte, yte = load_mfcc(a.data)
        if Xte is None:
            X, y, Xte, yte = stratified_split(X, y, 0.2, a.seed)
    else:
        print("No --data given: using synthetic MFCC-like data.")
        X, y = make_synthetic_mfcc(seed=a.seed)
        X, y, Xte, yte = stratified_split(X, y, 0.2, a.seed)
    Xtr, ytr, Xva, yva = stratified_split(X, y, 0.15, a.seed)
    Xtr, Xva, Xte = standardize(Xtr, Xva, Xte)
    n_mfcc = Xtr[0].shape[1]
    print(f"train {len(Xtr)} | val {len(Xva)} | test {len(Xte)} | n_mfcc {n_mfcc}")

    # ---- gradient check (small net, short sequence, float64) ----
    print("\n=== Numerical gradient check ===")
    chk = VanillaRNN(n_mfcc, 8, 10, seed=1)
    gradient_check(chk, Xtr[0][:12], ytr[0])

    # ---- train ----
    print("\n=== Training ===")
    model = VanillaRNN(n_mfcc, a.hidden, 10, seed=a.seed)
    hist = train(model, Xtr, ytr, Xva, yva, epochs=a.epochs, lr=a.lr, seed=a.seed)

    # ---- test + plots ----
    te_acc, preds = evaluate(model, Xte, yte)
    print(f"\nTEST accuracy: {te_acc:.3f}")
    plot_training(hist)
    plot_hidden_evolution(model, Xte, yte)
    plot_gradient_flow(model, Xte[0], yte[0])
    plot_confusion(yte, preds)
    print("Saved: training_curves.png hidden_states.png gradient_flow.png confusion.png")
