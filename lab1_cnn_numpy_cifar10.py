#!/usr/bin/env python3
"""
==============================================================================
 LAB PROGRAM 1 (CONTINUOUS EVALUATION)
==============================================================================
 Introduce the Hugging Face Hub, dataset loading and model cards. Implement
 convolution and max-pooling using NumPy. Explore kernel size, stride and
 padding, and build a basic CNN for CIFAR-10 classification.

 INSTALL
     pip install numpy matplotlib torch torchvision datasets huggingface_hub

 USAGE
     python lab1_cnn_numpy_cifar10.py
     python lab1_cnn_numpy_cifar10.py --epochs 15 --full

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
import warnings
import numpy as np
import matplotlib

matplotlib.use("Agg")  # figures are saved to files (works without a display)
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = "lab_outputs"
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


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


# ------------------------------------------------------------------------------
#  CIFAR-10 loading (Hugging Face `datasets`, falls back to torchvision)
# ------------------------------------------------------------------------------
def load_cifar10(n_train=None, n_test=None, seed=0):
    """Returns uint8 arrays Xtr (N,32,32,3), ytr, Xte, yte."""
    try:
        from datasets import load_dataset
        ds = None
        for name in ("cifar10", "uoft-cs/cifar10"):
            try:
                ds = load_dataset(name)
                break
            except Exception as e:  # noqa
                print(f"  (could not load '{name}' from the Hub: {type(e).__name__})")
        if ds is None:
            raise RuntimeError("Hub unavailable")
        img_key = "img" if "img" in ds["train"].column_names else "image"

        def convert(split, n):
            if n is not None and n < len(split):
                split = split.shuffle(seed=seed).select(range(n))
            X = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8)
                          for im in split[img_key]])
            y = np.asarray(split["label"], dtype=np.int64)
            return X, y

        Xtr, ytr = convert(ds["train"], n_train)
        Xte, yte = convert(ds["test"], n_test)
        print("  CIFAR-10 loaded from the Hugging Face Hub.")
    except Exception as e:  # noqa
        print(f"  Hub loading failed ({e}); falling back to torchvision.")
        import torchvision
        tr = torchvision.datasets.CIFAR10("./data", train=True, download=True)
        te = torchvision.datasets.CIFAR10("./data", train=False, download=True)
        rng = np.random.RandomState(seed)
        itr = rng.permutation(len(tr.data))[: (n_train or len(tr.data))]
        ite = rng.permutation(len(te.data))[: (n_test or len(te.data))]
        Xtr, ytr = tr.data[itr], np.asarray(tr.targets)[itr]
        Xte, yte = te.data[ite], np.asarray(te.targets)[ite]
    return Xtr, ytr, Xte, yte


def to_tensor(X, normalize=True):
    x = torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255.0)
    return (x - CIFAR_MEAN) / CIFAR_STD if normalize else x


# ------------------------------------------------------------------------------
#  Generic PyTorch image-classifier training / evaluation
# ------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, X, y, device, bs=512):
    model.eval()
    loss_sum, correct = 0.0, 0
    for i in range(0, len(X), bs):
        xb, yb = X[i:i + bs].to(device), y[i:i + bs].to(device)
        out = model(xb)
        loss_sum += F.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
    return loss_sum / len(X), correct / len(X)


def set_train_mode(model):
    """model.train(), but keep BatchNorm layers of FROZEN parts in eval mode."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            ps = list(m.parameters(recurse=False))
            if ps and not any(p.requires_grad for p in ps):
                m.eval()


def augment_batch(x, pad=4):
    """Random horizontal flip + random crop (reflect padding). Works on a batch
    tensor (N,C,H,W) living on any device, entirely vectorised."""
    N, C, H, W = x.shape
    dev = x.device
    flip = torch.rand(N, device=dev) < 0.5
    x = torch.where(flip.view(N, 1, 1, 1), x.flip(3), x)
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    i = torch.randint(0, 2 * pad + 1, (N,), device=dev)
    j = torch.randint(0, 2 * pad + 1, (N,), device=dev)
    rows = i[:, None] + torch.arange(H, device=dev)[None, :]
    cols = j[:, None] + torch.arange(W, device=dev)[None, :]
    n_idx = torch.arange(N, device=dev).view(N, 1, 1, 1)
    c_idx = torch.arange(C, device=dev).view(1, C, 1, 1)
    return xp[n_idx, c_idx, rows.view(N, 1, H, 1), cols.view(N, 1, 1, W)]


def train_classifier(model, Xtr, ytr, Xte, yte, device, epochs, lr=1e-3, bs=128,
                     augment=False, weight_decay=1e-4, param_groups=None, tag=""):
    model.to(device)
    params = param_groups if param_groups is not None else \
        [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    steps_per_epoch = (len(Xtr) + bs - 1) // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    hist = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        set_train_mode(model)
        perm = torch.randperm(len(Xtr))
        tot_loss, tot_correct = 0.0, 0
        for k in range(0, len(Xtr), bs):
            idx = perm[k:k + bs]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            if augment:
                xb = augment_batch(xb)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(idx)
            tot_correct += (out.argmax(1) == yb).sum().item()
        te_loss, te_acc = evaluate(model, Xte, yte, device)
        hist["train_loss"].append(tot_loss / len(Xtr))
        hist["train_acc"].append(tot_correct / len(Xtr))
        hist["test_loss"].append(te_loss)
        hist["test_acc"].append(te_acc)
        print(f"  {tag:<24s} epoch {ep:2d}/{epochs}  "
              f"train loss {hist['train_loss'][-1]:.3f} acc {hist['train_acc'][-1]:.3f} | "
              f"test loss {te_loss:.3f} acc {te_acc:.3f}")
    hist["time"] = time.time() - t0
    return hist


def plot_curves(histories, title, fname):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, h in histories.items():
        ax[0].plot(h["train_loss"], label=name)
        ax[1].plot(h["test_acc"], label=name)
    ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
    ax[1].set_title("Test accuracy"); ax[1].set_xlabel("epoch")
    ax[1].legend(fontsize=8)
    fig.suptitle(title)
    save_fig(fname)



# ==============================================================================
#  LAB 1  -  HUGGING FACE HUB, NUMPY CONVOLUTION / POOLING, BASIC CNN
# ==============================================================================
def explore_hugging_face_hub():
    """Part 1a: what the Hub is, how datasets are loaded, what a model card is."""
    print("""
  The Hugging Face Hub is a platform hosting
     * Datasets  -> load with  datasets.load_dataset("name")
     * Models    -> weights + config, each with a README called a MODEL CARD
     * Spaces    -> small demo apps
  A MODEL CARD documents: intended use, training data, metrics, limitations,
  biases, licence, how to load the model. A DATASET CARD does the same for data.
    """)
    try:
        from datasets import load_dataset_builder
        b = load_dataset_builder("cifar10")
        print("  --- Dataset info for 'cifar10' (no download of the images yet) ---")
        print("  Description :", (b.info.description or "").strip()[:200].replace("\n", " "), "...")
        print("  Features    :", b.info.features)
        print("  Splits      :", {k: v.num_examples for k, v in (b.info.splits or {}).items()})
    except Exception as e:  # noqa
        print(f"  (dataset info unavailable: {type(e).__name__}: {e})")
    try:
        from huggingface_hub import ModelCard
        card = ModelCard.load("microsoft/resnet-18")
        meta = card.data.to_dict()
        print("\n  --- Model card of 'microsoft/resnet-18' ---")
        print("  Metadata keys:", list(meta.keys()))
        print("  License      :", meta.get("license"))
        print("  Tags         :", meta.get("tags"))
        print("  Card text (first 500 chars):\n   ", card.text[:500].replace("\n", "\n    "))
    except Exception as e:  # noqa
        print(f"  (model card unavailable: {type(e).__name__}: {e})")


# ---- NumPy convolution and max-pooling ---------------------------------------
def conv2d_numpy(x, kernels, bias=None, stride=1, padding=0):
    """
    2-D convolution (cross-correlation, as in deep-learning libraries).
      x       : (N, C_in, H, W)
      kernels : (C_out, C_in, kh, kw)
      returns : (N, C_out, H_out, W_out)
      H_out = floor((H + 2*padding - kh) / stride) + 1
    """
    N, C, H, W = x.shape
    Co, Ci, kh, kw = kernels.shape
    assert C == Ci, "channel mismatch"
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    Ho = (H + 2 * padding - kh) // stride + 1
    Wo = (W + 2 * padding - kw) // stride + 1
    out = np.zeros((N, Co, Ho, Wo), dtype=np.result_type(x, kernels))
    for i in range(Ho):
        for j in range(Wo):
            patch = xp[:, :, i * stride:i * stride + kh, j * stride:j * stride + kw]
            # (N,C,kh,kw) x (Co,C,kh,kw) -> (N,Co)
            out[:, :, i, j] = np.tensordot(patch, kernels, axes=([1, 2, 3], [1, 2, 3]))
    if bias is not None:
        out += bias.reshape(1, -1, 1, 1)
    return out


def maxpool2d_numpy(x, size=2, stride=None):
    """Max pooling on (N, C, H, W). Default stride = pool size."""
    stride = stride or size
    N, C, H, W = x.shape
    Ho = (H - size) // stride + 1
    Wo = (W - size) // stride + 1
    out = np.zeros((N, C, Ho, Wo), dtype=x.dtype)
    for i in range(Ho):
        for j in range(Wo):
            patch = x[:, :, i * stride:i * stride + size, j * stride:j * stride + size]
            out[:, :, i, j] = patch.max(axis=(2, 3))
    return out


def lab1_numpy_conv_demo(sample_img):
    """sample_img: uint8 (32,32,3). Verifies NumPy ops and explores k / s / p."""
    print("\n  [1] Verify NumPy convolution + pooling against PyTorch")
    rng = np.random.RandomState(0)
    x = rng.randn(2, 3, 9, 9).astype(np.float32)
    k = rng.randn(4, 3, 3, 3).astype(np.float32)
    b = rng.randn(4).astype(np.float32)
    ok = True
    for stride, pad in [(1, 0), (1, 1), (2, 0), (2, 1)]:
        mine = conv2d_numpy(x, k, b, stride, pad)
        ref = F.conv2d(torch.from_numpy(x), torch.from_numpy(k), torch.from_numpy(b),
                       stride=stride, padding=pad).numpy()
        same = np.allclose(mine, ref, atol=1e-4)
        ok &= same
        print(f"      stride={stride} padding={pad}: out shape {mine.shape}  matches PyTorch: {same}")
    mp_ok = np.allclose(maxpool2d_numpy(x, 2), F.max_pool2d(torch.from_numpy(x), 2).numpy())
    print(f"      max-pool 2x2 matches PyTorch: {mp_ok}")
    assert ok and mp_ok

    print("\n  [2] Effect of kernel size, stride and padding on the output size")
    print("      Formula: out = floor((n + 2p - k) / s) + 1   (input n = 32)")
    rows = []
    for k_ in (3, 5, 7):
        for s_ in (1, 2):
            for p_ in (0, k_ // 2):
                out = (32 + 2 * p_ - k_) // s_ + 1
                rows.append({"kernel": k_, "stride": s_, "padding": p_,
                             "output": f"{out}x{out}",
                             "note": "'same' size" if (s_ == 1 and out == 32) else
                                     ("downsamples" if out < 32 else "")})
    print_table(rows, ["kernel", "stride", "padding", "output", "note"])
    print("      * larger kernel  -> bigger receptive field, more parameters, smaller output")
    print("      * larger stride  -> faster downsampling, less spatial detail")
    print("      * padding        -> keeps borders / output size (p = k//2 gives 'same')")

    print("\n  [3] Hand-made kernels applied to a CIFAR-10 image")
    gray = sample_img.astype(np.float32).mean(axis=2) / 255.0
    g = gray[None, None]  # (1,1,32,32)
    kernels = {
        "Sobel-X (vertical edges)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32),
        "Sobel-Y (horizontal edges)": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32),
        "Box blur 3x3": np.ones((3, 3), np.float32) / 9.0,
        "Box blur 7x7": np.ones((7, 7), np.float32) / 49.0,
    }
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    axes[0, 0].imshow(sample_img); axes[0, 0].set_title("input")
    axes[1, 0].imshow(gray, cmap="gray"); axes[1, 0].set_title("grayscale")
    for ax, (name, kern) in zip(axes[0, 1:], kernels.items()):
        out = conv2d_numpy(g, kern[None, None], padding=kern.shape[0] // 2)[0, 0]
        ax.imshow(out, cmap="gray"); ax.set_title(name, fontsize=8)
    for ax, (name, kern) in zip(axes[1, 1:], kernels.items()):
        out = conv2d_numpy(g, kern[None, None], stride=2, padding=kern.shape[0] // 2)
        out = maxpool2d_numpy(out, 2)[0, 0]
        ax.imshow(out, cmap="gray"); ax.set_title(f"stride 2 + maxpool\n{out.shape}", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    save_fig("lab1_numpy_convolution.png")


# ---- Basic CNN ----------------------------------------------------------------
class BasicCNN(nn.Module):
    """conv-relu-pool x3 followed by two fully connected layers."""

    def __init__(self, num_classes=10, kernel_size=3):
        super().__init__()
        p = kernel_size // 2
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size, padding=p), nn.ReLU(), nn.MaxPool2d(2),    # 16x16
            nn.Conv2d(32, 64, kernel_size, padding=p), nn.ReLU(), nn.MaxPool2d(2),   # 8x8
            nn.Conv2d(64, 128, kernel_size, padding=p), nn.ReLU(), nn.MaxPool2d(2),  # 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def run_lab1(args, device):
    header("LAB 1: Hugging Face Hub, NumPy convolution / pooling, basic CNN on CIFAR-10")
    set_seed(args.seed)
    explore_hugging_face_hub()

    n_tr, n_te = (None, None) if args.full else (10000, 2000)
    Xtr_np, ytr_np, Xte_np, yte_np = load_cifar10(n_tr, n_te, args.seed)
    print(f"  train {Xtr_np.shape}, test {Xte_np.shape}, classes: {CIFAR_CLASSES}")

    lab1_numpy_conv_demo(Xtr_np[0])

    print("\n  [4] Basic CNN for CIFAR-10")
    Xtr, ytr = to_tensor(Xtr_np), torch.from_numpy(ytr_np)
    Xte, yte = to_tensor(Xte_np), torch.from_numpy(yte_np)
    epochs = args.epochs or 10
    model = BasicCNN()
    print(f"  parameters: {count_params(model):,}")
    hist = train_classifier(model, Xtr, ytr, Xte, yte, device, epochs, lr=1e-3, tag="BasicCNN")
    plot_curves({"BasicCNN": hist}, "Lab 1: basic CNN on CIFAR-10", "lab1_basic_cnn_curves.png")

    print("\n  [5] Effect of kernel size on the CNN (short run)")
    rows = []
    for ks in (3, 5):
        m = BasicCNN(kernel_size=ks)
        h = train_classifier(m, Xtr, ytr, Xte, yte, device, max(3, epochs // 2),
                             lr=1e-3, tag=f"BasicCNN k={ks}")
        rows.append({"kernel": ks, "params": f"{count_params(m):,}",
                     "test_acc": f"{h['test_acc'][-1]:.3f}"})
    print_table(rows, ["kernel", "params", "test_acc"])
    print(f"\n  FINAL basic CNN test accuracy: {hist['test_acc'][-1]:.3f}")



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
    run_lab1(args, device)


if __name__ == "__main__":
    main()
