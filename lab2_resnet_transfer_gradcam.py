#!/usr/bin/env python3
"""
==============================================================================
 LAB PROGRAM 2 (CONTINUOUS EVALUATION)
==============================================================================
 Implement residual connections and compare plain and residual CNNs. Apply
 data augmentation and batch normalization. Using a pretrained lightweight CNN,
 compare frozen feature extraction with partial fine-tuning on a CIFAR-10
 subset. Visualize feature maps and Grad-CAM explanations.

 INSTALL
     pip install numpy matplotlib torch torchvision datasets

 USAGE
     python lab2_resnet_transfer_gradcam.py
     python lab2_resnet_transfer_gradcam.py --epochs 10 --blocks 4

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
#  LAB 2  -  RESIDUAL CNNs, AUGMENTATION, BATCH-NORM, TRANSFER LEARNING, GRAD-CAM
# ==============================================================================
class Block(nn.Module):
    """Two 3x3 convs. residual=True adds the skip connection  y = F(x) + x."""

    def __init__(self, cin, cout, stride, use_bn, residual):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=not use_bn)
        self.bn1 = nn.BatchNorm2d(cout) if use_bn else nn.Identity()
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=not use_bn)
        self.bn2 = nn.BatchNorm2d(cout) if use_bn else nn.Identity()
        if residual and (stride != 1 or cin != cout):   # projection shortcut (1x1 conv)
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=not use_bn),
                nn.BatchNorm2d(cout) if use_bn else nn.Identity())
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return F.relu(out)


class CifarNet(nn.Module):
    """Same depth / width for plain and residual versions -> fair comparison."""

    def __init__(self, residual, use_bn=True, widths=(32, 64, 128), blocks_per_stage=2,
                 num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, 1, 1, bias=not use_bn),
            nn.BatchNorm2d(widths[0]) if use_bn else nn.Identity(), nn.ReLU())
        layers, cin = [], widths[0]
        for s, w in enumerate(widths):
            for b in range(blocks_per_stage):
                stride = 2 if (b == 0 and s > 0) else 1
                layers.append(Block(cin, w, stride, use_bn, residual))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


class PretrainedClassifier(nn.Module):
    """MobileNetV3-Small (ImageNet) backbone + new linear head for 10 classes.
    Input: CIFAR images in [0,1]; resized + ImageNet-normalised inside prep()."""

    def __init__(self, num_classes=10, img_size=96, pretrained=True):
        super().__init__()
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        m = mobilenet_v3_small(weights=weights)
        self.backbone = m.features              # 13 modules, 576 output channels
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(576, num_classes)
        self.img_size = img_size
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def prep(self, x):
        x = F.interpolate(x, size=self.img_size, mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def pooled_features(self, x):
        return self.pool(self.backbone(self.prep(x))).flatten(1)

    def forward(self, x):
        return self.head(self.pooled_features(x))


@torch.no_grad()
def extract_features(model, X, device, bs=256):
    model.eval()
    feats = [model.pooled_features(X[i:i + bs].to(device)).cpu() for i in range(0, len(X), bs)]
    return torch.cat(feats)


def train_linear_head(ftr, ytr, fte, yte, device, epochs=60, lr=2e-3):
    """Frozen feature extraction: only a linear classifier is learned."""
    head = nn.Linear(ftr.shape[1], 10).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(ftr))
        for k in range(0, len(ftr), 128):
            idx = perm[k:k + 128]
            loss = F.cross_entropy(head(ftr[idx].to(device)), ytr[idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (head(fte.to(device)).argmax(1).cpu() == yte).float().mean().item()
        tr_acc = (head(ftr.to(device)).argmax(1).cpu() == ytr).float().mean().item()
    return head, tr_acc, acc


def grad_cam(model, x, split=9, target=None):
    """
    Grad-CAM for PretrainedClassifier.
      x      : (N,3,H,W) in [0,1]
      split  : backbone is cut at this index; CAM is computed on backbone[:split]
               (index 9 = last stride-16 block -> a finer map than the final layer)
    Steps: A = activations; score = logit of class c; alpha_k = mean(dscore/dA_k);
           CAM = ReLU( sum_k alpha_k * A_k ).
    """
    model.eval()
    first = nn.Sequential(*list(model.backbone)[:split])
    second = nn.Sequential(*list(model.backbone)[split:])
    with torch.no_grad():
        acts = first(model.prep(x))
    acts = acts.detach().requires_grad_(True)
    logits = model.head(model.pool(second(acts)).flatten(1))
    cls = logits.argmax(1) if target is None else target
    score = logits.gather(1, cls.view(-1, 1)).sum()
    grads = torch.autograd.grad(score, acts)[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam.squeeze(1)
    mn = cam.amin(dim=(1, 2), keepdim=True)
    mx = cam.amax(dim=(1, 2), keepdim=True)
    return ((cam - mn) / (mx - mn + 1e-8)).detach().cpu(), cls.detach().cpu()


def visualize_feature_maps(model, img, device, fname):
    """Show channels of several backbone layers for one image."""
    model.eval()
    x = model.prep(img.unsqueeze(0).to(device))
    layer_ids = [0, 2, 4]
    fig, axes = plt.subplots(len(layer_ids) + 1, 8, figsize=(14, 7))
    axes[0, 0].imshow(img.permute(1, 2, 0).numpy()); axes[0, 0].set_title("input", fontsize=8)
    for a in axes[0]:
        a.axis("off")
    with torch.no_grad():
        for r, lid in enumerate(layer_ids, start=1):
            x = nn.Sequential(*list(model.backbone)[(layer_ids[r - 2] + 1 if r > 1 else 0):lid + 1])(x)
            for c in range(8):
                axes[r, c].imshow(x[0, c].cpu().numpy(), cmap="viridis")
                axes[r, c].axis("off")
            axes[r, 0].set_title(f"backbone[{lid}] {tuple(x.shape[1:])}", fontsize=8, loc="left")
    save_fig(fname)


def run_lab2(args, device):
    header("LAB 2: Plain vs Residual CNN, augmentation, batch-norm, transfer learning, Grad-CAM")
    set_seed(args.seed)
    n_tr, n_te = (None, None) if args.full else (10000, 2000)
    Xtr_np, ytr_np, Xte_np, yte_np = load_cifar10(n_tr, n_te, args.seed)
    Xtr, ytr = to_tensor(Xtr_np), torch.from_numpy(ytr_np)
    Xte, yte = to_tensor(Xte_np), torch.from_numpy(yte_np)
    epochs = args.epochs or 6

    # ---------- Part A: plain vs residual, BN, augmentation ----------
    print("\n  [A] Plain vs residual CNN  (+/- BatchNorm, +/- augmentation)")
    configs = [
        ("Plain, no BN",         dict(residual=False, use_bn=False), False),
        ("Plain + BN",           dict(residual=False, use_bn=True),  False),
        ("Plain + BN + aug",     dict(residual=False, use_bn=True),  True),
        ("ResNet + BN",          dict(residual=True,  use_bn=True),  False),
        ("ResNet + BN + aug",    dict(residual=True,  use_bn=True),  True),
    ]
    hists, rows = {}, []
    for name, cfg, aug in configs:
        set_seed(args.seed)
        model = CifarNet(blocks_per_stage=args.blocks, **cfg)
        h = train_classifier(model, Xtr, ytr, Xte, yte, device, epochs, lr=2e-3,
                             augment=aug, tag=name)
        hists[name] = h
        rows.append({"model": name, "params": f"{count_params(model):,}",
                     "train_acc": f"{h['train_acc'][-1]:.3f}",
                     "test_acc": f"{h['test_acc'][-1]:.3f}", "time_s": f"{h['time']:.0f}"})
    print("\n  Results:")
    print_table(rows, ["model", "params", "train_acc", "test_acc", "time_s"])
    plot_curves(hists, "Lab 2A: plain vs residual, BN, augmentation", "lab2_plain_vs_resnet.png")
    print("  Observations: BatchNorm stabilises/speeds up training; skip connections ease")
    print("  gradient flow (bigger effect as depth grows: try --blocks 4); augmentation")
    print("  lowers train accuracy but narrows the train-test gap (less over-fitting).")

    # ---------- Part B: pretrained lightweight CNN ----------
    print("\n  [B] Pretrained MobileNetV3-Small: frozen features vs partial fine-tuning")
    sub_tr, sub_te = (5000, 1000) if not args.full else (10000, 2000)
    Xtr_s, ytr_s, Xte_s, yte_s = load_cifar10(sub_tr, sub_te, args.seed + 1)
    Xtr_u, ytr_u = to_tensor(Xtr_s, normalize=False), torch.from_numpy(ytr_s)
    Xte_u, yte_u = to_tensor(Xte_s, normalize=False), torch.from_numpy(yte_s)

    # B1: frozen backbone -> extract features once, train linear head
    set_seed(args.seed)
    t0 = time.time()
    frozen_model = PretrainedClassifier(img_size=args.img_size).to(device)
    ftr = extract_features(frozen_model, Xtr_u, device)
    fte = extract_features(frozen_model, Xte_u, device)
    _, fr_tr, fr_te = train_linear_head(ftr, ytr_u, fte, yte_u, device)
    fr_time = time.time() - t0
    fr_params = 576 * 10 + 10

    # B2: partial fine-tuning -> unfreeze last 3 backbone blocks + head
    set_seed(args.seed)
    ft_model = PretrainedClassifier(img_size=args.img_size)
    for p in ft_model.parameters():
        p.requires_grad = False
    tuned = list(ft_model.backbone)[-3:]
    for m in tuned:
        for p in m.parameters():
            p.requires_grad = True
    for p in ft_model.head.parameters():
        p.requires_grad = True
    groups = [{"params": [p for m in tuned for p in m.parameters()], "lr": 3e-4},
              {"params": list(ft_model.head.parameters()), "lr": 2e-3}]
    h_ft = train_classifier(ft_model, Xtr_u, ytr_u, Xte_u, yte_u, device,
                            max(3, epochs // 2), param_groups=groups, augment=True,
                            tag="Partial fine-tune")
    rows = [
        {"strategy": "Frozen features + linear head", "trainable_params": f"{fr_params:,}",
         "train_acc": f"{fr_tr:.3f}", "test_acc": f"{fr_te:.3f}", "time_s": f"{fr_time:.0f}"},
        {"strategy": "Partial fine-tuning (last 3 blocks)",
         "trainable_params": f"{count_params(ft_model, True):,}",
         "train_acc": f"{h_ft['train_acc'][-1]:.3f}", "test_acc": f"{h_ft['test_acc'][-1]:.3f}",
         "time_s": f"{h_ft['time']:.0f}"},
    ]
    print("\n  Results (CIFAR-10 subset):")
    print_table(rows, ["strategy", "trainable_params", "train_acc", "test_acc", "time_s"])
    print("  Observations: frozen features are very cheap and already strong; partial")
    print("  fine-tuning adapts high-level filters to CIFAR-10 and usually gains accuracy")
    print("  at higher compute cost and with some risk of over-fitting on small subsets.")

    # ---------- Part C: feature maps + Grad-CAM ----------
    print("\n  [C] Feature maps and Grad-CAM")
    ft_model.to(device)
    visualize_feature_maps(ft_model, Xte_u[0], device, "lab2_feature_maps.png")

    n = 8
    imgs = Xte_u[:n]
    cams, preds = grad_cam(ft_model, imgs.to(device))
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.4))
    for i in range(n):
        im = imgs[i].permute(1, 2, 0).numpy()
        axes[0, i].imshow(im)
        axes[0, i].set_title(f"true: {CIFAR_CLASSES[yte_u[i]]}\npred: {CIFAR_CLASSES[preds[i]]}",
                             fontsize=8)
        axes[1, i].imshow(im)
        axes[1, i].imshow(cams[i].numpy(), cmap="jet", alpha=0.5)
        axes[1, i].set_title("Grad-CAM", fontsize=8)
        axes[0, i].axis("off"); axes[1, i].axis("off")
    save_fig("lab2_gradcam.png")
    print("  Grad-CAM highlights the image regions that increased the predicted class score.")



# ==============================================================================
#  MAIN
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="Lab program")
    ap.add_argument("--epochs", type=int, default=None, help="override default epochs")
    ap.add_argument("--full", action="store_true", help="use the full dataset (slow on CPU)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--blocks", type=int, default=2, help="blocks per stage (more = deeper)")
    ap.add_argument("--img_size", type=int, default=96, help="resize for the pretrained CNN")
    args = ap.parse_args()
    device = get_device()
    print(f"Device: {device}")
    run_lab2(args, device)


if __name__ == "__main__":
    main()
